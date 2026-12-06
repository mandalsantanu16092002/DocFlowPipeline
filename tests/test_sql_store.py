"""SQL store contract tests. Run on SQLite always (if SQLAlchemy is installed) and on PostgreSQL
when RUN_PG=1 (docker compose up -d postgres)."""
import os
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import func, select  # noqa: E402

from docflow.dsl.compiler import compile_file  # noqa: E402
from docflow.engine.models import ConcurrentModification, DocIn, RunRecord, RunStatus  # noqa: E402
from docflow.engine.sql_store import EventRow, SqlRunStore  # noqa: E402

PLAN = compile_file("workflows/invoice_match.yaml")
PG_URL = os.getenv("DATABASE_URL", "postgresql+psycopg://docflow:docflow@localhost:5432/docflow")


@pytest.fixture(params=["sqlite"] + (["postgres"] if os.getenv("RUN_PG") == "1" else []))
def store(request, tmp_path):
    return SqlRunStore(f"sqlite:///{tmp_path}/t.db" if request.param == "sqlite" else PG_URL)


def new_run():
    return RunRecord.new(PLAN, [DocIn(doc_id=f"d-{uuid.uuid4().hex[:6]}", text="hello")])


def test_roundtrip_with_events_and_json_state(store):
    run = new_run()
    store.create(run)
    run.transition(RunStatus.RUNNING)
    run.current_step = "classify"
    run.data["classifications"] = {run.documents[0].doc_id: {"doc_type": "invoice", "confidence": 0.93}}
    run.add_event("classify", "agent", "ok", {"doc_types": {"x": "invoice"}})
    store.save(run)
    got = store.get(run.run_id)
    assert got == run and got.version == 1 and got.status == RunStatus.RUNNING
    assert got.data["classifications"][run.documents[0].doc_id]["confidence"] == 0.93
    assert store.get("does-not-exist") is None


def test_events_are_appended_not_duplicated(store):
    run = new_run()
    store.create(run)
    for step in ("a", "b", "c"):
        run.add_event(step, "agent", "ok")
        store.save(run)
    with store._Session() as s:
        n = s.scalar(select(func.count()).select_from(EventRow).where(EventRow.run_id == run.run_id))
    assert n == 3 and [e.step_id for e in store.get(run.run_id).events] == ["a", "b", "c"]


def test_optimistic_lock(store):
    run = new_run()
    store.create(run)
    a, b = store.get(run.run_id), store.get(run.run_id)
    a.review = {"by": "alice"}
    store.save(a)
    b.review = {"by": "bob"}
    with pytest.raises(ConcurrentModification):
        store.save(b)
    assert store.get(run.run_id).review == {"by": "alice"}


def test_list_by_status_newest_first_without_events(store):
    r1, r2 = new_run(), new_run()
    for r in (r1, r2):
        store.create(r)
    r1.transition(RunStatus.RUNNING)
    r1.add_event("x", "agent", "ok")
    store.save(r1)
    ids = [r.run_id for r in store.list(RunStatus.PENDING, limit=500)]
    assert r2.run_id in ids and r1.run_id not in ids
    listed = {r.run_id: r for r in store.list(limit=500)}
    assert listed[r1.run_id].events == [] and listed[r1.run_id].status == RunStatus.RUNNING


def test_engine_end_to_end_on_sql_store(store, tmp_path):
    from docflow.agents.tools import MasterDataBackend, ToolRegistry
    from docflow.data.generator import generate_world, write_world
    from docflow.engine.executor import Engine
    from docflow.engine.handlers import Handlers
    from docflow.llm.config import Settings
    from docflow.llm.gateway import LLMGateway

    w = generate_world(20, seed=2)
    write_world(w, tmp_path)
    eng = Engine(PLAN, Handlers(LLMGateway(Settings(mode="mock")), ToolRegistry(MasterDataBackend(tmp_path / "master"))),
                 store, "simple")
    for c in w.cases[:8]:
        run = eng.start([DocIn(doc_id=d.doc_id, text=d.text) for d in c.documents])
        assert run.status in (RunStatus.AWAITING_REVIEW, RunStatus.COMPLETED)
        assert store.get(run.run_id) == run and len(run.events) >= 5


def test_examples_upsert_list_and_counts(store):
    from docflow.engine.examples import LabelledExample
    from docflow.engine.models import now_iso

    run = new_run()
    store.create(run)
    ex = LabelledExample(example_id=f"{run.run_id}:d1", run_id=run.run_id, doc_id="d1", doc_type="invoice", text="t",
                         truth={"total": 1.0}, predicted={"total": 2.0}, predicted_confidence={"total": 0.5},
                         corrected_fields=["total"], reviewer="alice", workflow_spec_hash="h", created_at=now_iso())
    store.add_examples([ex])
    store.add_examples([ex])    # upsert: no duplicate, no IntegrityError
    got = [e for e in store.list_examples(limit=5000) if e.run_id == run.run_id]
    assert got == [ex]
    assert store.counts()["examples"] >= 1 and store.counts()["pending"] >= 1
