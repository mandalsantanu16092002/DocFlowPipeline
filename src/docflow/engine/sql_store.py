"""SQLAlchemy 2.0 run store. Works on PostgreSQL (production / docker compose) and SQLite (tests).

Tables: `runs` (one row per run, indexed status, optimistic-lock `version`, JSON `state`) and
`step_events` (append-only audit trail, one row per step transition).
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy import JSON, ForeignKey, Integer, String, create_engine, func, select, update
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from docflow.engine.examples import LabelledExample
from docflow.engine.models import ConcurrentModification, RunRecord, RunStatus


class Base(DeclarativeBase):
    pass


class RunRow(Base):
    __tablename__ = "runs"
    run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workflow_name: Mapped[str] = mapped_column(String(100))
    spec_hash: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), index=True)
    current_step: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    outcome: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    updated_at: Mapped[str] = mapped_column(String(40))
    state: Mapped[dict] = mapped_column(JSON)  # documents, data, review, error (events live in their table)


class EventRow(Base):
    __tablename__ = "step_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("runs.run_id"), index=True)
    seq: Mapped[int] = mapped_column(Integer)
    step_id: Mapped[str] = mapped_column(String(100))
    kind: Mapped[str] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(10))
    output: Mapped[dict] = mapped_column(JSON)
    at: Mapped[str] = mapped_column(String(40))


class ExampleRow(Base):
    __tablename__ = "labelled_examples"
    example_id: Mapped[str] = mapped_column(String(150), primary_key=True)
    run_id: Mapped[str] = mapped_column(String(36), index=True)
    doc_id: Mapped[str] = mapped_column(String(100))
    created_at: Mapped[str] = mapped_column(String(40), index=True)
    payload: Mapped[dict] = mapped_column(JSON)


class SqlRunStore:
    def __init__(self, url: str):
        kwargs: dict = {}
        if url.startswith("sqlite"):  # FastAPI serves requests from worker threads
            kwargs["connect_args"] = {"check_same_thread": False}
            if url in ("sqlite://", "sqlite:///:memory:"):
                from sqlalchemy.pool import StaticPool
                kwargs["poolclass"] = StaticPool
        self.engine = create_engine(url, pool_pre_ping=True, **kwargs)
        Base.metadata.create_all(self.engine)  # no migrations tool yet: documented limitation
        self._Session = sessionmaker(self.engine, expire_on_commit=False)

    @staticmethod
    def _columns(run: RunRecord) -> dict:
        return dict(workflow_name=run.workflow_name, spec_hash=run.spec_hash, status=run.status.value,
                    current_step=run.current_step, outcome=run.outcome, updated_at=run.updated_at,
                    state=run.model_dump(mode="json", exclude={"events"}))

    def create(self, run: RunRecord) -> None:
        run.version = 0
        with self._Session() as s, s.begin():
            s.add(RunRow(run_id=run.run_id, version=0, created_at=run.created_at, **self._columns(run)))
            self._append_events(s, run, after_seq=0)

    def save(self, run: RunRecord) -> None:
        with self._Session() as s, s.begin():
            res = s.execute(
                update(RunRow)
                .where(RunRow.run_id == run.run_id, RunRow.version == run.version)
                .values(version=run.version + 1, **self._columns(run)))
            if res.rowcount != 1:
                raise ConcurrentModification(f"run {run.run_id} was modified by someone else")
            last = s.scalar(select(func.coalesce(func.max(EventRow.seq), 0)).where(EventRow.run_id == run.run_id))
            self._append_events(s, run, after_seq=last)
        run.version += 1

    @staticmethod
    def _append_events(s: Session, run: RunRecord, after_seq: int) -> None:
        for e in run.events:
            if e.seq > after_seq:
                s.add(EventRow(run_id=run.run_id, seq=e.seq, step_id=e.step_id, kind=e.kind,
                               status=e.status, output=e.output, at=e.at))

    def _to_record(self, row: RunRow, events: list[EventRow]) -> RunRecord:
        return RunRecord.model_validate({
            **row.state, "version": row.version, "status": row.status, "current_step": row.current_step,
            "outcome": row.outcome, "updated_at": row.updated_at,
            "events": [dict(seq=e.seq, step_id=e.step_id, kind=e.kind, status=e.status, output=e.output, at=e.at)
                       for e in events]})

    def get(self, run_id: str) -> RunRecord | None:
        with self._Session() as s:
            row = s.get(RunRow, run_id)
            if row is None:
                return None
            events = s.scalars(select(EventRow).where(EventRow.run_id == run_id).order_by(EventRow.seq)).all()
            return self._to_record(row, list(events))

    def list(self, status: RunStatus | None = None, limit: int = 100) -> list[RunRecord]:
        """Summaries: events are not loaded (use get() for the full audit trail)."""
        q = select(RunRow).order_by(RunRow.created_at.desc()).limit(limit)
        if status is not None:
            q = q.where(RunRow.status == status.value)
        with self._Session() as s:
            return [self._to_record(r, []) for r in s.scalars(q).all()]

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        with self._Session() as s:
            for status, outcome, n in s.execute(
                    select(RunRow.status, RunRow.outcome, func.count()).group_by(RunRow.status, RunRow.outcome)):
                out[status] = out.get(status, 0) + n
                if outcome:
                    out[outcome] = out.get(outcome, 0) + n
            out["examples"] = s.scalar(select(func.count()).select_from(ExampleRow)) or 0
        return out

    def add_examples(self, examples: list[LabelledExample]) -> None:
        with self._Session() as s, s.begin():
            for e in examples:   # merge = upsert by primary key, so re-submitting never duplicates
                s.merge(ExampleRow(example_id=e.example_id, run_id=e.run_id, doc_id=e.doc_id,
                                   created_at=e.created_at, payload=e.model_dump(mode="json")))

    def list_examples(self, limit: int = 1000) -> list[LabelledExample]:
        with self._Session() as s:
            rows = s.scalars(select(ExampleRow).order_by(ExampleRow.created_at.desc()).limit(limit)).all()
            return [LabelledExample.model_validate(r.payload) for r in rows]
