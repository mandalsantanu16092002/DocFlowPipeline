import pytest

from docflow.agents.tools import MasterDataBackend, ToolRegistry
from docflow.data.generator import generate_world, write_world
from docflow.dsl.compiler import compile_file, compile_text
from docflow.engine.executor import Engine
from docflow.engine.handlers import Handlers
from docflow.engine.models import (
    ALLOWED_TRANSITIONS, ConcurrentModification, DocIn, InvalidReview, InvalidTransition,
    RunNotFound, RunRecord, RunStatus,
)
from docflow.engine.store import InMemoryRunStore
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway

WF = "workflows/invoice_match.yaml"


def with_threshold(v):
    import re
    return re.sub(r"min_confidence:\s*[0-9.]+", f"min_confidence: {v}", open(WF).read())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("eng")
    w = generate_world(120, seed=21)
    write_world(w, d)
    return w, d / "master"


def make_engine(world, plan=None, executor="simple", store=None, error_rate=0.0):
    w, master = world
    rates = {(f"mock:{s}", v): error_rate for s in "AB" for v in ("v1", "v2")}
    gw = LLMGateway(Settings(mode="mock", mock_error_rates=rates))
    tools = ToolRegistry(MasterDataBackend(master))
    plan = plan or compile_file(WF)
    store = store or InMemoryRunStore()
    return Engine(plan, Handlers(gw, tools), store, executor), store, tools


def docs(case):
    return [DocIn(doc_id=d.doc_id, text=d.text) for d in case.documents]


def pick(world, expected):
    return next(c for c in world[0].cases if c.expected_status == expected and not any(d.noisy for d in c.documents))


# ---- state machine ---------------------------------------------------------------------
def test_terminal_states_have_no_exits_and_illegal_transitions_raise():
    assert ALLOWED_TRANSITIONS[RunStatus.COMPLETED] == set() == ALLOWED_TRANSITIONS[RunStatus.FAILED]
    plan = compile_file(WF)
    run = RunRecord.new(plan, [DocIn(doc_id="a", text="x")])
    with pytest.raises(InvalidTransition):
        run.transition(RunStatus.COMPLETED)  # pending -> completed is not allowed
    run.transition(RunStatus.RUNNING)
    run.transition(RunStatus.COMPLETED)
    with pytest.raises(InvalidTransition):
        run.transition(RunStatus.RUNNING)


def test_document_validation():
    plan = compile_file(WF)
    with pytest.raises(ValueError):
        RunRecord.new(plan, [])
    with pytest.raises(ValueError):
        RunRecord.new(plan, [DocIn(doc_id="a", text="x"), DocIn(doc_id="a", text="y")])


# ---- end to end -------------------------------------------------------------------------
def test_clean_case_with_high_confidence_is_auto_approved(world):
    plan = compile_text(with_threshold(0.30))
    eng, store, _ = make_engine(world, plan)
    run = eng.start(docs(pick(world, "match")))
    assert run.status == RunStatus.COMPLETED and run.outcome == "auto_approved"
    assert [e.step_id for e in run.events] == ["classify", "extract", "reason", "decide", "auto_approve"]
    assert [e.seq for e in run.events] == [1, 2, 3, 4, 5]
    assert run.data["decision"]["auto_approve"] is True
    assert store.get(run.run_id) == run  # persisted state == returned state


def test_exception_case_goes_to_human_review_queue(world):
    eng, _, _ = make_engine(world)
    run = eng.start(docs(pick(world, "exception")))
    assert run.status == RunStatus.AWAITING_REVIEW and run.outcome is None
    assert run.events[-1].step_id == "human_review" and run.events[-1].output == {"queue": "low_confidence"}
    assert run.data["reasoning"]["exceptions"] and run.data["decision"]["auto_approve"] is False


def test_threshold_one_sends_everything_to_review(world):
    plan = compile_text(with_threshold(1.0))
    eng, _, _ = make_engine(world, plan)
    assert all(eng.start(docs(c)).status == RunStatus.AWAITING_REVIEW for c in world[0].cases[:15])


def test_narrowed_tools_are_enforced_and_failure_is_persisted(world):
    text = open(WF).read().replace("tools: [kg_find_vendor, kg_get_po, history_lookup]", "tools: [kg_get_po]")
    eng, store, tools = make_engine(world, compile_text(text))
    run = eng.start(docs(pick(world, "match")))
    assert run.status == RunStatus.FAILED and "ToolNotAllowed" in run.error
    assert run.events[-1].status == "error" and run.events[-1].step_id == "reason"
    assert any(not a["allowed"] for a in tools.audit)
    assert store.get(run.run_id).status == RunStatus.FAILED


# ---- review ------------------------------------------------------------------------------
def test_review_flow_and_validation(world):
    eng, store, _ = make_engine(world)
    run = eng.start(docs(pick(world, "exception")))
    doc_id = run.documents[0].doc_id
    field = next(iter(run.data["extractions"][doc_id]["fields"]))
    for bad in [dict(action="correct"),                                   # no corrections
                dict(action="correct", corrections={"nope": {"x": 1}}),   # unknown doc
                dict(action="correct", corrections={doc_id: {"zzz": 1}}), # unknown field
                dict(action="approve", corrections={doc_id: {field: 1}}), # corrections w/o correct
                dict(action="bogus")]:
        with pytest.raises(InvalidReview):
            eng.review(run.run_id, reviewer="r", **bad)
    done = eng.review(run.run_id, "correct", "alice", {doc_id: {field: "fixed"}}, "typo")
    assert done.status == RunStatus.COMPLETED and done.outcome == "human_corrected"
    assert done.review["corrections"] == {doc_id: {field: "fixed"}}
    assert done.events[-1].kind == "review"
    with pytest.raises(InvalidTransition):
        eng.review(run.run_id, "approve", "bob")  # already completed
    with pytest.raises(RunNotFound):
        eng.review("missing", "approve", "bob")


def test_cannot_review_auto_approved_run(world):
    plan = compile_text(with_threshold(0.30))
    eng, _, _ = make_engine(world, plan)
    run = eng.start(docs(pick(world, "match")))
    with pytest.raises(InvalidTransition):
        eng.review(run.run_id, "approve", "alice")


# ---- store ---------------------------------------------------------------------------------
def test_optimistic_locking_prevents_lost_updates(world):
    eng, store, _ = make_engine(world)
    run = eng.start(docs(pick(world, "exception")))
    a, b = store.get(run.run_id), store.get(run.run_id)  # two reviewers load the same version
    a.review = {"by": "alice"}
    store.save(a)
    b.review = {"by": "bob"}
    with pytest.raises(ConcurrentModification):
        store.save(b)
    assert store.get(run.run_id).review == {"by": "alice"}


def test_list_filters_by_status(world):
    eng, store, _ = make_engine(world)
    for c in world[0].cases[:12]:
        eng.start(docs(c))
    waiting = store.list(RunStatus.AWAITING_REVIEW)
    assert waiting and all(r.status == RunStatus.AWAITING_REVIEW for r in waiting)
    assert len(store.list()) == 12 and len(store.list(limit=5)) == 5


# ---- LangGraph executor: must behave exactly like the reference loop ------------------------
def test_langgraph_executor_matches_reference_loop(world):
    pytest.importorskip("langgraph")
    ref, ref_store, _ = make_engine(world, executor="simple")
    lg, lg_store, _ = make_engine(world, executor="langgraph")
    for c in world[0].cases[:25]:
        a, b = ref.start(docs(c)), lg.start(docs(c))
        assert (a.status, a.outcome, a.data) == (b.status, b.outcome, b.data)
        assert [(e.step_id, e.kind, e.status, e.output) for e in a.events] == \
               [(e.step_id, e.kind, e.status, e.output) for e in b.events]


# ---- Phase 8: corrections -> labelled examples, queue, stats ------------------------------------
from docflow.agents.fields import coerce_value  # noqa: E402
from docflow.engine.queue import build_queue  # noqa: E402


def test_coerce_value_types_and_errors():
    assert coerce_value("total", " 1,234.5 ") == 1234.5
    assert coerce_value("lines.3.quantity", "7") == 7 and coerce_value("lines.0.quantity", "7.0") == 7
    assert coerce_value("invoice_date", "2026-03-05") == "2026-03-05"
    assert coerce_value("vendor_name", "  Acme  ") == "Acme"
    assert coerce_value("po_number", "") is None and coerce_value("po_number", None) is None
    for key, bad in [("total", "abc"), ("lines.0.quantity", "2.5"), ("lines.0.quantity", "-1"),
                     ("invoice_date", "05/03/2026"), ("invoice_date", "2026-13-40")]:
        with pytest.raises(ValueError):
            coerce_value(key, bad)


def _review_candidate(world):
    eng, store, _ = make_engine(world)
    run = eng.start(docs(pick(world, "exception")))
    inv = next(d for d, c in run.data["classifications"].items() if c["doc_type"] == "invoice")
    return eng, store, run, inv


def test_correction_creates_labelled_example_with_coerced_truth(world):
    eng, store, run, inv = _review_candidate(world)
    before = run.data["extractions"][inv]["fields"]["total"]["value"]
    done = eng.review(run.run_id, "correct", "alice", {inv: {"total": "1,234.50", "vendor_name": "  Fixed Co "}})
    assert done.outcome == "human_corrected"
    (ex,) = store.list_examples()
    assert ex.example_id == f"{run.run_id}:{inv}" and ex.doc_type == "invoice" and ex.reviewer == "alice"
    assert ex.corrected_fields == ["total", "vendor_name"]
    assert ex.truth["total"] == 1234.5 and ex.truth["vendor_name"] == "Fixed Co"
    assert ex.predicted["total"] == before and ex.predicted_confidence["total"] > 0
    untouched = next(k for k in ex.truth if k not in ex.corrected_fields)
    assert ex.truth[untouched] == ex.predicted[untouched]       # reviewer only changed what they edited
    assert ex.text == next(d.text for d in run.documents if d.doc_id == inv)
    assert ex.workflow_spec_hash == run.spec_hash


def test_bad_correction_is_rejected_and_run_stays_in_queue(world):
    eng, store, run, inv = _review_candidate(world)
    with pytest.raises(InvalidReview):
        eng.review(run.run_id, "correct", "alice", {inv: {"total": "twelve"}})
    assert store.get(run.run_id).status == RunStatus.AWAITING_REVIEW and store.list_examples() == []


def test_approve_and_reject_create_no_examples_and_upsert_is_idempotent(world):
    eng, store, run, inv = _review_candidate(world)
    eng.review(run.run_id, "approve", "bob")
    assert store.list_examples() == []
    eng2, store2, run2, inv2 = _review_candidate(world)
    eng2.review(run2.run_id, "correct", "a", {inv2: {"vendor_name": "X"}})
    store2.add_examples(store2.list_examples())                    # re-adding the same examples: no duplicates
    assert len(store2.list_examples()) == 1


def test_queue_is_sorted_least_confident_first_and_only_pending(world):
    eng, store, _ = make_engine(world, error_rate=0.2)
    for c in world[0].cases[:30]:
        eng.start(docs(c))
    q = build_queue(store.list(RunStatus.AWAITING_REVIEW, 1000))
    assert q and [i.overall_confidence for i in q] == sorted(i.overall_confidence for i in q)
    assert all(store.get(i.run_id).status == RunStatus.AWAITING_REVIEW for i in q)
    assert all(len(i.lowest_fields) == 3 and
               [f.confidence for f in i.lowest_fields] == sorted(f.confidence for f in i.lowest_fields) for i in q)
    assert len(build_queue(store.list(RunStatus.AWAITING_REVIEW, 1000), limit=2)) == min(2, len(q))


def test_counts_tally_status_outcome_and_examples(world):
    eng, store, run, inv = _review_candidate(world)
    eng.review(run.run_id, "correct", "a", {inv: {"vendor_name": "X"}})
    c = store.counts()
    assert c["completed"] == 1 and c["human_corrected"] == 1 and c["examples"] == 1


def test_reject_can_carry_corrections_and_still_makes_examples(world):
    eng, store, run, inv = _review_candidate(world)
    done = eng.review(run.run_id, "reject", "alice", {inv: {"vendor_name": "Real Vendor"}}, "wrong amount")
    assert done.outcome == "rejected" and done.review["corrections"] == {inv: {"vendor_name": "Real Vendor"}}
    (ex,) = store.list_examples()
    assert ex.truth["vendor_name"] == "Real Vendor" and ex.corrected_fields == ["vendor_name"]


def test_truth_matches_text_rejects_labels_from_another_document():
    from docflow.engine.examples import truth_matches_text
    assert truth_matches_text("Invoice No: INV-1\nPO: PO-9", {"invoice_number": "INV-1", "po_number": "PO-9"})
    assert not truth_matches_text("Invoice No: INV-1", {"invoice_number": "INV-2"})
    assert truth_matches_text("Invoice No: INV-2O26-5l", {"invoice_number": "INV-2026-51"})   # OCR-noisy scan
    # same case number, different line items (another dataset): identifiers match but the SKU is not in the text
    assert not truth_matches_text("Invoice No: INV-1\nSKU-1001 | 5", {"invoice_number": "INV-1", "lines.0.sku": "SKU-1019"})
    assert truth_matches_text("Invoice No: INV-1\nSKU-1001 | 5", {"invoice_number": "INV-1", "lines.0.sku": "SKU-1001"})
    assert truth_matches_text("anything", {"po_number": None})   # no identifiers -> nothing to contradict
