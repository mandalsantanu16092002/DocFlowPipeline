"""Executes a RunPlan as a persisted state machine.

Two interchangeable executors share one `_exec_step`:
  * "langgraph": the plan is compiled into a LangGraph StateGraph (nodes = steps,
                 conditional edges = decision branches)   <- used by the service
  * "simple"   : a 10-line loop over the same plan        <- reference implementation for tests
Every step transition is persisted before moving on, so a crash never loses progress.
"""
from __future__ import annotations

from typing import Any, TypedDict

from docflow.agents.fields import coerce_value
from docflow.dsl.plan import RunPlan
from docflow.engine.examples import build_examples
from docflow.engine.handlers import Handlers, StepResult
from docflow.engine.models import (
    DocIn, InvalidReview, InvalidTransition, RunNotFound, RunRecord, RunStatus,
)
from docflow.engine.store import RunStore

REVIEW_OUTCOMES = {"approve": "human_approved", "correct": "human_corrected", "reject": "rejected"}


class StepFailed(RuntimeError):
    pass


class GState(TypedDict, total=False):
    """LangGraph state: just a pointer to the persisted run + where to go next."""
    run_id: str
    route: str


class Engine:
    def __init__(self, plan: RunPlan, handlers: Handlers, store: RunStore, executor: str = "langgraph"):
        if executor not in ("langgraph", "simple"):
            raise ValueError("executor must be 'langgraph' or 'simple'")
        self.plan, self.handlers, self.store, self.executor = plan, handlers, store, executor
        self._graph = build_langgraph(self) if executor == "langgraph" else None

    # ---- public API ----------------------------------------------------------------------
    def start(self, documents: list[DocIn]) -> RunRecord:
        run = RunRecord.new(self.plan, documents)
        self.store.create(run)
        run.transition(RunStatus.RUNNING)
        run.current_step = self.plan.start
        self.store.save(run)
        try:
            if self._graph is not None:
                self._graph.invoke({"run_id": run.run_id, "route": ""},
                                   config={"recursion_limit": len(self.plan.steps) + 5})
            else:
                self._run_simple(run.run_id)
        except StepFailed:
            pass  # already persisted as FAILED with the error
        except Exception as e:  # executor/infrastructure error: still leave a FAILED record behind
            self._mark_failed(run.run_id, "engine", e)
        return self.store.get(run.run_id)

    def review(self, run_id: str, action: str, reviewer: str, corrections: dict[str, dict[str, Any]] | None = None,
               note: str = "") -> RunRecord:
        run = self.store.get(run_id)
        if run is None:
            raise RunNotFound(run_id)
        if run.status != RunStatus.AWAITING_REVIEW:
            raise InvalidTransition(f"run is {run.status.value}, not awaiting_review")
        if action not in REVIEW_OUTCOMES:
            raise InvalidReview(f"action must be one of {sorted(REVIEW_OUTCOMES)}")
        corrections = corrections or {}
        if action == "correct" and not corrections:
            raise InvalidReview("action 'correct' needs at least one correction")
        if action == "approve" and corrections:
            raise InvalidReview("'approve' means nothing was changed; use 'correct' (approve with fixes) "
                                "or 'reject' (a real exception) to submit corrections")
        coerced: dict[str, dict[str, Any]] = {}
        for doc_id, fields in corrections.items():
            ext = run.data.get("extractions", {}).get(doc_id)
            if ext is None:
                raise InvalidReview(f"unknown document {doc_id!r}")
            unknown = sorted(set(fields) - set(ext["fields"]))
            if unknown:
                raise InvalidReview(f"unknown fields for {doc_id!r}: {unknown}")
            try:
                coerced[doc_id] = {k: coerce_value(k, v) for k, v in fields.items()}
            except ValueError as e:
                raise InvalidReview(str(e)) from None
        corrections = coerced
        run.review = {"action": action, "reviewer": reviewer, "corrections": corrections, "note": note}
        run.outcome = REVIEW_OUTCOMES[action]
        run.add_event("human_review", "review", "ok", {"action": action, "reviewer": reviewer,
                                                       "n_corrections": sum(len(f) for f in corrections.values())})
        run.transition(RunStatus.COMPLETED)
        self.store.save(run)  # optimistic lock: only one reviewer can win; examples are saved only after that
        if corrections:   # idempotent upsert by example_id, so a retry cannot duplicate examples
            self.store.add_examples(build_examples(run, corrections, reviewer))
        return run

    # ---- shared step execution ---------------------------------------------------------
    def _exec_step(self, run_id: str, step_id: str) -> StepResult:
        run = self.store.get(run_id)
        step = self.plan.step(step_id)
        run.current_step = step_id
        try:
            res = self.handlers.run(step, run)
        except Exception as e:
            self._mark_failed(run_id, step_id, e)
            raise StepFailed(str(e)) from e
        run.add_event(step.id, step.kind, "ok", res.output)
        if step.kind == "human_review":
            run.transition(RunStatus.AWAITING_REVIEW)
        elif step.kind == "complete":
            run.outcome = "auto_approved"
            run.transition(RunStatus.COMPLETED)
        self.store.save(run)
        return res

    def _mark_failed(self, run_id: str, step_id: str, e: Exception) -> None:
        run = self.store.get(run_id)
        run.error = f"{type(e).__name__}: {e}"
        run.current_step = step_id
        run.add_event(step_id, "agent", "error", {"error": run.error})
        if run.status in (RunStatus.PENDING, RunStatus.RUNNING, RunStatus.AWAITING_REVIEW):
            run.transition(RunStatus.FAILED)
        self.store.save(run)

    def _run_simple(self, run_id: str) -> None:
        cur: str | None = self.plan.start
        while cur:
            cur = self._exec_step(run_id, cur).next


def build_langgraph(engine: Engine):
    """Compile the RunPlan into a LangGraph StateGraph."""
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as e:
        raise RuntimeError("LangGraph is not installed: `pip install langgraph` or set ENGINE=simple") from e

    node = lambda step_id: f"n__{step_id}"  # prefix: node names must not clash with state keys
    plan = engine.plan
    g = StateGraph(GState)

    def make_node(step_id: str):
        def fn(state) -> dict:
            res = engine._exec_step(state["run_id"], step_id)
            return {"route": node(res.next) if res.next else ""}
        return fn

    for s in plan.steps:
        g.add_node(node(s.id), make_node(s.id))
    g.add_edge(START, node(plan.start))
    for s in plan.steps:
        if s.kind == "agent":
            g.add_edge(node(s.id), node(s.next))
        elif s.kind == "decision":
            g.add_conditional_edges(node(s.id), lambda state: state["route"],
                                    {node(s.on_pass): node(s.on_pass), node(s.on_fail): node(s.on_fail)})
        else:
            g.add_edge(node(s.id), END)
    return g.compile()
