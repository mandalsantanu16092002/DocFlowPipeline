"""Application service used by the API (and scripts): one place that wires everything together."""
from __future__ import annotations

import os
from pathlib import Path

from docflow.agents.tools import ToolRegistry
from docflow.dsl.compiler import compile_file
from docflow.dsl.plan import RunPlan
from docflow.engine.executor import Engine
from docflow.engine.handlers import Handlers
from docflow.engine.models import DocIn, RunNotFound, RunRecord, RunStatus
from docflow.engine.queue import QueueItem, build_queue
from docflow.engine.store import InMemoryRunStore, RunStore
from docflow.graph.factory import make_backend
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway


class RunService:
    def __init__(self, plan: RunPlan, engine: Engine, store: RunStore):
        self.plan, self.engine, self.store = plan, engine, store

    def start_run(self, documents: list[DocIn]) -> RunRecord:
        return self.engine.start(documents)

    def get_run(self, run_id: str) -> RunRecord:
        run = self.store.get(run_id)
        if run is None:
            raise RunNotFound(run_id)
        return run

    def list_runs(self, status: RunStatus | None = None, limit: int = 100) -> list[RunRecord]:
        return self.store.list(status, limit)

    def queue(self, limit: int = 100) -> list[QueueItem]:
        return build_queue(self.store.list(RunStatus.AWAITING_REVIEW, 1000), limit)

    def stats(self) -> dict[str, int]:
        return self.store.counts()

    def examples(self, limit: int = 1000):
        return self.store.list_examples(limit)

    def submit_review(self, run_id: str, action: str, reviewer: str, corrections=None, note: str = "") -> RunRecord:
        return self.engine.review(run_id, action, reviewer, corrections, note)


def make_store(database_url: str | None) -> RunStore:
    if not database_url:
        return InMemoryRunStore()
    from docflow.engine.sql_store import SqlRunStore  # lazy: needs SQLAlchemy

    return SqlRunStore(database_url)


def build_service(
    workflow_path: str | Path | None = None,
    master_dir: str | Path | None = None,
    database_url: str | None = None,
    settings: Settings | None = None,
    executor: str | None = None,
    store: RunStore | None = None,
) -> RunService:
    """Defaults come from env: WORKFLOW_PATH, DOCFLOW_MASTER, DATABASE_URL, LLM_MODE, KG_BACKEND, ENGINE."""
    plan = compile_file(workflow_path or os.getenv("WORKFLOW_PATH", "workflows/invoice_match.yaml"))
    backend = make_backend(str(master_dir or os.getenv("DOCFLOW_MASTER", "data/master")))
    handlers = Handlers(LLMGateway(settings or Settings.from_env()), ToolRegistry(backend))
    store = store or make_store(database_url if database_url is not None else os.getenv("DATABASE_URL"))
    engine = Engine(plan, handlers, store, executor or os.getenv("ENGINE", "langgraph"))
    return RunService(plan, engine, store)
