"""Run persistence interface + in-memory implementation (tests / zero-setup dev)."""
from __future__ import annotations

from collections import Counter
from typing import Any, Protocol

from docflow.engine.models import ConcurrentModification, RunRecord, RunStatus


class RunStore(Protocol):
    def create(self, run: RunRecord) -> None: ...
    def get(self, run_id: str) -> RunRecord | None: ...
    def save(self, run: RunRecord) -> None: ...          # optimistic lock on run.version
    def list(self, status: RunStatus | None = None, limit: int = 100) -> list[RunRecord]: ...
    def counts(self) -> dict[str, int]: ...                   # status / outcome tallies
    def add_examples(self, examples: list[Any]) -> None: ...  # idempotent upsert by example_id
    def list_examples(self, limit: int = 1000) -> list[Any]: ...


class InMemoryRunStore:
    def __init__(self):
        self._runs: dict[str, str] = {}
        self._examples: dict[str, str] = {}

    def create(self, run: RunRecord) -> None:
        if run.run_id in self._runs:
            raise ValueError(f"run {run.run_id} already exists")
        run.version = 0
        self._runs[run.run_id] = run.model_dump_json()

    def get(self, run_id: str) -> RunRecord | None:
        raw = self._runs.get(run_id)
        return RunRecord.model_validate_json(raw) if raw else None

    def save(self, run: RunRecord) -> None:
        cur = self.get(run.run_id)
        if cur is None or cur.version != run.version:
            raise ConcurrentModification(f"run {run.run_id} was modified by someone else")
        run.version += 1
        self._runs[run.run_id] = run.model_dump_json()

    def list(self, status: RunStatus | None = None, limit: int = 100) -> list[RunRecord]:
        runs = [RunRecord.model_validate_json(r) for r in self._runs.values()]
        runs = [r for r in runs if status is None or r.status == status]
        return sorted(runs, key=lambda r: r.created_at, reverse=True)[:limit]

    def counts(self) -> dict[str, int]:
        c: Counter = Counter()
        for raw in self._runs.values():
            r = RunRecord.model_validate_json(raw)
            c[r.status.value] += 1
            if r.outcome:
                c[r.outcome] += 1
        c["examples"] = len(self._examples)
        return dict(c)

    def add_examples(self, examples: list) -> None:
        for e in examples:
            self._examples[e.example_id] = e.model_dump_json()

    def list_examples(self, limit: int = 1000) -> list:
        from docflow.engine.examples import LabelledExample
        rows = [LabelledExample.model_validate_json(x) for x in self._examples.values()]
        return sorted(rows, key=lambda e: e.created_at, reverse=True)[:limit]
