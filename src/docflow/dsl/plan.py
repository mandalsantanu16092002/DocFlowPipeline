"""The compiled, validated run plan: what the state machine executes. JSON-serialisable."""
from __future__ import annotations

from pydantic import BaseModel


class PlanStep(BaseModel):
    id: str
    kind: str                    # agent | decision | human_review | complete
    agent: str | None = None
    slot: str | None = None
    prompt_version: str | None = None
    tools: list[str] = []        # resolved against the code-level allow-list
    next: str | None = None
    on_pass: str | None = None
    on_fail: str | None = None
    no_exceptions: bool | None = None
    min_confidence: float | None = None
    queue: str | None = None


class RunPlan(BaseModel):
    name: str
    version: int
    spec_hash: str               # sha256 of the parsed spec: ties persisted runs to an exact workflow
    start: str
    steps: list[PlanStep]        # topological order

    def step(self, step_id: str) -> PlanStep:
        return next(s for s in self.steps if s.id == step_id)
