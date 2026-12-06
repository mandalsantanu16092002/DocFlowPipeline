"""Persisted run state and the state-machine rules."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

from docflow.dsl.plan import RunPlan


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"


# The state machine. Anything not listed is an illegal transition and raises.
ALLOWED_TRANSITIONS: dict[RunStatus, set[RunStatus]] = {
    RunStatus.PENDING: {RunStatus.RUNNING, RunStatus.FAILED},
    RunStatus.RUNNING: {RunStatus.AWAITING_REVIEW, RunStatus.COMPLETED, RunStatus.FAILED},
    RunStatus.AWAITING_REVIEW: {RunStatus.COMPLETED, RunStatus.FAILED},
    RunStatus.COMPLETED: set(),
    RunStatus.FAILED: set(),
}


class InvalidTransition(RuntimeError):
    pass


class RunNotFound(KeyError):
    pass


class ConcurrentModification(RuntimeError):
    """Optimistic-lock failure: someone else saved this run since we loaded it."""


class InvalidReview(ValueError):
    pass


class DocIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1)


def validate_documents(docs: list[DocIn]) -> list[DocIn]:
    if not 1 <= len(docs) <= 10:
        raise ValueError("a run needs between 1 and 10 documents")
    if len({d.doc_id for d in docs}) != len(docs):
        raise ValueError("document ids must be unique")
    return docs


class CreateRunRequest(BaseModel):
    documents: list[DocIn]

    @field_validator("documents")
    @classmethod
    def _check(cls, v):
        return validate_documents(v)


class StepEvent(BaseModel):
    seq: int
    step_id: str
    kind: str                 # agent | decision | human_review | complete | review
    status: str               # ok | error
    output: dict[str, Any] = {}
    at: str


class RunRecord(BaseModel):
    run_id: str
    workflow_name: str
    spec_hash: str
    status: RunStatus = RunStatus.PENDING
    current_step: str | None = None
    outcome: str | None = None       # auto_approved | human_approved | human_corrected | rejected
    documents: list[DocIn]
    data: dict[str, Any] = {}        # classifications, extractions, reasoning, decision
    events: list[StepEvent] = []
    review: dict[str, Any] | None = None
    error: str | None = None
    version: int = 0                 # optimistic-lock counter, managed by the store
    created_at: str
    updated_at: str

    @classmethod
    def new(cls, plan: RunPlan, documents: list[DocIn]) -> "RunRecord":
        t = now_iso()
        return cls(run_id=str(uuid.uuid4()), workflow_name=plan.name, spec_hash=plan.spec_hash,
                   documents=validate_documents(documents), created_at=t, updated_at=t)

    def transition(self, to: RunStatus) -> None:
        if to not in ALLOWED_TRANSITIONS[self.status]:
            raise InvalidTransition(f"illegal transition {self.status.value} -> {to.value}")
        self.status = to
        self.updated_at = now_iso()

    def add_event(self, step_id: str, kind: str, status: str, output: dict | None = None) -> None:
        self.events.append(StepEvent(seq=len(self.events) + 1, step_id=step_id, kind=kind,
                                     status=status, output=output or {}, at=now_iso()))
        self.updated_at = now_iso()
