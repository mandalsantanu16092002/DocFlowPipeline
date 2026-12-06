"""Pydantic model of the YAML process DSL (structure only; semantics live in the compiler)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AgentName = Literal["classifier", "extractor", "reasoner"]
StepType = Literal["agent", "decision", "human_review", "complete"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # typos like `tols:` become errors with line numbers


class AutoApprove(_Strict):
    no_exceptions: bool = True
    min_confidence: float = Field(ge=0.0, le=1.0)


class Defaults(_Strict):
    slot: Literal["A", "B"] = "A"
    prompt_version: str = "v2"


class StepSpec(_Strict):
    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    type: StepType
    agent: AgentName | None = None
    tools: list[str] | None = None
    slot: Literal["A", "B"] | None = None
    prompt_version: str | None = None
    next: str | None = None
    auto_approve_if: AutoApprove | None = None
    on_pass: str | None = None
    on_fail: str | None = None
    queue: str | None = None


class WorkflowSpec(_Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    version: int = Field(ge=1)
    description: str = ""
    start: str
    defaults: Defaults = Field(default_factory=Defaults)
    steps: list[StepSpec] = Field(min_length=1)


# Which fields each step type may / must set (checked by the compiler with exact line numbers).
ALLOWED_FIELDS: dict[str, set[str]] = {
    "agent": {"agent", "tools", "slot", "prompt_version", "next"},
    "decision": {"auto_approve_if", "on_pass", "on_fail"},
    "human_review": {"queue"},
    "complete": set(),
}
REQUIRED_FIELDS: dict[str, set[str]] = {
    "agent": {"agent", "next"},
    "decision": {"auto_approve_if", "on_pass", "on_fail"},
    "human_review": set(),
    "complete": set(),
}
OPTIONAL_FIELDS = {"agent", "tools", "slot", "prompt_version", "next", "auto_approve_if", "on_pass", "on_fail", "queue"}
