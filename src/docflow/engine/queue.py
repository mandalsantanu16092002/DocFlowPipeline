"""Reviewer queue: lightweight summaries of runs awaiting review, lowest confidence first."""
from __future__ import annotations

from pydantic import BaseModel

from docflow.engine.models import RunRecord


class LowField(BaseModel):
    doc_id: str
    field: str
    confidence: float


class QueueItem(BaseModel):
    run_id: str
    created_at: str
    overall_confidence: float
    exceptions: list[str]
    reasons: list[str]            # why it was not auto-approved
    n_documents: int
    lowest_fields: list[LowField]


def queue_item(run: RunRecord, n_low: int = 3) -> QueueItem:
    reasoning = run.data.get("reasoning", {})
    decision = run.data.get("decision", {})
    fields = [LowField(doc_id=d, field=k, confidence=f["confidence"])
              for d, ext in run.data.get("extractions", {}).items() for k, f in ext["fields"].items()]
    fields.sort(key=lambda f: f.confidence)
    return QueueItem(run_id=run.run_id, created_at=run.created_at,
                     overall_confidence=reasoning.get("overall_confidence", 0.0),
                     exceptions=reasoning.get("exceptions", []), reasons=decision.get("reasons", []),
                     n_documents=len(run.documents), lowest_fields=fields[:n_low])


def build_queue(runs: list[RunRecord], limit: int = 100) -> list[QueueItem]:
    items = [queue_item(r) for r in runs]
    items.sort(key=lambda i: (i.overall_confidence, i.created_at))   # least confident first
    return items[:limit]
