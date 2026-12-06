"""The auto-approve rule, in ONE place: used by the workflow's decision step and by the eval harness."""
from __future__ import annotations

from docflow.agents.outputs import ReasonerOutput


def decide(r: ReasonerOutput, min_confidence: float, no_exceptions: bool = True) -> tuple[bool, list[str]]:
    """-> (auto_approve, reasons it was NOT auto-approved)."""
    reasons = []
    if no_exceptions and r.exceptions:
        reasons.append(f"exceptions: {r.exceptions}")
    if r.overall_confidence < min_confidence:
        reasons.append(f"confidence {r.overall_confidence:.3f} < {min_confidence}")
    return not reasons, reasons
