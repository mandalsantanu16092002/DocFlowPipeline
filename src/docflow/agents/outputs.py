"""Pydantic structured outputs for the three agents (what the LLM must return)."""
from __future__ import annotations

from pydantic import BaseModel, Field, model_serializer

from docflow.schemas import DocType

Scalar = str | float | int | None


class ClassifierOutput(BaseModel):
    doc_type: DocType
    confidence: float = Field(ge=0.0, le=1.0)


class FieldValue(BaseModel):
    value: Scalar = None
    confidence: float = Field(ge=0.0, le=1.0)
    source: str | None = None   # set by KG grounding: kg_snap | kg_fill | kg_sku_repair | kg_conflict | kg_unknown
    raw: Scalar = None          # the value before grounding changed it (audit trail)

    @model_serializer(mode="wrap")
    def _omit_unset_provenance(self, handler):
        # Un-grounded fields serialise exactly as before Phase 9 (keeps cached outputs and the seeded mock
        # reasoner reproducible); provenance appears only where grounding actually touched a field.
        d = handler(self)
        if d.get("source") is None:
            d.pop("source", None)
            d.pop("raw", None)
        return d


class ExtractionResult(BaseModel):
    """Flat dict keyed like `invoice_number`, `lines.0.quantity` (see fields.flatten_truth)."""
    doc_type: DocType
    fields: dict[str, FieldValue]


class CheckResult(BaseModel):
    passed: bool | None  # None = not checkable (e.g. no PO on file)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = ""


class ReasonerInput(BaseModel):
    """Extracted documents of one case, keyed by doc_type value."""
    extractions: dict[str, ExtractionResult]


class ReasonerOutput(BaseModel):
    po_exists: CheckResult
    vendor_match: CheckResult
    amount_match: CheckResult
    quantity_match: CheckResult
    not_duplicate: CheckResult
    exceptions: list[str] = Field(default_factory=list)  # names of checks with passed == False
    overall_confidence: float = Field(ge=0.0, le=1.0)


CHECK_NAMES = ["po_exists", "vendor_match", "amount_match", "quantity_match", "not_duplicate"]
