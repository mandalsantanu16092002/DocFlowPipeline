"""Reviewer corrections -> new labelled examples (the feedback loop's training/regression data)."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from docflow.engine.models import RunRecord, now_iso


class LabelledExample(BaseModel):
    example_id: str                   # "<run_id>:<doc_id>"  (idempotent key)
    run_id: str
    doc_id: str
    doc_type: str
    text: str                         # the document text the agents saw
    truth: dict[str, Any]             # full flat field -> value AFTER the reviewer's corrections
    predicted: dict[str, Any]         # what the extractor said
    predicted_confidence: dict[str, float]
    corrected_fields: list[str]       # which fields the human changed
    reviewer: str
    workflow_spec_hash: str
    created_at: str
    source: str = "reviewer_correction"


def build_examples(run: RunRecord, corrections: dict[str, dict[str, Any]], reviewer: str) -> list[LabelledExample]:
    """One example per corrected document. `corrections` must already be coerced to real types."""
    texts = {d.doc_id: d.text for d in run.documents}
    out = []
    for doc_id, fixes in corrections.items():
        ext = run.data["extractions"][doc_id]
        predicted = {k: v["value"] for k, v in ext["fields"].items()}
        out.append(LabelledExample(
            example_id=f"{run.run_id}:{doc_id}", run_id=run.run_id, doc_id=doc_id,
            doc_type=run.data["classifications"][doc_id]["doc_type"], text=texts[doc_id],
            truth={**predicted, **fixes}, predicted=predicted,
            predicted_confidence={k: v["confidence"] for k, v in ext["fields"].items()},
            corrected_fields=sorted(fixes), reviewer=reviewer,
            workflow_spec_hash=run.spec_hash, created_at=now_iso()))
    return out


ID_KEYS = ("invoice_number", "po_number", "gr_number")
_FOLD = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "S": "5", "s": "5", "B": "8", "Z": "2", " ": ""})


def _ocr_fold(text: str) -> str:
    """Fold OCR look-alike characters so a noisy scan ('INV-2O26') still matches its true identifier."""
    return text.translate(_FOLD).upper()


def truth_matches_text(text: str, truth: dict) -> bool:
    """A label is only trustworthy if the document it is attached to actually contains its own identifiers.

    Guards against labels written for a different document that happens to share a doc_id (two datasets in
    one database): a corrected invoice whose number is not in the text cannot be a correction of that text."""
    # identifiers alone are not enough: case numbers repeat across datasets (INV-500041 exists in both the
    # 300- and 1500-case sets) while the line items differ, so SKUs and the vendor must be in the text too
    ids = [v for k, v in truth.items() if v and (k in ID_KEYS or k == "vendor_name" or k.endswith(".sku"))]
    haystack = _ocr_fold(text)
    return all(_ocr_fold(str(v)) in haystack for v in ids) if ids else True
