"""Error-analysis helpers: classify WHY a field is wrong, and replay labelled examples as a regression set."""
from __future__ import annotations

import json
import re
from pathlib import Path

from docflow.agents.fields import flatten_truth  # noqa: F401  (re-exported for scripts)
from docflow.engine.examples import truth_matches_text
from docflow.eval.scoring import f1, score_extraction

# the OCR look-alike pairs (mirrors data/noise.py plus the symmetric cases a reader would call the same mistake)
_CONFUSABLE = {frozenset(p) for p in ("0O", "0o", "1l", "1I", "lI", "5S", "5s", "8B", "2Z")}


def family(key: str) -> str:
    """lines.3.description -> lines.*.description"""
    return re.sub(r"\.\d+\.", ".*.", key)


def error_kind(pred, truth) -> str:
    """Mutually exclusive, ordered causes of a wrong value (text-like values; numbers fall to 'numeric')."""
    if pred is None:
        return "missed (null)"
    if truth is None:
        return "spurious (truth is null)"
    if not isinstance(pred, str) or not isinstance(truth, str):
        return "numeric/other value"
    if pred.replace(" ", "") == truth.replace(" ", ""):
        return "spacing"
    if truth.startswith(pred):
        return "truncation"
    if len(pred) == len(truth):
        diffs = [frozenset((a, b)) for a, b in zip(pred, truth) if a != b]
        if all(d in _CONFUSABLE for d in diffs):
            return "OCR look-alike characters (0/O, 1/l, 5/S...)"
        return "other character substitution"
    return "other edit"


class _Stored:
    """Adapter so a stored {key: value} prediction can be scored like an extraction."""
    def __init__(self, value):
        self.value, self.confidence = value, 0.0


def replay_labelled(path: str | Path, extract_fn) -> dict | None:
    """Re-extract every labelled example's text and score it against the reviewer-corrected truth.

    `extract_fn(doc_type_value, text) -> {field: FieldValue}`. Returns field-level counts, or None if the
    file does not exist (the loop has not produced labels yet)."""
    p = Path(path)
    if not p.exists():
        return None
    tp = fp = fn = n = 0
    s_tp = s_fp = s_fn = 0           # reference: the prediction the console actually showed the reviewer
    per_doc = []
    bad_keys: dict[str, int] = {}
    skipped = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        if not truth_matches_text(ex["text"], ex["truth"]):
            skipped += 1
            continue
        pred = extract_fn(ex["doc_type"], ex["text"])
        t, f_p, f_n, _, errs = score_extraction(pred, ex["truth"])
        tp += t; fp += f_p; fn += f_n; n += 1
        for e in errs:
            bad_keys[family(e[0])] = bad_keys.get(family(e[0]), 0) + 1
        stored = {k: _Stored(v) for k, v in (ex.get("predicted") or {}).items()}
        a, b, c, _, _ = score_extraction(stored, ex["truth"])
        s_tp += a; s_fp += b; s_fn += c
        per_doc.append({"example_id": ex["example_id"], "errors": f_p + f_n})
    return {"n_examples": n, "skipped_inconsistent": skipped, "tp": tp, "fp": fp, "fn": fn, "f1": f1(tp, fp, fn),
            "stored_prediction_f1": f1(s_tp, s_fp, s_fn),   # what the reviewer saw; 1.0 would mean nothing needed fixing
            "worst_fields": dict(sorted(bad_keys.items(), key=lambda x: -x[1])[:5]),
            "n_docs_with_errors": sum(1 for d in per_doc if d["errors"])}
