"""Field-level scoring for the extractor (slot-filling style).

Per ground-truth field:
  truth None & pred None  -> true negative (not counted)
  truth None & pred value -> FP            truth value & pred None -> FN
  both values, equal      -> TP            both values, different  -> FP + FN
Predicted fields that do not exist in the truth (hallucinated lines) with a value -> FP.
"""
from __future__ import annotations

import re
from collections import defaultdict

from docflow.agents.fields import values_equal


def field_name(key: str) -> str:
    """`lines.3.quantity` -> `lines.*.quantity` (per-field-type breakdowns ignore the row number)."""
    return re.sub(r"lines\.\d+\.", "lines.*.", key)


def score_extraction(pred_fields: dict, truth_flat: dict):
    """-> (tp, fp, fn, per_field {name: [tp, fp, fn]}, errors [(key, pred, truth, conf)])"""
    tp = fp = fn = 0
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    errors = []
    for k, tv in truth_flat.items():
        fv = pred_fields.get(k)
        pv = fv.value if fv is not None else None
        name = field_name(k)
        if tv is None and pv is None:
            continue                                   # true negative
        if tv is not None and pv is not None and values_equal(pv, tv):
            tp += 1; per[name][0] += 1                 # true positive
            continue
        if tv is None:
            fp += 1; per[name][1] += 1                 # spurious value
        elif pv is None:
            fn += 1; per[name][2] += 1                 # missed value
        else:
            fp += 1; fn += 1; per[name][1] += 1; per[name][2] += 1   # wrong value
        errors.append((k, pv, tv, fv.confidence if fv is not None else 0.0))
    for k, fv in pred_fields.items():
        if k not in truth_flat and fv.value is not None:
            fp += 1; per[field_name(k)][1] += 1
            errors.append((k, fv.value, None, fv.confidence))
    return tp, fp, fn, dict(per), errors


def f1(tp: float, fp: float, fn: float) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d else 0.0
