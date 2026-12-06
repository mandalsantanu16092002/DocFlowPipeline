"""Flat field view of documents, shared by the extractor, scorers and reviewer console."""
from __future__ import annotations

import datetime as dt
import re

from docflow.schemas import DocType


def flatten_truth(doc_type: DocType | str, truth: dict) -> dict:
    dt = DocType(doc_type)
    out: dict = {}
    if dt == DocType.INVOICE:
        for k in ["invoice_number", "invoice_date", "vendor_name", "po_number", "subtotal", "tax", "total"]:
            out[k] = truth.get(k)
        line_keys = ["sku", "description", "quantity", "unit_price", "amount"]
    elif dt == DocType.PURCHASE_ORDER:
        for k in ["po_number", "po_date", "vendor_id", "vendor_name", "total"]:
            out[k] = truth.get(k)
        line_keys = ["sku", "description", "quantity", "unit_price"]
    else:
        for k in ["gr_number", "po_number", "receipt_date"]:
            out[k] = truth.get(k)
        line_keys = ["sku", "quantity_received"]
    for i, line in enumerate(truth.get("lines", [])):
        for k in line_keys:
            out[f"lines.{i}.{k}"] = line.get(k)
    return out


def values_equal(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) < 0.005
    return str(a).strip() == str(b).strip()


def field_correctness(pred_fields: dict, truth_flat: dict) -> list[tuple[str, bool, float]]:
    """(field, is_correct, confidence) for every ground-truth field. Missing prediction = wrong, conf 0."""
    rows = []
    for k, tv in truth_flat.items():
        fv = pred_fields.get(k)
        if fv is None:
            rows.append((k, False, 0.0))
        else:
            rows.append((k, values_equal(fv.value, tv), fv.confidence))
    return rows


# ---- types of fields (used to coerce what a human types in the reviewer console) ----------------
FIELD_TYPES = {
    "subtotal": "float", "tax": "float", "total": "float",
    "lines.*.unit_price": "float", "lines.*.amount": "float",
    "lines.*.quantity": "int", "lines.*.quantity_received": "int",
    "invoice_date": "date", "po_date": "date", "receipt_date": "date",
}


def coerce_value(key: str, value):
    """Turn a reviewer's input (usually a string) into the field's real type.
    None / blank means 'this field is absent'. Raises ValueError with a readable message."""
    name = re.sub(r"lines\.\d+\.", "lines.*.", key)
    kind = FIELD_TYPES.get(name, "str")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if kind == "str":
        return str(value).strip()
    if kind in ("float", "int"):
        try:
            num = float(str(value).replace(",", "").strip())
        except ValueError:
            raise ValueError(f"{key}: {value!r} is not a number") from None
        if kind == "int":
            if num != int(num) or num < 0:
                raise ValueError(f"{key}: {value!r} must be a whole number >= 0")
            return int(num)
        return round(num, 2)
    try:  # date
        return dt.date.fromisoformat(str(value).strip()).isoformat()
    except ValueError:
        raise ValueError(f"{key}: {value!r} is not a date (use YYYY-MM-DD)") from None
