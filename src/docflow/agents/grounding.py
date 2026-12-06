"""KG grounding of extractor output (Phase 9 fix, found by the error analysis in docs/ERROR_ANALYSIS.md).

The weakest extracted fields were free text hit by OCR noise (`vendor_name`, `lines.*.description`) and SKUs.
All three are *closed vocabularies* held in the knowledge graph, so after extraction we:
  * snap a vendor name to the canonical vendor (fuzzy, threshold in `rank_vendor`);
  * snap a description to the catalog item (unique best match with a margin, see `rank_item`);
  * cross-check description <-> SKU: fill a missing description from the SKU, repair a SKU that is not in the
    catalog from the description, and on a genuine disagreement KEEP the values but cap their confidence so the
    case goes to a human instead of being silently "fixed".
Every change records `source` and the original `raw` value. Tools are called through the registry, so the
allow-list (and any DSL step narrowing) still applies; a disabled tool just means that rule is skipped.
"""
from __future__ import annotations

import difflib
import re

from docflow.agents.outputs import ExtractionResult, FieldValue
from docflow.agents.tools import ToolNotAllowed, _norm

CONFLICT_CAP = 0.55   # both fields capped here when description and SKU point at different catalog items
UNKNOWN_CAP = 0.6     # vendor name that matches nothing in the KG
SNAP_FLOOR = 0.9      # a snapped value is at least this confident (dev: 90/90 snaps were correct)...
SNAP_CEIL = 0.97      # ...and scales with match score
FILL_CONF = 0.7
STRONG_MATCH = 0.9


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, _norm(a), _norm(b)).ratio()


class _Tools:
    """Calls a tool as the extractor; a tool the step does not enable simply returns None."""

    def __init__(self, registry):
        self.reg = registry

    def __call__(self, tool: str, **kw):
        try:
            return self.reg.call("extractor", tool, **kw)
        except ToolNotAllowed:
            return None


def _snap_conf(old: float, score: float) -> float:
    return round(min(SNAP_CEIL, max(old, SNAP_FLOOR + (SNAP_CEIL - SNAP_FLOOR) * max(0.0, (score - 0.8) / 0.2))), 4)


def _set(fields: dict, key: str, value, conf: float, source: str) -> None:
    old = fields[key] if key in fields else None
    fields[key] = FieldValue(value=value, confidence=conf, source=source, raw=old.value if old else None)


def ground_extraction(ext: ExtractionResult, registry) -> ExtractionResult:
    call = _Tools(registry)
    fields = dict(ext.fields)

    # ---- vendor name -------------------------------------------------------------------
    vn = fields.get("vendor_name")
    if vn is not None and isinstance(vn.value, str) and vn.value.strip():
        v = call("kg_find_vendor", name=vn.value)
        if v:
            if v["name"] != vn.value:
                _set(fields, "vendor_name", v["name"], _snap_conf(vn.confidence, v.get("match_score", 1.0)), "kg_snap")
        elif registry is not None and _tool_enabled(registry, "kg_find_vendor"):
            fields["vendor_name"] = FieldValue(value=vn.value, confidence=min(vn.confidence, UNKNOWN_CAP),
                                               source="kg_unknown")

    # ---- line items: description <-> sku ---------------------------------------------------
    for key in [k for k in list(fields) if re.fullmatch(r"lines\.\d+\.description", k)]:
        i = key.split(".")[1]
        sku_key = f"lines.{i}.sku"
        d, s = fields[key], fields.get(sku_key)
        sku = s.value if s is not None and isinstance(s.value, str) else None
        by_sku = call("kg_get_item", sku=sku) if sku else None
        by_desc = call("kg_find_item", description=d.value) if isinstance(d.value, str) and d.value.strip() else None

        if by_desc and by_sku and by_desc["sku"] != by_sku["sku"]:
            # a SKU is only as trustworthy as the description pointing elsewhere: do not guess, flag
            # the description has textual evidence for its catalog item; the SKU has none -> only distrust it when
            # the description match itself is weak (dev: in 9/9 conflicts the description was right, the SKU wrong)
            d_conf = d.confidence if by_desc["match_score"] >= STRONG_MATCH else min(d.confidence, CONFLICT_CAP)
            fields[key] = d.model_copy(update={"confidence": d_conf, "source": "kg_conflict"})
            fields[sku_key] = s.model_copy(update={"confidence": min(s.confidence, CONFLICT_CAP), "source": "kg_conflict"})
        elif by_desc:
            if by_desc["description"] != d.value:
                _set(fields, key, by_desc["description"], _snap_conf(d.confidence, by_desc["match_score"]), "kg_snap")
            if by_sku is None and s is not None:       # SKU not in the catalog but the description identifies the item
                _set(fields, sku_key, by_desc["sku"], round(min(0.92, by_desc["match_score"] * 0.95), 4), "kg_sku_repair")
        elif by_sku:
            if d.value is None or (isinstance(d.value, str) and not d.value.strip()):
                _set(fields, key, by_sku["description"], FILL_CONF, "kg_fill")
            elif isinstance(d.value, str) and _sim(d.value, by_sku["description"]) >= 0.6:
                _set(fields, key, by_sku["description"], FILL_CONF, "kg_snap")
    return ExtractionResult(doc_type=ext.doc_type, fields=fields)


def _tool_enabled(registry, tool: str) -> bool:
    allowed = getattr(registry, "allowed", None)   # ScopedRegistry narrows; the base registry allows all of ALLOWED_TOOLS
    return allowed is None or tool in allowed
