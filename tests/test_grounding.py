import json

import pytest

from docflow.agents.grounding import ground_extraction
from docflow.agents.outputs import ExtractionResult, FieldValue
from docflow.agents.tools import MasterDataBackend, ScopedRegistry, ToolRegistry, rank_item
from docflow.eval.error_analysis import error_kind, family, replay_labelled
from docflow.schemas import DocType

ITEMS = [
    {"sku": "SKU-1001", "description": "Hex bolt M8 (box of 100)", "list_price": 450.0},
    {"sku": "SKU-1002", "description": "Hex nut M8 (box of 100)", "list_price": 300.0},
    {"sku": "SKU-1003", "description": "Steel washer 5mm (box of 500)", "list_price": 100.0},
    {"sku": "SKU-1004", "description": "Steel washer 8mm (box of 500)", "list_price": 120.0},
]
VENDORS = [{"vendor_id": "V001", "name": "Pioneer Steel Works", "country": "IN", "approved": True},
           {"vendor_id": "V002", "name": "Nova Cables Pvt Ltd", "country": "IN", "approved": True}]


@pytest.fixture()
def reg(tmp_path):
    for name, rows in [("vendors", VENDORS), ("items", ITEMS), ("purchase_orders", []), ("invoice_history", [])]:
        (tmp_path / f"{name}.json").write_text(json.dumps(rows))
    return ToolRegistry(MasterDataBackend(tmp_path))


def ext(**f):
    return ExtractionResult(doc_type=DocType.INVOICE,
                            fields={k: FieldValue(value=v, confidence=c) for k, (v, c) in f.items()})


def test_rank_item_needs_a_unique_match():
    assert rank_item("Hex b0lt M8 (box of 100)", ITEMS)["sku"] == "SKU-1001"
    assert rank_item("completely unrelated text", ITEMS) is None
    # '5mm' vs '8mm' are near-identical: a value between them is ambiguous and must not be guessed
    assert rank_item("Steel washer 6mm (box of 500)", ITEMS) is None


def test_vendor_and_description_are_snapped_with_provenance(reg):
    out = ground_extraction(ext(vendor_name=("Pioneer Steel W0rks", 0.6),
                                **{"lines.0.description": ("Hex b0lt M8 (box of 100)", 0.55),
                                   "lines.0.sku": ("SKU-1001", 0.9)}), ScopedRegistry(reg, ["kg_find_vendor", "kg_find_item", "kg_get_item"])).fields
    assert out["vendor_name"].value == "Pioneer Steel Works" and out["vendor_name"].source == "kg_snap"
    assert out["vendor_name"].raw == "Pioneer Steel W0rks" and out["vendor_name"].confidence >= 0.9
    assert out["lines.0.description"].value == "Hex bolt M8 (box of 100)"
    assert out["lines.0.sku"].value == "SKU-1001" and out["lines.0.sku"].source is None   # consistent: untouched


def test_missing_description_is_filled_from_sku_and_bad_sku_repaired_from_description(reg):
    r = ScopedRegistry(reg, ["kg_find_vendor", "kg_find_item", "kg_get_item"])
    out = ground_extraction(ext(**{"lines.0.description": (None, 0.0), "lines.0.sku": ("SKU-1002", 0.9)}), r).fields
    assert out["lines.0.description"].value == "Hex nut M8 (box of 100)" and out["lines.0.description"].source == "kg_fill"
    out = ground_extraction(ext(**{"lines.0.description": ("Hex nut M8 (box of 100)", 0.9),
                                   "lines.0.sku": ("SKU-2002", 0.9)}), r).fields
    assert out["lines.0.sku"].value == "SKU-1002" and out["lines.0.sku"].source == "kg_sku_repair"
    assert out["lines.0.sku"].raw == "SKU-2002"


def test_disagreement_keeps_values_but_lowers_sku_confidence(reg):
    r = ScopedRegistry(reg, ["kg_find_vendor", "kg_find_item", "kg_get_item"])
    out = ground_extraction(ext(**{"lines.0.description": ("Hex nut M8 (box of 100)", 0.9),
                                   "lines.0.sku": ("SKU-1001", 0.9)}), r).fields
    assert out["lines.0.sku"].value == "SKU-1001"            # not silently "fixed"
    assert out["lines.0.sku"].confidence <= 0.55 and out["lines.0.sku"].source == "kg_conflict"


def test_unknown_vendor_is_flagged_not_changed(reg):
    out = ground_extraction(ext(vendor_name=("Totally New Supplier", 0.95)), ScopedRegistry(reg, ["kg_find_vendor"])).fields
    assert out["vendor_name"].value == "Totally New Supplier"
    assert out["vendor_name"].confidence <= 0.6 and out["vendor_name"].source == "kg_unknown"


def test_dsl_scoping_switches_rules_off(reg):
    e = ext(vendor_name=("Pioneer Steel W0rks", 0.6), **{"lines.0.description": ("Hex b0lt M8 (box of 100)", 0.5)})
    out = ground_extraction(e, ScopedRegistry(reg, [])).fields    # `tools: []` in the workflow
    assert out["vendor_name"].value == "Pioneer Steel W0rks" and out["lines.0.description"].value == "Hex b0lt M8 (box of 100)"
    only_vendor = ground_extraction(e, ScopedRegistry(reg, ["kg_find_vendor"])).fields
    assert only_vendor["vendor_name"].value == "Pioneer Steel Works"
    assert only_vendor["lines.0.description"].value == "Hex b0lt M8 (box of 100)"


def test_every_lookup_is_audited_and_extractor_cannot_reach_other_tools(reg):
    ground_extraction(ext(vendor_name=("Pioneer Steel W0rks", 0.6)), ScopedRegistry(reg, ["kg_find_vendor"]))
    assert {"agent": "extractor", "tool": "kg_find_vendor", "allowed": True} in reg.audit
    with pytest.raises(PermissionError):
        reg.call("extractor", "kg_get_po", po_number="PO-1")


def test_ungrounded_fields_serialise_as_before_phase_9():
    assert FieldValue(value=1, confidence=0.5).model_dump() == {"value": 1, "confidence": 0.5}
    assert "source" in FieldValue(value=1, confidence=0.5, source="kg_snap", raw=2).model_dump()


def test_error_kinds_and_family():
    assert family("lines.12.description") == "lines.*.description"
    assert error_kind(None, "x") == "missed (null)"
    assert error_kind("Plastic crate40L", "Plastic crate 40L") == "spacing"
    assert error_kind("Nova Cables Pvt Lt", "Nova Cables Pvt Ltd") == "truncation"
    assert error_kind("Extensi0n board", "Extension board") == "OCR look-alike characters (0/O, 1/l, 5/S...)"
    assert error_kind("Fire extinguisher 8kg", "Fire extinguisher 4kg") == "other character substitution"
    assert error_kind(3.0, 4.0) == "numeric/other value"


def test_replay_labelled_scores_against_corrected_truth(tmp_path):
    p = tmp_path / "labels.jsonl"
    p.write_text(json.dumps({"example_id": "r:d", "doc_type": "invoice", "text": "PO-1 Pioneer Steel Works",
                             "truth": {"vendor_name": "Pioneer Steel Works", "po_number": "PO-1"}}) + "\n")
    good = lambda dt, text: {"vendor_name": FieldValue(value="Pioneer Steel Works", confidence=.9),
                             "po_number": FieldValue(value="PO-1", confidence=.9)}
    bad = lambda dt, text: {"vendor_name": FieldValue(value="Pioneer Steel W0rks", confidence=.9),
                            "po_number": FieldValue(value="PO-1", confidence=.9)}
    assert replay_labelled(p, good)["f1"] == 1.0
    r = replay_labelled(p, bad)
    assert r["n_docs_with_errors"] == 1 and r["f1"] < 1.0
    assert replay_labelled(tmp_path / "missing.jsonl", good) is None
