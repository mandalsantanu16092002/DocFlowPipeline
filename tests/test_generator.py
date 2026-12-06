from docflow.data.generator import generate_world, load_cases, write_world
from docflow.data.noise import add_ocr_noise
from docflow.schemas import DocType, Fault
import random


def world():
    return generate_world(400, seed=7)


def test_deterministic():
    a = [c.model_dump() for c in generate_world(50, 1).cases]
    b = [c.model_dump() for c in generate_world(50, 1).cases]
    c = [c.model_dump() for c in generate_world(50, 2).cases]
    assert a == b and a != c


def test_every_fault_type_present():
    seen = {f for c in world().cases for f in c.faults}
    assert seen == set(Fault)


def test_fault_labels_match_checks():
    for c in world().cases:
        f = set(c.faults)
        assert c.checks.not_duplicate == (Fault.DUPLICATE_INVOICE not in f)
        assert c.checks.po_exists == (Fault.MISSING_PO not in f)
        if Fault.VENDOR_MISMATCH in f:
            assert c.checks.vendor_match is False
        if Fault.QUANTITY_MISMATCH in f:
            assert c.checks.quantity_match is False
        if Fault.WRONG_AMOUNT in f:
            assert c.checks.amount_match is False
        if not (f - {Fault.OCR_NOISE}):
            assert c.expected_status == "match"
            assert c.checks.amount_match and c.checks.vendor_match and c.checks.quantity_match


def test_missing_po_has_only_invoice_and_no_master_po():
    w = world()
    master = {p.po_number for p in w.purchase_orders}
    for c in w.cases:
        if Fault.MISSING_PO in c.faults:
            assert [d.doc_type for d in c.documents] == [DocType.INVOICE]
            ref = next(d for d in c.documents).truth["po_number"]
            assert ref is None or ref not in master
        else:
            assert {d.doc_type for d in c.documents} == set(DocType)


def test_duplicate_has_history_record():
    w = world()
    hist = {(h.vendor_id, h.invoice_number) for h in w.invoice_history}
    vid = {v.name: v.vendor_id for v in w.vendors}
    for c in w.cases:
        if Fault.DUPLICATE_INVOICE in c.faults:
            inv = next(d for d in c.documents if d.doc_type == DocType.INVOICE).truth
            po = next(d for d in c.documents if d.doc_type == DocType.PURCHASE_ORDER).truth
            assert (po["vendor_id"], inv["invoice_number"]) in hist


def test_noise_changes_text_not_truth():
    rng = random.Random(0)
    assert add_ocr_noise("Invoice No: INV-2026-00100", rng) != "Invoice No: INV-2026-00100"
    noisy = [d for c in world().cases for d in c.documents if d.noisy]
    assert noisy and all(d.truth for d in noisy)


def test_roundtrip_and_splits(tmp_path):
    w = generate_world(100, 3)
    stats = write_world(w, tmp_path)
    cases = load_cases(tmp_path / "cases.jsonl")
    assert len(cases) == 100 and stats["splits"]["dev"] > 0 and stats["splits"]["test"] > 0
