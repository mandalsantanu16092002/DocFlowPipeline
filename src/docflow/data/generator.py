"""Synthetic PO / goods receipt / invoice generator with injected faults and ground truth.

Everything is seeded, so the same (n, seed) always yields the same dataset.
"""
from __future__ import annotations

import datetime as dt
import json
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from docflow.data.catalog import ITEMS, VENDOR_NAMES
from docflow.data.noise import add_ocr_noise
from docflow.data.render import render_gr, render_invoice, render_po
from docflow.schemas import (
    EXCEPTION_FAULTS, Case, Checks, Document, DocType, Fault, GoodsReceipt, GRLine,
    Invoice, InvoiceHistoryRecord, InvoiceLine, Item, POLine, PurchaseOrder, Vendor,
)

GST_RATE = 0.18
AMOUNT_TOLERANCE = 0.01  # 1% tolerance used by the reasoner later; documented here for labels
_BUSINESS_FAULTS = [
    Fault.WRONG_AMOUNT, Fault.DUPLICATE_INVOICE, Fault.VENDOR_MISMATCH, Fault.QUANTITY_MISMATCH,
]


@dataclass
class World:
    cases: list[Case] = field(default_factory=list)
    vendors: list[Vendor] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    purchase_orders: list[PurchaseOrder] = field(default_factory=list)  # master data (for Neo4j)
    invoice_history: list[InvoiceHistoryRecord] = field(default_factory=list)


def _r2(x: float) -> float:
    return round(x + 1e-9, 2)


def _pick_faults(rng: random.Random) -> list[Fault]:
    r = rng.random()
    if r < 0.45:
        faults: list[Fault] = []
    elif rng.random() < 0.15:
        faults = [Fault.MISSING_PO]  # exclusive: nothing else is checkable without a PO
    else:
        k = 1 if rng.random() < 0.8 else 2
        faults = rng.sample(_BUSINESS_FAULTS, k)
    return faults


def _make_po(rng: random.Random, idx: int, vendor: Vendor, items: list[Item]) -> PurchaseOrder:
    chosen = rng.sample(items, rng.randint(1, 4))
    lines = []
    for it in chosen:
        qty = rng.randint(1, 10) if it.list_price > 5000 else rng.randint(1, 50)
        price = _r2(it.list_price * rng.uniform(0.95, 1.05))
        lines.append(POLine(sku=it.sku, description=it.description, quantity=qty, unit_price=price))
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 180))
    total = _r2(sum(l.quantity * l.unit_price for l in lines))
    return PurchaseOrder(
        po_number=f"PO-{100000 + idx}", po_date=date.isoformat(),
        vendor_id=vendor.vendor_id, vendor_name=vendor.name, lines=lines, total=total,
    )


def _make_invoice(rng: random.Random, idx: int, po: PurchaseOrder) -> Invoice:
    lines = [
        InvoiceLine(sku=l.sku, description=l.description, quantity=l.quantity,
                    unit_price=l.unit_price, amount=_r2(l.quantity * l.unit_price))
        for l in po.lines
    ]
    subtotal = _r2(sum(l.amount for l in lines))
    tax = _r2(subtotal * GST_RATE)
    inv_date = dt.date.fromisoformat(po.po_date) + dt.timedelta(days=rng.randint(5, 35))
    return Invoice(
        invoice_number=f"INV-2026-{rng.randint(10000, 99999)}-{idx:03d}",
        invoice_date=inv_date.isoformat(), vendor_name=po.vendor_name, po_number=po.po_number,
        lines=lines, subtotal=subtotal, tax=tax, total=_r2(subtotal + tax),
    )


def _make_gr(rng: random.Random, idx: int, po: PurchaseOrder) -> GoodsReceipt:
    date = dt.date.fromisoformat(po.po_date) + dt.timedelta(days=rng.randint(3, 20))
    return GoodsReceipt(
        gr_number=f"GRN-{500000 + idx}", po_number=po.po_number, receipt_date=date.isoformat(),
        lines=[GRLine(sku=l.sku, quantity_received=l.quantity) for l in po.lines],
    )


def _retotal(inv: Invoice) -> None:
    inv.subtotal = _r2(sum(l.amount for l in inv.lines))
    inv.tax = _r2(inv.subtotal * GST_RATE)
    inv.total = _r2(inv.subtotal + inv.tax)


def generate_world(n_cases: int = 300, seed: int = 42, dev_fraction: float = 0.3) -> World:
    rng = random.Random(seed)
    world = World()
    world.vendors = [Vendor(vendor_id=f"V{i + 1:03d}", name=n) for i, n in enumerate(VENDOR_NAMES)]
    world.items = [Item(sku=s, description=d, list_price=p) for s, d, p in ITEMS]

    for idx in range(n_cases):
        case_id = f"C{idx:04d}"
        vendor = rng.choice(world.vendors)
        faults = _pick_faults(rng)
        po = _make_po(rng, idx, vendor, world.items)
        inv = _make_invoice(rng, idx, po)
        gr = _make_gr(rng, idx, po)
        has_po = Fault.MISSING_PO not in faults

        # --- inject faults into the structured truth ---------------------------------
        if Fault.WRONG_AMOUNT in faults:
            if rng.random() < 0.5:  # unit price inflated on one line (internally consistent)
                line = max(inv.lines, key=lambda l: l.amount)  # big line => clearly beyond tolerance
                line.unit_price = _r2(line.unit_price * rng.uniform(1.10, 1.30))
                line.amount = _r2(line.quantity * line.unit_price)
                _retotal(inv)
                if abs(inv.subtotal - po.total) <= 2 * AMOUNT_TOLERANCE * po.total:  # tiny PO edge case
                    line.unit_price = _r2(line.unit_price * 1.5)
                    line.amount = _r2(line.quantity * line.unit_price)
                    _retotal(inv)
            else:  # grand total tampered only (internally inconsistent invoice)
                inv.total = _r2(inv.total * rng.uniform(1.06, 1.25))
        if Fault.QUANTITY_MISMATCH in faults:
            g = rng.choice(gr.lines)
            invoiced = next(l.quantity for l in inv.lines if l.sku == g.sku)
            g.quantity_received = invoiced - rng.randint(1, max(1, invoiced // 2))
        if Fault.VENDOR_MISMATCH in faults:
            other = rng.choice([v for v in world.vendors if v.vendor_id != vendor.vendor_id])
            inv.vendor_name = other.name
        if Fault.DUPLICATE_INVOICE in faults:
            world.invoice_history.append(InvoiceHistoryRecord(
                vendor_id=vendor.vendor_id, invoice_number=inv.invoice_number, total=inv.total,
                paid_date=(dt.date.fromisoformat(inv.invoice_date) + dt.timedelta(days=7)).isoformat(),
            ))
        elif rng.random() < 0.3:  # benign near-miss: same vendor, different invoice number
            world.invoice_history.append(InvoiceHistoryRecord(
                vendor_id=vendor.vendor_id, invoice_number=f"INV-2025-{rng.randint(10000, 99999)}-000",
                total=_r2(rng.uniform(500, 90000)), paid_date="2026-01-15",
            ))
        if not has_po:
            inv.po_number = None if rng.random() < 0.5 else f"PO-{900000 + rng.randint(0, 99999)}"
        else:
            world.purchase_orders.append(po)

        # --- ground-truth checks (computed from the injected structured data) ------------
        if has_po:
            vendor_match = inv.vendor_name == po.vendor_name
            amount_match = abs(inv.subtotal - po.total) <= AMOUNT_TOLERANCE * po.total and \
                abs(inv.total - _r2(inv.subtotal * (1 + GST_RATE))) <= 0.02
            received = {l.sku: l.quantity_received for l in gr.lines}
            quantity_match = all(received.get(l.sku, 0) >= l.quantity for l in inv.lines)
        else:
            vendor_match = amount_match = quantity_match = None
        checks = Checks(
            po_exists=has_po, vendor_match=vendor_match, amount_match=amount_match,
            quantity_match=quantity_match, not_duplicate=Fault.DUPLICATE_INVOICE not in faults,
        )

        # --- render + noise --------------------------------------------------------------
        pairs: list[tuple[DocType, object, str]] = [
            (DocType.INVOICE, inv, render_invoice(inv, rng)),
        ]
        if has_po:
            pairs += [
                (DocType.PURCHASE_ORDER, po, render_po(po, rng)),
                (DocType.GOODS_RECEIPT, gr, render_gr(gr, rng)),
            ]
        add_noise = rng.random() < 0.25
        docs: list[Document] = []
        for dtype, obj, text in pairs:
            noisy = add_noise and rng.random() < 0.7
            if noisy:
                text = add_ocr_noise(text, rng)
            docs.append(Document(
                doc_id=f"{case_id}-{dtype.value}", doc_type=dtype, text=text,
                truth=obj.model_dump(), noisy=noisy,
            ))
        if any(d.noisy for d in docs):
            faults.append(Fault.OCR_NOISE)
        rng.shuffle(docs)  # classifier must not rely on document order

        world.cases.append(Case(
            case_id=case_id, split="dev" if rng.random() < dev_fraction else "test",
            documents=docs, faults=faults, checks=checks,
            expected_status="exception" if set(faults) & EXCEPTION_FAULTS else "match",
        ))
    return world


def write_world(world: World, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    (out / "master").mkdir(parents=True, exist_ok=True)
    with open(out / "cases.jsonl", "w", encoding="utf-8") as f:
        for c in world.cases:
            f.write(c.model_dump_json() + "\n")
    for name, rows in [
        ("vendors", world.vendors), ("items", world.items),
        ("purchase_orders", world.purchase_orders), ("invoice_history", world.invoice_history),
    ]:
        (out / "master" / f"{name}.json").write_text(
            json.dumps([r.model_dump() for r in rows], indent=2), encoding="utf-8")
    fault_counts = Counter(f.value for c in world.cases for f in c.faults)
    stats = {
        "n_cases": len(world.cases),
        "splits": dict(Counter(c.split for c in world.cases)),
        "status": dict(Counter(c.expected_status for c in world.cases)),
        "faults": dict(fault_counts),
        "n_documents": sum(len(c.documents) for c in world.cases),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_cases(path: str | Path) -> list[Case]:
    with open(path, encoding="utf-8") as f:
        return [Case.model_validate_json(line) for line in f if line.strip()]
