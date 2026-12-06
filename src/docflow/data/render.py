"""Render clean structured documents into flat, scan-like text (what an OCR step would give)."""
from __future__ import annotations

import datetime as dt
import random

from docflow.schemas import GoodsReceipt, Invoice, PurchaseOrder

_DATE_FORMATS = ["%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"]


def _fmt_date(iso: str, rng: random.Random) -> str:
    d = dt.date.fromisoformat(iso)
    return d.strftime(rng.choice(_DATE_FORMATS))


def _money(x: float) -> str:
    return f"{x:,.2f}"


def render_invoice(inv: Invoice, rng: random.Random) -> str:
    rows = "\n".join(
        f"{l.sku} | {l.description} | {l.quantity} | {_money(l.unit_price)} | {_money(l.amount)}"
        for l in inv.lines
    )
    return (
        f"TAX INVOICE\n"
        f"Invoice No: {inv.invoice_number}\n"
        f"Date: {_fmt_date(inv.invoice_date, rng)}\n"
        f"Vendor: {inv.vendor_name}\n"
        f"PO Ref: {inv.po_number or '-'}\n"
        f"SKU | Description | Qty | Unit Price | Amount\n{rows}\n"
        f"Subtotal: {_money(inv.subtotal)}\n"
        f"GST 18%: {_money(inv.tax)}\n"
        f"Total ({inv.currency}): {_money(inv.total)}\n"
    )


def render_po(po: PurchaseOrder, rng: random.Random) -> str:
    rows = "\n".join(
        f"{l.sku} | {l.description} | {l.quantity} | {_money(l.unit_price)}" for l in po.lines
    )
    return (
        f"PURCHASE ORDER\n"
        f"PO Number: {po.po_number}\n"
        f"PO Date: {_fmt_date(po.po_date, rng)}\n"
        f"Vendor: {po.vendor_name} ({po.vendor_id})\n"
        f"SKU | Description | Qty | Unit Price\n{rows}\n"
        f"Order Total ({po.currency}, excl. tax): {_money(po.total)}\n"
    )


def render_gr(gr: GoodsReceipt, rng: random.Random) -> str:
    rows = "\n".join(f"{l.sku} | {l.quantity_received}" for l in gr.lines)
    return (
        f"GOODS RECEIPT NOTE\n"
        f"GRN No: {gr.gr_number}\n"
        f"Against PO: {gr.po_number}\n"
        f"Received On: {_fmt_date(gr.receipt_date, rng)}\n"
        f"SKU | Qty Received\n{rows}\n"
    )
