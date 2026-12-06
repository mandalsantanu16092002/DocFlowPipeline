"""Core Pydantic v2 schemas shared by the generator, agents, API and eval harness."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class DocType(str, Enum):
    INVOICE = "invoice"
    PURCHASE_ORDER = "purchase_order"
    GOODS_RECEIPT = "goods_receipt"


class Fault(str, Enum):
    WRONG_AMOUNT = "wrong_amount"
    MISSING_PO = "missing_po"
    DUPLICATE_INVOICE = "duplicate_invoice"
    VENDOR_MISMATCH = "vendor_mismatch"
    QUANTITY_MISMATCH = "quantity_mismatch"
    OCR_NOISE = "ocr_noise"  # data-quality fault: truth stays clean, text is corrupted


# Faults that make the case a business "exception" (OCR noise alone is not one).
EXCEPTION_FAULTS = {
    Fault.WRONG_AMOUNT,
    Fault.MISSING_PO,
    Fault.DUPLICATE_INVOICE,
    Fault.VENDOR_MISMATCH,
    Fault.QUANTITY_MISMATCH,
}


class InvoiceLine(BaseModel):
    sku: str
    description: str
    quantity: int
    unit_price: float
    amount: float


class Invoice(BaseModel):
    invoice_number: str
    invoice_date: str  # ISO yyyy-mm-dd
    vendor_name: str
    po_number: str | None = None
    lines: list[InvoiceLine]
    subtotal: float
    tax: float
    total: float
    currency: str = "INR"


class POLine(BaseModel):
    sku: str
    description: str
    quantity: int
    unit_price: float


class PurchaseOrder(BaseModel):
    po_number: str
    po_date: str
    vendor_id: str
    vendor_name: str
    lines: list[POLine]
    total: float  # pre-tax, comparable to invoice.subtotal
    currency: str = "INR"


class GRLine(BaseModel):
    sku: str
    quantity_received: int


class GoodsReceipt(BaseModel):
    gr_number: str
    po_number: str
    receipt_date: str
    lines: list[GRLine]


class Document(BaseModel):
    doc_id: str
    doc_type: DocType
    text: str  # what the agents see (possibly OCR-noisy)
    truth: dict  # clean ground-truth fields (dump of Invoice / PurchaseOrder / GoodsReceipt)
    noisy: bool = False


class Checks(BaseModel):
    """Ground truth for each reasoner check (True = check passes)."""
    po_exists: bool
    # None = not checkable (no PO on file to compare against)
    vendor_match: bool | None
    amount_match: bool | None
    quantity_match: bool | None
    not_duplicate: bool


class Case(BaseModel):
    case_id: str
    split: str  # "dev" (prompt tuning) | "test" (reporting)
    documents: list[Document]
    faults: list[Fault]
    checks: Checks
    expected_status: str  # "match" | "exception"


class Vendor(BaseModel):
    vendor_id: str
    name: str
    country: str = "IN"
    approved: bool = True


class Item(BaseModel):
    sku: str
    description: str
    list_price: float


class InvoiceHistoryRecord(BaseModel):
    vendor_id: str
    invoice_number: str
    total: float
    paid_date: str
    note: str = Field(default="previously paid")
