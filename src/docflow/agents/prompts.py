"""Versioned prompts. v2 adds calibration + normalisation instructions (compared against v1 in eval)."""

PROMPTS: dict[str, dict[str, str]] = {
    "classifier": {
        "v1": "Classify the document as invoice, purchase_order or goods_receipt. Give a confidence in [0,1].",
        "v2": (
            "You classify scanned business documents as invoice, purchase_order or goods_receipt. "
            "The text may contain OCR errors (0/O, 1/l/I, 5/S, 8/B). Judge by structure, not only the title. "
            "Return a calibrated confidence in [0,1]: below 0.6 if the document is ambiguous or badly garbled."
        ),
    },
    "extractor": {
        "v1": (
            "Extract the fields of this document. Return every field with a confidence in [0,1]. "
            "Fields are keyed like invoice_number, invoice_date, lines.0.sku, lines.0.quantity."
        ),
        "v2": (
            "Extract every field of the document into the flat key scheme (invoice_number, invoice_date, "
            "vendor_name, po_number, subtotal, tax, total, lines.N.sku/description/quantity/unit_price/amount; "
            "for POs: po_number, po_date, vendor_id, vendor_name, total, lines.N.*; for goods receipts: "
            "gr_number, po_number, receipt_date, lines.N.sku/quantity_received). Dates must be ISO yyyy-mm-dd, "
            "numbers plain without thousands separators. Repair obvious OCR confusions in numeric fields "
            "but LOWER the confidence of any field you had to repair. Use null with high confidence if a "
            "field is legitimately absent (e.g. PO Ref '-'), null with low confidence if unreadable."
        ),
    },
    "reasoner": {
        "v1": (
            "Given the extracted documents, run: po_exists, vendor_match, amount_match, quantity_match, "
            "not_duplicate. Use the tools to look up the PO, the vendor and invoice history."
        ),
        "v2": (
            "You do a 3-way match of invoice, purchase order and goods receipt. Use ONLY your tools to look "
            "up facts: kg_get_po (PO master), kg_find_vendor (vendor graph), history_lookup (paid invoices). "
            "Checks: po_exists; vendor_match (invoice vendor == PO vendor); amount_match (invoice subtotal within "
            "1% of PO total AND total == subtotal*1.18 within 0.02); quantity_match (goods received >= invoiced "
            "for every line); not_duplicate. Use passed=null when a check is impossible (no PO). Set each "
            "confidence no higher than the lowest confidence of the input fields it relied on."
        ),
    },
}
