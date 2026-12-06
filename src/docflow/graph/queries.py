"""All Cypher used by DocFlow, in one place (easy to review in an interview).

Graph model
  (:Vendor {vendor_id, name, country, approved})
  (:Item {sku, description, list_price})
  (:PurchaseOrder {po_number, po_date, total, currency})
  (:PaidInvoice {vendor_id, invoice_number, total, paid_date, note})
  (:PurchaseOrder)-[:ISSUED_TO]->(:Vendor)
  (:PurchaseOrder)-[:HAS_LINE {idx, quantity, unit_price}]->(:Item)
  (:Vendor)-[:SUPPLIES]->(:Item)
  (:Vendor)-[:HAS_PAID]->(:PaidInvoice)
"""

SCHEMA = [
    "CREATE CONSTRAINT vendor_id IF NOT EXISTS FOR (v:Vendor) REQUIRE v.vendor_id IS UNIQUE",
    "CREATE CONSTRAINT item_sku IF NOT EXISTS FOR (i:Item) REQUIRE i.sku IS UNIQUE",
    "CREATE CONSTRAINT po_number IF NOT EXISTS FOR (p:PurchaseOrder) REQUIRE p.po_number IS UNIQUE",
    "CREATE INDEX paid_invoice_no IF NOT EXISTS FOR (p:PaidInvoice) ON (p.invoice_number)",
]

CLEAR = "MATCH (n) DETACH DELETE n"

LOAD_VENDORS = """
UNWIND $rows AS r
MERGE (v:Vendor {vendor_id: r.vendor_id})
SET v.name = r.name, v.country = r.country, v.approved = r.approved
"""

LOAD_ITEMS = """
UNWIND $rows AS r
MERGE (i:Item {sku: r.sku})
SET i.description = r.description, i.list_price = r.list_price
"""

LOAD_POS = """
UNWIND $rows AS r
MATCH (v:Vendor {vendor_id: r.vendor_id})
MERGE (po:PurchaseOrder {po_number: r.po_number})
SET po.po_date = r.po_date, po.total = r.total, po.currency = r.currency
MERGE (po)-[:ISSUED_TO]->(v)
WITH po, v, r
UNWIND range(0, size(r.lines) - 1) AS idx
WITH po, v, idx, r.lines[idx] AS l
MATCH (i:Item {sku: l.sku})
MERGE (po)-[h:HAS_LINE {idx: idx}]->(i)
SET h.quantity = l.quantity, h.unit_price = l.unit_price
MERGE (v)-[:SUPPLIES]->(i)
"""

LOAD_HISTORY = """
UNWIND $rows AS r
MATCH (v:Vendor {vendor_id: r.vendor_id})
MERGE (p:PaidInvoice {vendor_id: r.vendor_id, invoice_number: r.invoice_number})
SET p.total = r.total, p.paid_date = r.paid_date, p.note = r.note
MERGE (v)-[:HAS_PAID]->(p)
"""

# ---- reasoner tools -----------------------------------------------------------------
VENDOR_EXACT = """
MATCH (v:Vendor) WHERE toLower(v.name) = toLower($name)
RETURN v.vendor_id AS vendor_id, v.name AS name, v.country AS country, v.approved AS approved
"""

VENDOR_ALL = """
MATCH (v:Vendor)
RETURN v.vendor_id AS vendor_id, v.name AS name, v.country AS country, v.approved AS approved
"""

GET_PO = """
MATCH (po:PurchaseOrder {po_number: $po_number})-[:ISSUED_TO]->(v:Vendor)
OPTIONAL MATCH (po)-[l:HAS_LINE]->(i:Item)
WITH po, v, l, i ORDER BY l.idx
RETURN po.po_number AS po_number, po.po_date AS po_date, v.vendor_id AS vendor_id,
       v.name AS vendor_name, po.total AS total, po.currency AS currency,
       collect({sku: i.sku, description: i.description,
                quantity: l.quantity, unit_price: l.unit_price}) AS lines
"""

INVOICE_SEEN = """
MATCH (:Vendor {vendor_id: $vendor_id})-[:HAS_PAID]->(p:PaidInvoice {invoice_number: $invoice_number})
RETURN p.vendor_id AS vendor_id, p.invoice_number AS invoice_number, p.total AS total,
       p.paid_date AS paid_date, p.note AS note
"""

# ---- extractor grounding tools --------------------------------------------------------
ITEM_ALL = """
MATCH (i:Item)
RETURN i.sku AS sku, i.description AS description, i.list_price AS list_price
"""

ITEM_BY_SKU = """
MATCH (i:Item {sku: $sku})
RETURN i.sku AS sku, i.description AS description, i.list_price AS list_price
"""
