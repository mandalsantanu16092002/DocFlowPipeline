"""KnowledgeBackend implemented with Cypher over the Bolt driver."""
from __future__ import annotations

import json
from pathlib import Path

from docflow.agents.tools import rank_item, rank_vendor
from docflow.graph import queries as Q


class Neo4jBackend:
    def __init__(self, driver, database: str | None = None):
        self.driver, self.database = driver, database

    def _run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.database) as s:
            return s.run(query, **params).data()

    def find_vendor(self, name: str) -> dict | None:
        rows = self._run(Q.VENDOR_EXACT, name=name)
        if rows:
            return {**rows[0], "match_score": 1.0}
        return rank_vendor(name, self._run(Q.VENDOR_ALL))  # fuzzy match for OCR-noisy names

    def get_po(self, po_number: str) -> dict | None:
        rows = self._run(Q.GET_PO, po_number=po_number)
        return rows[0] if rows else None

    def invoice_seen(self, vendor_id: str, invoice_number: str) -> dict | None:
        rows = self._run(Q.INVOICE_SEEN, vendor_id=vendor_id, invoice_number=invoice_number)
        return rows[0] if rows else None

    def find_item(self, description: str) -> dict | None:
        return rank_item(description, self._run(Q.ITEM_ALL))  # catalog is small; fuzzy match in Python

    def get_item(self, sku: str) -> dict | None:
        rows = self._run(Q.ITEM_BY_SKU, sku=sku)
        return rows[0] if rows else None


def load_graph(driver, master_dir: str | Path, clear: bool = False, database: str | None = None) -> dict:
    """Load data/master/*.json into Neo4j (idempotent MERGEs). Returns row counts."""
    d = Path(master_dir)
    load = lambda n: json.loads((d / f"{n}.json").read_text(encoding="utf-8"))
    counts = {}
    with driver.session(database=database) as s:
        if clear:
            s.run(Q.CLEAR)
        for stmt in Q.SCHEMA:
            s.run(stmt)
        for name, query in [("vendors", Q.LOAD_VENDORS), ("items", Q.LOAD_ITEMS),
                            ("purchase_orders", Q.LOAD_POS), ("invoice_history", Q.LOAD_HISTORY)]:
            rows = load(name)
            for i in range(0, len(rows), 500):  # batches keep transactions small
                s.run(query, rows=rows[i:i + 500])
            counts[name] = len(rows)
    return counts
