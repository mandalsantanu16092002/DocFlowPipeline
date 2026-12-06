"""Tools agents may call, and the allow-list that is enforced IN CODE (not just in the prompt).

Every tool call from any agent goes through ToolRegistry.call(), which checks the agent's
allow-list, writes an audit record and raises ToolNotAllowed for anything not permitted.
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Protocol

# Least privilege: each agent gets exactly the tools it needs.
ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    "classifier": frozenset(),
    # grounding only: the extractor may look values up in the KG to snap OCR-noisy text to canonical names
    "extractor": frozenset({"kg_find_vendor", "kg_find_item", "kg_get_item"}),
    "reasoner": frozenset({"kg_find_vendor", "kg_get_po", "history_lookup"}),
    "engine": frozenset({"record_decision"}),  # only the workflow engine may write decisions
}


class ToolNotAllowed(PermissionError):
    pass


class KnowledgeBackend(Protocol):
    """Implemented by MasterDataBackend (JSON, tests/mock) and Neo4jBackend (Phase 4, Cypher)."""
    def find_vendor(self, name: str) -> dict | None: ...
    def get_po(self, po_number: str) -> dict | None: ...
    def invoice_seen(self, vendor_id: str, invoice_number: str) -> dict | None: ...
    def find_item(self, description: str) -> dict | None: ...
    def get_item(self, sku: str) -> dict | None: ...


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def rank_vendor(name: str, vendors: list[dict], threshold: float = 0.88) -> dict | None:
    """Best fuzzy match of a (possibly OCR-noisy) vendor name; shared by every backend."""
    best, score = None, 0.0
    for v in vendors:
        r = difflib.SequenceMatcher(None, _norm(name), _norm(v["name"])).ratio()
        if r > score:
            best, score = v, r
    if best is None or score < threshold:
        return None
    return {**best, "match_score": round(score, 3)}


def rank_item(text: str, items: list[dict], threshold: float = 0.8, margin: float = 0.04) -> dict | None:
    """Best fuzzy match of an item description against the catalog.

    Returns None unless the best score clears `threshold` AND beats the runner-up by `margin`
    (near-duplicate catalog entries such as '5mm' vs '8mm' must not be guessed between).
    Shared by every backend."""
    scored = sorted(((difflib.SequenceMatcher(None, _norm(text), _norm(i["description"])).ratio(), i)
                     for i in items), key=lambda x: -x[0])
    if not scored or scored[0][0] < threshold:
        return None
    if len(scored) > 1 and scored[0][0] - scored[1][0] < margin:
        return None
    return {**scored[0][1], "match_score": round(scored[0][0], 3)}


class MasterDataBackend:
    def __init__(self, master_dir: str | Path):
        d = Path(master_dir)
        load = lambda n: json.loads((d / f"{n}.json").read_text(encoding="utf-8"))
        self.vendors = load("vendors")
        self.pos = {p["po_number"]: p for p in load("purchase_orders")}
        self.history = {(h["vendor_id"], h["invoice_number"]): h for h in load("invoice_history")}
        self.items = load("items")
        self.items_by_sku = {i["sku"]: i for i in self.items}

    def find_vendor(self, name: str) -> dict | None:
        return rank_vendor(name, self.vendors)

    def get_po(self, po_number: str) -> dict | None:
        return self.pos.get(po_number)

    def invoice_seen(self, vendor_id: str, invoice_number: str) -> dict | None:
        return self.history.get((vendor_id, invoice_number))

    def find_item(self, description: str) -> dict | None:
        return rank_item(description, self.items)

    def get_item(self, sku: str) -> dict | None:
        return self.items_by_sku.get(sku)


class ToolRegistry:
    def __init__(self, backend: KnowledgeBackend):
        self.decisions: list[dict] = []
        self.audit: list[dict] = []
        self._tools: dict[str, Any] = {
            "kg_find_vendor": lambda name: backend.find_vendor(name),
            "kg_get_po": lambda po_number: backend.get_po(po_number),
            "kg_find_item": lambda description: backend.find_item(description),
            "kg_get_item": lambda sku: backend.get_item(sku),
            "history_lookup": lambda vendor_id, invoice_number: backend.invoice_seen(vendor_id, invoice_number),
            "record_decision": lambda **kw: self.decisions.append(kw) or {"ok": True},
        }

    def call(self, agent: str, tool: str, **kwargs):
        allowed = ALLOWED_TOOLS.get(agent, frozenset())
        if tool not in allowed or tool not in self._tools:
            self.audit.append({"agent": agent, "tool": tool, "allowed": False})
            raise ToolNotAllowed(f"agent {agent!r} is not allowed to call tool {tool!r}")
        self.audit.append({"agent": agent, "tool": tool, "allowed": True})
        return self._tools[tool](**kwargs)


class ScopedRegistry:
    """A workflow step may narrow an agent's tools further (DSL `tools:`); this enforces it at runtime.
    The code-level ALLOWED_TOOLS check in the base registry still applies on top."""

    def __init__(self, base: ToolRegistry, allowed: list[str] | frozenset[str]):
        self.base, self.allowed = base, frozenset(allowed)

    @property
    def audit(self) -> list[dict]:
        return self.base.audit

    def call(self, agent: str, tool: str, **kwargs):
        if tool not in self.allowed:
            self.base.audit.append({"agent": agent, "tool": tool, "allowed": False, "reason": "not in step tools"})
            raise ToolNotAllowed(f"tool {tool!r} is not enabled for this workflow step (enabled: {sorted(self.allowed)})")
        return self.base.call(agent, tool, **kwargs)
