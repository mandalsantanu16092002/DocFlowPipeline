import math

import pytest

from docflow.agents.pipeline import process_case
from docflow.agents.tools import MasterDataBackend, ToolRegistry
from docflow.data.generator import generate_world, write_world
from docflow.graph import queries as Q
from docflow.graph.neo4j_backend import Neo4jBackend, load_graph
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway


class FakeResult:
    def __init__(self, rows): self.rows = rows
    def data(self): return self.rows


class FakeDriver:
    """Stands in for the Neo4j driver: answers each Cypher constant from master data."""
    def __init__(self, master: MasterDataBackend | None = None):
        self.master, self.log = master, []
    def session(self, database=None): return FakeSession(self)


class FakeSession:
    def __init__(self, drv): self.drv = drv
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def run(self, query, **p):
        self.drv.log.append((query, p))
        m = self.drv.master
        if m is None:
            return FakeResult([])
        if query == Q.VENDOR_EXACT:
            return FakeResult([{k: v[k] for k in ("vendor_id", "name", "country", "approved")}
                               for v in m.vendors if v["name"].lower() == p["name"].lower()])
        if query == Q.VENDOR_ALL:
            return FakeResult([{k: v[k] for k in ("vendor_id", "name", "country", "approved")} for v in m.vendors])
        if query == Q.GET_PO:
            po = m.get_po(p["po_number"])
            return FakeResult([po] if po else [])
        if query == Q.INVOICE_SEEN:
            h = m.invoice_seen(p["vendor_id"], p["invoice_number"])
            return FakeResult([h] if h else [])
        return FakeResult([])


@pytest.fixture(scope="module")
def world_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("w")
    world = generate_world(120, seed=5)
    write_world(world, d)
    return world, d


def test_neo4j_backend_maps_rows_and_params(world_dir):
    _, d = world_dir
    m = MasterDataBackend(d / "master")
    drv = FakeDriver(m)
    b = Neo4jBackend(drv)
    po_no = next(iter(m.pos))
    assert b.get_po(po_no) == m.pos[po_no]
    assert b.get_po("PO-NOPE") is None
    assert drv.log[0][1] == {"po_number": po_no}
    h = next(iter(m.history.values()))
    assert b.invoice_seen(h["vendor_id"], h["invoice_number"])["paid_date"] == h["paid_date"]
    assert b.invoice_seen(h["vendor_id"], "INV-X") is None


def test_find_vendor_exact_then_fuzzy(world_dir):
    _, d = world_dir
    drv = FakeDriver(MasterDataBackend(d / "master"))
    b = Neo4jBackend(drv)
    assert b.find_vendor("Delta Office Mart")["match_score"] == 1.0
    assert all(q != Q.VENDOR_ALL for q, _ in drv.log)  # exact hit: no scan
    assert b.find_vendor("De1ta Office Mart")["vendor_id"] == "V004"  # OCR-noisy name still resolves
    assert b.find_vendor("Totally Unknown Co") is None


def test_agents_give_same_verdicts_on_json_and_neo4j_backends(world_dir):
    world, d = world_dir
    m = MasterDataBackend(d / "master")
    gw = LLMGateway(Settings(mode="mock"))
    a, b = ToolRegistry(m), ToolRegistry(Neo4jBackend(FakeDriver(m)))
    for c in world.cases[:60]:
        ra = process_case(c, gw, a).reasoning
        rb = process_case(c, gw, b).reasoning
        assert ra.model_dump() == rb.model_dump()


def test_loader_batches_and_counts(world_dir):
    _, d = world_dir
    drv = FakeDriver()
    counts = load_graph(drv, d / "master", clear=True)
    assert counts["vendors"] == 25 and counts["items"] == 30 and counts["purchase_orders"] > 50
    queries = [q for q, _ in drv.log]
    assert queries[0] == Q.CLEAR and set(Q.SCHEMA) <= set(queries)
    assert queries.count(Q.LOAD_POS) == math.ceil(counts["purchase_orders"] / 500)
    assert queries.index(Q.LOAD_VENDORS) < queries.index(Q.LOAD_POS) < queries.index(Q.LOAD_HISTORY)


def test_cypher_is_parameterised():
    for q in [Q.GET_PO, Q.INVOICE_SEEN, Q.VENDOR_EXACT]:
        assert "$" in q and "'" not in q  # no string-built literals => no Cypher injection
