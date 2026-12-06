"""Runs only against a real Neo4j. It (re)loads YOUR data/master into the graph (same data the
agents use), then checks Neo4j answers == the JSON reference.

    docker compose up -d neo4j
    $env:RUN_NEO4J="1" ; pytest tests/test_neo4j_integration.py -q
"""
import os
from pathlib import Path

import pytest

MASTER = Path(os.getenv("DOCFLOW_MASTER", "data/master"))

pytestmark = [
    pytest.mark.skipif(os.getenv("RUN_NEO4J") != "1", reason="set RUN_NEO4J=1 with docker compose up -d neo4j"),
    pytest.mark.skipif(not MASTER.exists(), reason="run scripts/generate_dataset.py first"),
]


def test_neo4j_matches_master_json():
    from neo4j import GraphDatabase

    from docflow.agents.tools import MasterDataBackend
    from docflow.graph.neo4j_backend import Neo4jBackend, load_graph

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "docflow_password")))
    load_graph(driver, MASTER, clear=True)
    load_graph(driver, MASTER)  # idempotent: loading twice must not duplicate anything
    graph, ref = Neo4jBackend(driver), MasterDataBackend(MASTER)
    for po_no, po in ref.pos.items():
        assert graph.get_po(po_no) == po
    for (vid, inv), h in ref.history.items():
        assert graph.invoice_seen(vid, inv) == h
    assert graph.find_vendor("De1ta Office Mart")["vendor_id"] == ref.find_vendor("De1ta Office Mart")["vendor_id"]
    assert graph.get_po("PO-DOES-NOT-EXIST") is None
