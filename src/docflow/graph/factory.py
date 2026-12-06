"""Pick the knowledge backend from env: KG_BACKEND=json (default, no services) | neo4j."""
from __future__ import annotations

import os

from docflow.agents.tools import KnowledgeBackend, MasterDataBackend


def make_backend(master_dir: str) -> KnowledgeBackend:
    kind = os.getenv("KG_BACKEND", "json").lower()
    if kind == "json":
        return MasterDataBackend(master_dir)
    if kind == "neo4j":
        from neo4j import GraphDatabase  # lazy import

        from docflow.graph.neo4j_backend import Neo4jBackend

        driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "docflow_password")),
        )
        return Neo4jBackend(driver)
    raise ValueError(f"KG_BACKEND must be json or neo4j, got {kind!r}")
