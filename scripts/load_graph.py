"""Load master data into Neo4j.   python scripts/load_graph.py --master data/master --clear"""
import argparse
import os

from neo4j import GraphDatabase

from docflow.graph.neo4j_backend import load_graph

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--master", default="data/master")
    ap.add_argument("--clear", action="store_true", help="wipe the graph first")
    a = ap.parse_args()
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "docflow_password")))
    driver.verify_connectivity()
    print(load_graph(driver, a.master, clear=a.clear))
    with driver.session() as s:
        print("nodes:", s.run("MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label").data())
        print("rels :", s.run("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS n ORDER BY type").data())
