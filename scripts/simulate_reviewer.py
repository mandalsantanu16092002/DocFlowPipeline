"""A simulated reviewer that resolves the queue using ground truth (for demos and the error-analysis loop).
    python scripts/simulate_reviewer.py --data data --url http://localhost:8000 --n 20 --reviewer sim
Real exceptions are rejected; wrong extracted fields are corrected (=> labelled examples); everything else approved.
"""
import argparse
from collections import Counter

import httpx

from docflow.agents.fields import flatten_truth, values_equal
from docflow.data.generator import load_cases

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--reviewer", default="sim")
    a = ap.parse_args()
    idx = {}
    for c in load_cases(f"{a.data}/cases.jsonl"):
        for d in c.documents:
            idx[d.doc_id] = (d.doc_type.value, flatten_truth(d.doc_type, d.truth), c.expected_status, d.text)
    done, skipped = Counter(), 0
    with httpx.Client(base_url=a.url, timeout=60) as client:
        for item in client.get("/queue", params={"limit": a.n}).json():
            run = client.get(f"/runs/{item['run_id']}").json()
            corrections, status = {}, "match"
            docs = {d["doc_id"]: d["text"] for d in run["documents"]}
            if any(i not in idx or idx[i][3] != docs[i] for i in docs):
                skipped += 1   # same doc_id, different content: this run came from another dataset (--data mismatch)
                continue
            for doc_id, ext in run["data"]["extractions"].items():
                true_type, truth, status, _ = idx[doc_id]
                if run["data"]["classifications"][doc_id]["doc_type"] != true_type:
                    continue   # a wrong document type cannot be corrected from the console (documented limitation)
                fixes = {k: v for k, v in truth.items()
                         if k in ext["fields"] and not values_equal(ext["fields"][k]["value"], v)}
                if fixes:
                    corrections[doc_id] = fixes
            action = "reject" if status == "exception" else ("correct" if corrections else "approve")
            r = client.post(f"/runs/{item['run_id']}/review", json={
                "action": action, "reviewer": a.reviewer, "corrections": corrections,
                "note": "simulated reviewer (ground truth)"})
            r.raise_for_status()
            done[action] += 1
        print(dict(done), f"skipped {skipped} runs whose documents are not in --data" if skipped else "")
        print("stats:", client.get("/stats").json())
