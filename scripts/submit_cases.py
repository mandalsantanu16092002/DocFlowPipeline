"""Send dataset cases (documents only, no ground truth) to the running API and summarise.
    python scripts/submit_cases.py --data data --split dev --n 30 --url http://localhost:8000
"""
import argparse
from collections import Counter

import httpx

from docflow.data.generator import load_cases

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--url", default="http://localhost:8000")
    a = ap.parse_args()
    cases = [c for c in load_cases(f"{a.data}/cases.jsonl") if c.split == a.split][: a.n]
    outcomes, bad_approvals = Counter(), 0
    with httpx.Client(base_url=a.url, timeout=60) as client:
        for c in cases:
            r = client.post("/runs", json={"documents": [{"doc_id": d.doc_id, "text": d.text} for d in c.documents]})
            r.raise_for_status()
            run = r.json()
            outcomes[run["status"] if run["outcome"] is None else f'{run["status"]}/{run["outcome"]}'] += 1
            bad_approvals += run["outcome"] == "auto_approved" and c.expected_status == "exception"
    print(dict(outcomes))
    print(f"auto-approved but actually an exception (false approvals): {bad_approvals}")
