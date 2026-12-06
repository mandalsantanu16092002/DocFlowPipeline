"""Download labelled examples (reviewer corrections) as JSONL.
    python scripts/export_examples.py --url http://localhost:8000 --out data/labelled/corrections.jsonl
"""
import argparse
import json
from pathlib import Path

import httpx

from docflow.engine.examples import truth_matches_text

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default="data/labelled/corrections.jsonl")
    a = ap.parse_args()
    rows = httpx.get(f"{a.url}/examples", params={"limit": 5000}, timeout=60).json()
    good = [r for r in rows if truth_matches_text(r["text"], r["truth"])]
    if len(good) != len(rows):
        print(f"dropped {len(rows) - len(good)} inconsistent examples (label does not belong to its document text)")
    rows = good
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} labelled examples to {a.out}")
