"""Generate the synthetic DocFlow dataset.  Usage:
    python scripts/generate_dataset.py --n 300 --seed 42 --out data
"""
import argparse
import json

from docflow.data.generator import generate_world, write_world

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    stats = write_world(generate_world(a.n, a.seed), a.out)
    print(json.dumps(stats, indent=2))
    print(f"Wrote {a.out}/cases.jsonl and {a.out}/master/*.json")
