"""Quick sanity run of the agent pipeline over generated cases (full eval harness comes in Phase 7).
    python scripts/run_agents.py --data data --split dev --grid
"""
import argparse
from collections import defaultdict

from docflow.agents.fields import field_correctness, flatten_truth
from docflow.agents.outputs import CHECK_NAMES
from docflow.agents.pipeline import process_case
from docflow.agents.tools import MasterDataBackend, ToolRegistry
from docflow.data.generator import load_cases
from docflow.graph.factory import make_backend
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway
from docflow.schemas import DocType


def run(cases, backend, settings, slot, pv):
    gw, tools = LLMGateway(settings), ToolRegistry(backend)
    cls_ok = cls_n = 0
    fld = []  # (correct, conf)
    chk = defaultdict(lambda: [0, 0])
    for case in cases:
        res = process_case(case, gw, tools, slot, pv)
        for d in case.documents:
            cls_n += 1
            cls_ok += res.classifications[d.doc_id].doc_type == d.doc_type
            fld += [(ok, c) for _, ok, c in field_correctness(
                res.extractions[d.doc_id].fields, flatten_truth(d.doc_type, d.truth))]
        for n in CHECK_NAMES:
            truth, pred = getattr(case.checks, n), getattr(res.reasoning, n).passed
            chk[n][0] += truth == pred
            chk[n][1] += 1
    right = [c for ok, c in fld if ok]
    wrong = [c for ok, c in fld if not ok]
    mean = lambda x: sum(x) / len(x) if x else float("nan")
    print(f"model={settings.model_id(slot)} prompt={pv} cases={len(cases)}")
    print(f"  classifier acc      : {cls_ok / cls_n:.3f}")
    print(f"  extractor field acc : {len(right) / len(fld):.3f}  "
          f"(mean conf correct={mean(right):.3f}, wrong={mean(wrong):.3f})")
    print("  reasoner check acc  : " + ", ".join(f"{n}={a / b:.3f}" for n, (a, b) in chk.items()))
    denied = sum(1 for a in tools.audit if not a["allowed"])
    print(f"  tool calls={len(tools.audit)} denied={denied}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--model", default="A")
    ap.add_argument("--prompt", default="v1")
    ap.add_argument("--grid", action="store_true", help="run A/B x v1/v2")
    a = ap.parse_args()
    cases = [c for c in load_cases(f"{a.data}/cases.jsonl") if c.split == a.split]
    backend = make_backend(f"{a.data}/master")
    settings = Settings.from_env()
    combos = [(s, p) for s in "AB" for p in ("v1", "v2")] if a.grid else [(a.model, a.prompt)]
    for s, p in combos:
        run(cases, backend, settings, s, p)
