"""Phase 9: reproducible before/after for KG grounding (the fix found by error analysis).
    python scripts/error_analysis.py --data data_eval --labelled data/labelled/corrections.jsonl --out reports/error_analysis.json
Honest protocol: the error taxonomy and the grounding thresholds were studied on the DEV split only;
the headline before/after is reported on the held-out TEST split with a paired case-level bootstrap.
"""
import argparse
import json
from collections import Counter, defaultdict

import pandas as pd

from docflow.agents.agents import ExtractorAgent
from docflow.agents.grounding import ground_extraction
from docflow.agents.pipeline import GROUNDING_TOOLS
from docflow.agents.tools import ScopedRegistry, ToolRegistry
from docflow.data.generator import load_cases
from docflow.dsl.compiler import compile_file
from docflow.eval.error_analysis import error_kind, family, replay_labelled
from docflow.eval.harness import _agg_fields
from docflow.eval.runner import run_config
from docflow.eval.scoring import f1
from docflow.eval.stats import EvalSet, bootstrap, ci, paired_diff, point
from docflow.graph.factory import make_backend
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway
from docflow.schemas import DocType

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_eval")
    ap.add_argument("--labelled", default="data/labelled/corrections.jsonl")
    ap.add_argument("--out", default="reports/error_analysis.json")
    ap.add_argument("--prod", default="B:v2")
    ap.add_argument("--workflow", default="workflows/invoice_match.yaml")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    slot, pv = a.prod.split(":")
    settings, backend = Settings.from_env(), make_backend(f"{a.data}/master")
    cases = load_cases(f"{a.data}/cases.jsonl")
    res: dict = {"prod": a.prod, "grounding_tools": list(GROUNDING_TOOLS)}

    runs = {}
    for split in ("dev", "test"):
        cs = [c for c in cases if c.split == split]
        runs[split] = {g: run_config(cs, backend, settings, slot, pv, ground=g) for g in (False, True)}

    # ---- 1. taxonomy of the BASELINE errors on DEV (what we studied) --------------------------------
    rows = [dict(family=family(e["key"]), kind=error_kind(e["pred"], e["truth"]), noisy=e["noisy"])
            for ev in runs["dev"][False] for e in ev.field_errors]
    df = pd.DataFrame(rows)
    res["dev_baseline_errors"] = {"total": len(df), "by_family": df.family.value_counts().to_dict()}
    res["dev_taxonomy"] = {fam: df[df.family == fam].kind.value_counts().to_dict()
                           for fam in ("lines.*.description", "vendor_name", "lines.*.sku")}
    res["dev_noisy_share"] = {fam: round(float(df[df.family == fam].noisy.mean()), 3)
                              for fam in ("lines.*.description", "vendor_name", "lines.*.sku")}

    # ---- 2. before/after on DEV and TEST --------------------------------------------------------------
    for split in ("dev", "test"):
        sets = {"before": EvalSet.from_cases("before", runs[split][False]),
                "after": EvalSet.from_cases("after", runs[split][True])}
        pts = {k: point(v) for k, v in sets.items()}
        boot = bootstrap(sets, a.boot, 0)
        agg = {k: _agg_fields(runs[split][g]) for k, g in (("before", False), ("after", True))}
        per_field = {}
        for fam in sorted({family(k) for d in agg.values() for k in d}):
            cnt = {}
            for k, d in agg.items():
                c = [0, 0, 0]
                for key, v in d.items():
                    if family(key) == fam:
                        c = [c[i] + v[i] for i in range(3)]
                cnt[k] = c
            per_field[fam] = {"before_f1": f1(*cnt["before"]), "after_f1": f1(*cnt["after"]),
                              "errors_before": cnt["before"][1] + cnt["before"][2],
                              "errors_after": cnt["after"][1] + cnt["after"][2]}
        eb = {(e["doc_id"], e["key"]) for ev in runs[split][False] for e in ev.field_errors}
        ea = {(e["doc_id"], e["key"]) for ev in runs[split][True] for e in ev.field_errors}
        res[split] = {
            "n_cases": sets["before"].n,
            "before": {m: pts["before"][m] for m in ("field_f1", "ece_field", "verdict_acc")},
            "after": {m: pts["after"][m] for m in ("field_f1", "ece_field", "verdict_acc")},
            "field_f1_ci": {k: ci(boot[k]["field_f1"]) for k in boot},
            "diff": {m: paired_diff(boot["before"][m], boot["after"][m], pts["before"][m], pts["after"][m])
                     for m in ("field_f1", "ece_field", "verdict_acc")},
            "errors_before": len(eb), "errors_after": len(ea),
            "fixed": len(eb - ea), "newly_broken": len(ea - eb),
            "per_field": per_field,
        }

    # ---- 3. regression set: replay reviewer-labelled examples with and without grounding ------------------
    gw, tools = LLMGateway(settings), ToolRegistry(backend)
    step = next(s for s in compile_file(a.workflow).steps if s.agent == "extractor")
    extractor = ExtractorAgent(gw, step.slot, step.prompt_version)   # replay with the model the console really used

    def extract(ground):
        def fn(doc_type, text):
            ext = extractor.run(DocType(doc_type), text)
            if ground:
                ext = ground_extraction(ext, ScopedRegistry(tools, GROUNDING_TOOLS))
            return ext.fields
        return fn
    before, after = replay_labelled(a.labelled, extract(False)), replay_labelled(a.labelled, extract(True))
    res["labelled_regression"] = None if before is None else {"before": before, "after": after}

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, default=float)

    # ---- console summary ------------------------------------------------------------------------------------
    print(f"DEV baseline errors: {res['dev_baseline_errors']['total']}")
    for fam, t in res["dev_taxonomy"].items():
        print(f"  {fam:22s}", t)
    for split in ("dev", "test"):
        r = res[split]
        d = r["diff"]["field_f1"]
        print(f"\n{split.upper()} ({r['n_cases']} cases): field F1 {r['before']['field_f1']:.4f} -> {r['after']['field_f1']:.4f}"
              f"  diff {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]  "
              f"{'SIGNIFICANT' if d['significant'] else 'not significant'}")
        e = r["diff"]["ece_field"]
        print(f"  field ECE {r['before']['ece_field']:.4f} -> {r['after']['ece_field']:.4f}  diff {e['diff']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}]")
        print(f"  errors {r['errors_before']} -> {r['errors_after']}  fixed {r['fixed']}  newly broken {r['newly_broken']}")
        for fam, v in r["per_field"].items():
            if v["errors_before"] != v["errors_after"]:
                print(f"    {fam:28s} F1 {v['before_f1']:.3f} -> {v['after_f1']:.3f}  errors {v['errors_before']} -> {v['errors_after']}")
    lr = res["labelled_regression"]
    print("\nlabelled regression set:", "none yet (no labelled examples file)" if lr is None else
          f"{lr['before']['n_examples']} examples, re-extraction F1 {lr['before']['f1']:.3f} -> {lr['after']['f1']:.3f} "
          f"(stored prediction the reviewer saw: {lr['before']['stored_prediction_f1']:.3f}); worst fields: {lr['before']['worst_fields']}")
