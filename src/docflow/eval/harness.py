"""Orchestrates the whole evaluation: 4 configs -> CIs -> paired comparisons -> calibration -> threshold."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from docflow.agents.outputs import CHECK_NAMES
from docflow.data.generator import load_cases
from docflow.dsl.compiler import compile_file
from docflow.eval import plots
from docflow.eval.runner import CaseEval, run_config
from docflow.eval.scoring import f1
from docflow.eval.stats import METRICS, EvalSet, bootstrap, ci, paired_diff, point, reliability_bins
from docflow.eval.thresholds import choose_threshold, evaluate_threshold
from docflow.graph.factory import make_backend
from docflow.llm.config import Settings

CONFIGS = [("A", "v1"), ("A", "v2"), ("B", "v1"), ("B", "v2")]
cfg_name = lambda s, v: f"{s}_{v}"
HEADLINE = [("cls_acc", "Classifier accuracy"), ("field_f1", "Extractor field F1"),
            ("verdict_acc", "Reasoner case verdict accuracy")]


def update_workflow_threshold(path: str | Path, t: float) -> None:
    """Rewrite `min_confidence:` in the workflow YAML and prove it still compiles (revert otherwise)."""
    p = Path(path)
    old = p.read_text(encoding="utf-8")
    new, n = re.subn(r"(min_confidence:\s*)[0-9.]+[^\n]*",
                     lambda m: f"{m.group(1)}{min(t, 1.0):.2f}   # set by scripts/run_eval.py (exact FAR bound on dev)",
                     old, count=1)
    if n != 1:
        raise ValueError("no min_confidence found in workflow")
    p.write_text(new, encoding="utf-8")
    try:
        compile_file(p)
    except Exception:
        p.write_text(old, encoding="utf-8")
        raise


def _agg_fields(evals: list[CaseEval]) -> dict[str, list[int]]:
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for e in evals:
        for k, v in e.per_field.items():
            for i in range(3):
                agg[k][i] += v[i]
    return agg


def run_evaluation(data_dir: str, out_dir: str, prod: tuple[str, str] = ("B", "v2"), max_far: float = 0.02,
                   n_boot: int = 1000, seed: int = 0, workflow: str | None = None,
                   settings: Settings | None = None, ground: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = settings or Settings.from_env()
    cases = load_cases(f"{data_dir}/cases.jsonl")
    backend = make_backend(f"{data_dir}/master")

    evals = {cfg_name(*c): run_config(cases, backend, settings, *c, ground=ground) for c in CONFIGS}
    split = lambda name, which: [e for e in evals[name] if e.split == which]
    test = {n: EvalSet.from_cases(n, split(n, "test")) for n in evals}
    dev = {n: EvalSet.from_cases(n, split(n, "dev")) for n in evals}
    P = cfg_name(*prod)

    pts = {n: point(es) for n, es in test.items()}
    boot = bootstrap(test, n_boot, seed)
    cis = {n: {m: ci(boot[n][m]) for m in METRICS} for n in test}

    def cmp(label, a, b):
        return {"label": label, **{m: paired_diff(boot[a][m], boot[b][m], pts[a][m], pts[b][m])
                                   for m in ("cls_acc", "field_f1", "verdict_acc")}}
    comparisons = [cmp("Prompt v1 -> v2 (model A)", "A_v1", "A_v2"), cmp("Prompt v1 -> v2 (model B)", "B_v1", "B_v2"),
                   cmp("Model A -> B (prompt v1)", "A_v1", "B_v1"), cmp("Model A -> B (prompt v2)", "A_v2", "B_v2")]

    es_t = test[P]
    calibration = {
        "fields": {"ece": pts[P]["ece_field"], "ci": cis[P]["ece_field"],
                   "bins": reliability_bins(es_t.f_conf, es_t.f_ok)},
        "checks": {"ece": pts[P]["ece_check"], "ci": cis[P]["ece_check"],
                   "bins": reliability_bins(es_t.c_conf, es_t.c_ok)},
        "cases": {"ece": pts[P]["ece_case"], "ci": cis[P]["ece_case"],
                  "bins": reliability_bins(es_t.overall_conf, es_t.verdict_ok)},
    }

    chosen = choose_threshold(dev[P], max_far)
    t_star = chosen["threshold"]
    test_at_t = evaluate_threshold(es_t, t_star)
    baseline_all_review = {"automation": 0.0, "review_workload": 1.0}

    prod_test = split(P, "test")
    agg = _agg_fields(prod_test)
    per_field = {k: {"tp": v[0], "fp": v[1], "fn": v[2], "f1": f1(*v)} for k, v in sorted(agg.items())}
    noisy_tbl = {}
    for flag in (False, True):
        c = [0, 0, 0]
        for e in prod_test:
            for d in e.doc_counts:
                if d["noisy"] == flag:
                    c[0] += d["tp"]; c[1] += d["fp"]; c[2] += d["fn"]
        noisy_tbl["noisy" if flag else "clean"] = {"tp": c[0], "fp": c[1], "fn": c[2], "f1": f1(*c)}
    approved = (~es_t.flagged) & (es_t.overall_conf >= t_star)
    by_fault = {}
    for fault in ["wrong_amount", "missing_po", "duplicate_invoice", "vendor_mismatch", "quantity_mismatch",
                  "ocr_noise", "(none)"]:
        idx = [i for i, e in enumerate(prod_test) if (fault in e.faults if fault != "(none)" else not e.faults)]
        if idx:
            by_fault[fault] = {"n": len(idx), "verdict_acc": float(es_t.verdict_ok[idx].mean()),
                               "false_approvals": int((approved[idx] & es_t.is_exception[idx]).sum())}

    res = {"setup": {"data_dir": data_dir, "llm_mode": settings.mode, "prod": P, "max_far": max_far,
                     "n_boot": n_boot, "seed": seed, "grounding": ground, "n_dev": dev[P].n, "n_test": es_t.n,
                     "n_cases": len(cases)},
           "configs": {n: {"point": pts[n], "ci": cis[n]} for n in test},
           "comparisons": comparisons, "calibration": calibration,
           "threshold": {"chosen": {k: v for k, v in chosen.items()
                                    if k not in ("thresholds", "dev_point", "dev_far_upper_curve")},
                         "test": test_at_t, "baseline_all_review": baseline_all_review},
           "per_field": per_field, "clean_vs_noisy": noisy_tbl, "by_fault": by_fault}

    # ---- artefacts -------------------------------------------------------------------------
    names = [cfg_name(*c) for c in CONFIGS]
    plots.plot_configs(out / "fig_configs.png", names, pts, cis, HEADLINE,
                       "Model x prompt comparison on the test split")
    plots.plot_reliability(out / "fig_reliability.png",
                           [("Extractor fields", calibration["fields"]["bins"], calibration["fields"]["ece"]),
                            ("Reasoner cases", calibration["cases"]["bins"], calibration["cases"]["ece"])],
                           f"Reliability diagrams, {P.replace('_', ' ')} (test split)")
    plots.plot_thresholds(out / "fig_thresholds.png", chosen["thresholds"], chosen["dev_point"],
                          chosen["dev_far_upper_curve"], t_star if not chosen["approves_nothing"] else 9, max_far,
                          f"Threshold analysis on the dev split, {P.replace('_', ' ')}")
    with open(out / "field_errors.jsonl", "w", encoding="utf-8") as f:   # input to the error-analysis loop
        for e in evals[P]:
            for err in e.field_errors:
                f.write(json.dumps({**err, "split": e.split}, ensure_ascii=False) + "\n")
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    from docflow.eval.report import write_markdown
    write_markdown(res, out / "eval_report.md")
    if workflow:
        update_workflow_threshold(workflow, t_star)
        res["workflow_updated"] = str(workflow)
    return res
