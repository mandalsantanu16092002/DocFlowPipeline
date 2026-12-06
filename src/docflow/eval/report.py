"""Render metrics.json-style results into a readable Markdown report."""
from __future__ import annotations

from pathlib import Path

CONFIG_METRICS = [("cls_acc", "Classifier acc"), ("field_f1", "Field F1"), ("verdict_acc", "Case verdict acc"),
                  ("ece_field", "ECE (fields)"), ("ece_case", "ECE (cases)")]


def _fmt(p: float, ci: tuple) -> str:
    return f"{p:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def _pct(d: dict) -> str:
    return f"{d['point']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}]"


def write_markdown(r: dict, path: str | Path) -> None:
    s, L = r["setup"], []
    add = L.append
    add("# DocFlow evaluation report\n")
    add(f"*LLM mode:* `{s['llm_mode']}` | *data:* `{s['data_dir']}` ({s['n_cases']} cases: {s['n_dev']} dev / "
        f"{s['n_test']} test) | *bootstrap:* {s['n_boot']} case-level resamples, seed {s['seed']} | "
        f"*production config:* **{s['prod'].replace('_', ' ')}**\n")
    if s["llm_mode"] == "mock":
        add("> **Mock mode.** The \"models\" are simulated (deterministic parser + injected mistakes). These numbers "
            "validate the pipeline and the evaluation harness; they do **not** measure real-LLM quality. "
            "Re-run with `LLM_MODE=live` (then replay with `cached`) for real-model results.\n")
    add("All metrics are on the **test** split. Thresholds are chosen on **dev** and only *reported* on test. "
        "Metric intervals are percentile bootstrap 95% CIs resampling whole cases (fields inside a case are "
        "correlated); the approval-rate intervals in section 3 are exact binomial (Clopper-Pearson), because a "
        "bootstrap cannot express uncertainty when zero errors were observed.\n")

    add("## 1. Model x prompt comparison\n")
    add("| config | " + " | ".join(h for _, h in CONFIG_METRICS) + " |")
    add("|---|" + "---|" * len(CONFIG_METRICS))
    for n, v in r["configs"].items():
        add(f"| {n.replace('_', ' ')} | " + " | ".join(_fmt(v["point"][m], v["ci"][m]) for m, _ in CONFIG_METRICS) + " |")
    add("\n![configs](fig_configs.png)\n")
    add("**Paired bootstrap differences** (same resampled cases for both systems; *significant* = the 95% CI "
        "excludes 0):\n")
    add("| comparison | metric | diff | 95% CI | significant |")
    add("|---|---|---|---|---|")
    for c in r["comparisons"]:
        for m, h in (("cls_acc", "Classifier acc"), ("field_f1", "Field F1"), ("verdict_acc", "Case verdict acc")):
            d = c[m]
            add(f"| {c['label']} | {h} | {d['diff']:+.3f} | [{d['lo']:+.3f}, {d['hi']:+.3f}] | "
                f"{'yes' if d['significant'] else 'no'} |")

    add("\n## 2. Calibration\n")
    add("ECE = sum over 10 equal-width confidence bins of (bin share) x |accuracy - mean confidence|. "
        "0 = perfectly calibrated.\n")
    add("| confidence of | ECE [95% CI] |")
    add("|---|---|")
    for k, lab in (("fields", "extractor fields"), ("checks", "reasoner checks"), ("cases", "reasoner case verdict")):
        c = r["calibration"][k]
        add(f"| {lab} | {_fmt(c['ece'], c['ci'])} |")
    add("\n![reliability](fig_reliability.png)\n")
    add("Extractor-field reliability bins (test):\n")
    add("| mean confidence | observed accuracy | n fields |")
    add("|---|---|---|")
    for mc, acc, n in r["calibration"]["fields"]["bins"]:
        add(f"| {mc:.3f} | {acc:.3f} | {n} |")

    th = r["threshold"]
    ch, te = th["chosen"], th["test"]
    add("\n## 3. Auto-approve vs human-review threshold\n")
    add("A case is auto-approved only if the reasoner flagged **no exception** and its overall confidence is >= the "
        "threshold; everything else goes to the human review queue. A *false approval* is an auto-approved case that "
        "truly is a business exception.\n")
    if ch["approves_nothing"]:
        add(f"**No threshold can be certified** (exact 95% upper bound of the false-approval rate <= {ch['max_far']:.1%}) "
            f"on the dev split. With zero false approvals you need at least {ch['min_approvals_needed']} auto-approved dev "
            "cases to certify that target; use a larger dataset or a looser target. Until then the safe policy is: "
            "send everything to human review.\n")
    else:
        add(f"**Chosen `min_confidence` = {ch['threshold']:.2f}**: the lowest threshold whose exact 95% upper bound of "
            f"the dev false-approval rate is <= {ch['max_far']:.1%} (dev: {ch['dev_approved']} approved, "
            f"{ch['dev_false_approvals']} false approvals, upper bound {ch['dev_far_upper95']:.1%}).\n")
        add("Realised on the **held-out test split**:\n")
        add("| quantity | estimate [95% CI] |")
        add("|---|---|")
        add(f"| automation rate (auto-approved / all cases) | {_pct(te['automation'])} |")
        add(f"| human-review workload | {1 - te['automation']['point']:.1%} (all-review baseline: 100%) |")
        add(f"| false-approval rate (false approvals / approved) | {_pct(te['far'])} |")
        add(f"| exception leakage (false approvals / all real exceptions) | {_pct(te['leakage'])} |")
        add(f"\nCounts: {te['n_approved']} auto-approved of {te['n_cases']} test cases, "
            f"{te['n_false_approvals']} false approvals.\n")
    add("![thresholds](fig_thresholds.png)\n")

    add("## 4. Where the errors are (production config, test split)\n")
    add("| field | TP | FP | FN | F1 |")
    add("|---|---|---|---|---|")
    for k, v in sorted(r["per_field"].items(), key=lambda kv: kv[1]["f1"]):
        add(f"| `{k}` | {v['tp']} | {v['fp']} | {v['fn']} | {v['f1']:.3f} |")
    add("\n| documents | TP | FP | FN | F1 |")
    add("|---|---|---|---|---|")
    for k, v in r["clean_vs_noisy"].items():
        add(f"| {k} (OCR noise) | {v['tp']} | {v['fp']} | {v['fn']} | {v['f1']:.3f} |")
    add("\n| injected fault | cases | reasoner verdict accuracy | false approvals |")
    add("|---|---|---|---|")
    for k, v in r["by_fault"].items():
        add(f"| {k} | {v['n']} | {v['verdict_acc']:.3f} | {v['false_approvals']} |")
    add("\nEvery wrong field is listed in `field_errors.jsonl` - the input to the error-analysis loop.\n")
    Path(path).write_text("\n".join(L), encoding="utf-8")
