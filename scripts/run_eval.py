"""Run the full evaluation and write reports/.
    python scripts/run_eval.py --data data --out reports --max-false-approval 0.02
    python scripts/run_eval.py --write-workflow workflows/invoice_match.yaml   # also set min_confidence from the analysis
"""
import argparse
import json

from docflow.eval.harness import run_evaluation

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--prod", default="B:v2", help="production config as SLOT:PROMPT, e.g. B:v2")
    ap.add_argument("--max-false-approval", type=float, default=0.02)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--write-workflow", default=None)
    ap.add_argument("--no-grounding", action="store_true", help="disable KG grounding of extractions (ablation)")
    a = ap.parse_args()
    slot, pv = a.prod.split(":")
    r = run_evaluation(a.data, a.out, (slot, pv), a.max_false_approval, a.boot, a.seed, a.write_workflow,
                       ground=not a.no_grounding)
    p = r["configs"][f"{slot}_{pv}"]
    t = r["threshold"]
    print(f"production config {slot} {pv}: field F1={p['point']['field_f1']:.3f}  "
          f"cls acc={p['point']['cls_acc']:.3f}  verdict acc={p['point']['verdict_acc']:.3f}  "
          f"ECE(fields)={p['point']['ece_field']:.3f}")
    c = t["chosen"]
    if c["approves_nothing"]:
        print(f"NO threshold certifiable at FAR<={c['max_far']} (need >= {c['min_approvals_needed']} zero-error approvals on dev)")
    else:
        print(f"chosen min_confidence={c['threshold']:.2f} (dev: {c['dev_approved']} approved, "
              f"{c['dev_false_approvals']} false, exact upper95={c['dev_far_upper95']:.3f}, target {c['max_far']})")
    te = t["test"]
    print(f"TEST: automation={te['automation']['point']:.1%}  false-approval rate={te['far']['point']:.1%}  "
          f"approved={te['n_approved']}/{te['n_cases']}  false approvals={te['n_false_approvals']}")
    for cmp in r["comparisons"]:
        d = cmp["field_f1"]
        print(f"  {cmp['label']:<28} field F1 diff {d['diff']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] "
              f"{'SIGNIFICANT' if d['significant'] else 'not significant'}")
    print(f"report: {a.out}/eval_report.md")
