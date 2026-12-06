"""Auto-approve vs human-review threshold analysis.

A case is auto-approved iff the reasoner flagged no exception AND overall_confidence >= t
(identical to the workflow decision step, see engine/decision.py).
  false approval   = auto-approved but the case truly is a business exception (costly)
  FAR              = false approvals / auto-approved
  automation rate  = auto-approved / all cases   (the rest is the human-review workload)
  leakage          = false approvals / all real exceptions

Intervals here are EXACT binomial (Clopper-Pearson), not bootstrap: when a dev set shows 0 false
approvals, a percentile bootstrap can only ever resample 0 and reports a useless "upper bound = 0".
The exact bound stays honest: certifying FAR <= p with zero observed errors needs about 3/p approvals.
The threshold is CHOSEN on the dev split and REPORTED on the test split.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta

from docflow.eval.stats import EvalSet

GRID = np.append(np.round(np.arange(0.0, 1.0001, 0.01), 2), 1.01)  # 1.01 = approve nothing


def cp_upper(k, n, alpha: float = 0.05):
    """One-sided (1-alpha) upper confidence bound of a binomial proportion. Vectorised; n == 0 -> 0 (vacuous)."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    safe_n = np.maximum(n, 1)
    up = np.where(k >= safe_n, 1.0, beta.ppf(1 - alpha, k + 1, np.maximum(safe_n - k, 1e-9)))
    return np.where(n == 0, 0.0, up)


def cp_interval(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Two-sided exact interval for k successes out of n."""
    if n == 0:
        return 0.0, 1.0
    a = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def min_approvals_to_certify(max_far: float, alpha: float = 0.05) -> int:
    """Approved cases with ZERO false approvals needed before the exact upper bound drops to max_far."""
    return math.ceil(math.log(alpha) / math.log(1 - max_far))


def counts(es: EvalSet, thresholds: np.ndarray):
    approved = (~es.flagged)[:, None] & (es.overall_conf[:, None] >= thresholds[None, :])
    bad = approved & es.is_exception[:, None]
    return approved.sum(axis=0), bad.sum(axis=0)


def sweep(es: EvalSet, thresholds: np.ndarray = GRID) -> dict[str, np.ndarray]:
    A, Bd = counts(es, thresholds)
    return {"approved": A, "false_approvals": Bd, "automation": A / es.n,
            "far": Bd / np.maximum(A, 1), "leakage": Bd / max(int(es.is_exception.sum()), 1)}


def choose_threshold(dev: EvalSet, max_far: float, alpha: float = 0.05, thresholds: np.ndarray = GRID) -> dict:
    """Smallest threshold (= most automation) whose exact 95% upper bound on dev FAR is <= max_far."""
    pt = sweep(dev, thresholds)
    upper = cp_upper(pt["false_approvals"], pt["approved"], alpha)
    ok = (upper <= max_far) & (pt["approved"] > 0)
    if not ok.any():  # nothing can be certified: approve nothing, everything goes to a human
        idx, nothing = len(thresholds) - 1, True
    else:
        idx, nothing = int(np.argmax(ok)), False
    return {"threshold": float(thresholds[idx]), "max_far": max_far, "approves_nothing": nothing,
            "dev_approved": int(pt["approved"][idx]), "dev_false_approvals": int(pt["false_approvals"][idx]),
            "dev_automation": float(pt["automation"][idx]), "dev_far": float(pt["far"][idx]),
            "dev_far_upper95": float(upper[idx]),
            "min_approvals_needed": min_approvals_to_certify(max_far),
            "thresholds": thresholds, "dev_point": pt, "dev_far_upper_curve": upper}


def evaluate_threshold(es: EvalSet, t: float) -> dict:
    """Estimate + exact 95% CI of automation / FAR / leakage at a fixed threshold (use on the held-out split)."""
    A, Bd = (int(x[0]) for x in counts(es, np.array([t])))
    n_exc = int(es.is_exception.sum())
    row = lambda k, n: {"point": k / n if n else 0.0, "lo": cp_interval(k, n)[0], "hi": cp_interval(k, n)[1]}
    return {"automation": row(A, es.n), "far": row(Bd, A), "leakage": row(Bd, n_exc),
            "n_cases": es.n, "n_approved": A, "n_false_approvals": Bd, "n_exceptions": n_exc}
