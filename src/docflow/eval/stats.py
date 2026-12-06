"""Bootstrap CIs (case-level resampling), paired comparisons, and ECE.

Why resample CASES, not fields: fields within one document/case are correlated, so resampling
individual fields would make the intervals too narrow. Each bootstrap replicate draws n cases with
replacement; this is implemented as a multinomial weight vector so every metric is a weighted sum
(fast, and two systems evaluated with the same weights give a PAIRED bootstrap).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from docflow.agents.outputs import CHECK_NAMES

N_BINS = 10


@dataclass
class EvalSet:
    name: str
    case_ids: list[str]
    tp: np.ndarray; fp: np.ndarray; fn: np.ndarray          # (n,) field counts per case
    cls_ok: np.ndarray; cls_n: np.ndarray                   # (n,) classifier hits / docs
    checks_ok: np.ndarray                                   # (n, 5) reasoner check correct
    checks_conf: np.ndarray                                 # (n, 5)
    verdict_ok: np.ndarray                                  # (n,) all five checks correct
    overall_conf: np.ndarray                                # (n,)
    flagged: np.ndarray                                     # (n,) reasoner flagged >=1 exception
    is_exception: np.ndarray                                # (n,) ground truth: real business exception
    f_conf: np.ndarray; f_ok: np.ndarray; f_case: np.ndarray    # field-level calibration items
    c_conf: np.ndarray; c_ok: np.ndarray; c_case: np.ndarray    # check-level calibration items

    @property
    def n(self) -> int:
        return len(self.case_ids)

    @classmethod
    def from_cases(cls, name: str, cases: list) -> "EvalSet":
        f = lambda attr, dt=float: np.array([getattr(c, attr) for c in cases], dtype=dt)
        f_conf, f_ok, f_case, c_conf, c_ok, c_case = [], [], [], [], [], []
        for i, c in enumerate(cases):
            for conf, ok in c.field_items:
                f_conf.append(conf); f_ok.append(ok); f_case.append(i)
            for conf, ok in zip(c.check_conf, c.check_ok):
                c_conf.append(conf); c_ok.append(ok); c_case.append(i)
        a = lambda x, dt=float: np.array(x, dtype=dt)
        return cls(
            name=name, case_ids=[c.case_id for c in cases],
            tp=f("tp"), fp=f("fp"), fn=f("fn"), cls_ok=f("cls_ok"), cls_n=f("cls_n"),
            checks_ok=np.array([c.check_ok for c in cases], dtype=float),
            checks_conf=np.array([c.check_conf for c in cases], dtype=float),
            verdict_ok=f("verdict_ok"), overall_conf=f("overall_conf"),
            flagged=f("flagged", bool), is_exception=f("is_exception", bool),
            f_conf=a(f_conf), f_ok=a(f_ok), f_case=a(f_case, int),
            c_conf=a(c_conf), c_ok=a(c_ok), c_case=a(c_case, int),
        )


# ---- calibration ---------------------------------------------------------------------------
def weighted_ece(conf: np.ndarray, ok: np.ndarray, W: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """ECE = sum_b (n_b / N) * |accuracy_b - mean_confidence_b| over equal-width bins.
    W: (B, m) non-negative item weights -> returns (B,) ECE values (B=1 with W=ones for the point estimate)."""
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    onehot = np.zeros((len(conf), n_bins))
    onehot[np.arange(len(conf)), bins] = 1.0
    Wb = W @ onehot
    Cb = (W * conf) @ onehot
    Ab = (W * ok) @ onehot
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(Wb > 0, np.abs(Ab / Wb - Cb / Wb), 0.0)
    tot = np.maximum(Wb.sum(axis=1, keepdims=True), 1e-12)
    return (Wb / tot * gap).sum(axis=1)


def reliability_bins(conf: np.ndarray, ok: np.ndarray, n_bins: int = N_BINS):
    """-> (mean_conf, accuracy, count) per non-empty bin, for the reliability diagram."""
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    out = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out.append((conf[m].mean(), ok[m].mean(), int(m.sum())))
    return out


# ---- metrics as weighted sums -------------------------------------------------------------
METRICS = (["field_f1", "field_precision", "field_recall", "cls_acc", "verdict_acc",
            "ece_field", "ece_check", "ece_case"] + [f"check_{n}" for n in CHECK_NAMES])


def metrics(es: EvalSet, W: np.ndarray) -> dict[str, np.ndarray]:
    tp, fp, fn = W @ es.tp, W @ es.fp, W @ es.fn
    nn = W.sum(axis=1)
    out = {
        "field_f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1),
        "field_precision": tp / np.maximum(tp + fp, 1),
        "field_recall": tp / np.maximum(tp + fn, 1),
        "cls_acc": (W @ es.cls_ok) / np.maximum(W @ es.cls_n, 1),
        "verdict_acc": (W @ es.verdict_ok) / nn,
        "ece_field": weighted_ece(es.f_conf, es.f_ok, W[:, es.f_case]),
        "ece_check": weighted_ece(es.c_conf, es.c_ok, W[:, es.c_case]),
        "ece_case": weighted_ece(es.overall_conf, es.verdict_ok, W),
    }
    for j, name in enumerate(CHECK_NAMES):
        out[f"check_{name}"] = (W @ es.checks_ok[:, j]) / nn
    return out


def point(es: EvalSet) -> dict[str, float]:
    return {k: float(v[0]) for k, v in metrics(es, np.ones((1, es.n))).items()}


def weight_chunks(n: int, B: int, seed: int, chunk: int = 100):
    """Multinomial case-resampling weights, in chunks. Same (n, B, seed) => same weights => paired."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < B:
        c = min(chunk, B - done)
        yield rng.multinomial(n, np.full(n, 1.0 / n), size=c).astype(float)
        done += c


def bootstrap(sets: dict[str, EvalSet], B: int = 1000, seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """-> {set_name: {metric: (B,) array}}; all sets resampled with identical weights (paired)."""
    ns = {es.n for es in sets.values()}
    assert len(ns) == 1, "paired bootstrap needs the same cases in every set"
    n = ns.pop()
    acc: dict[str, dict[str, list]] = {k: {m: [] for m in METRICS} for k in sets}
    for W in weight_chunks(n, B, seed):
        for k, es in sets.items():
            for m, v in metrics(es, W).items():
                acc[k][m].append(v)
    return {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in acc.items()}


def ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(samples, [a, 1 - a])
    return float(lo), float(hi)


def paired_diff(boot_a: np.ndarray, boot_b: np.ndarray, point_a: float, point_b: float) -> dict:
    """b - a with a paired-bootstrap 95% CI; 'significant' if the CI excludes 0."""
    d = boot_b - boot_a
    lo, hi = ci(d)
    return {"diff": point_b - point_a, "lo": lo, "hi": hi, "significant": bool(lo > 0 or hi < 0)}
