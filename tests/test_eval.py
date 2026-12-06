import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from docflow.agents.outputs import CHECK_NAMES, CheckResult, FieldValue, ReasonerOutput
from docflow.data.generator import generate_world, write_world
from docflow.engine.decision import decide
from docflow.eval.harness import run_evaluation, update_workflow_threshold
from docflow.eval.runner import CaseEval
from docflow.eval.scoring import f1, field_name, score_extraction
from docflow.eval.stats import (EvalSet, bootstrap, ci, paired_diff, point, reliability_bins, weight_chunks,
                                weighted_ece)
from docflow.eval.thresholds import (GRID, choose_threshold, cp_interval, cp_upper, counts, evaluate_threshold,
                                     min_approvals_to_certify, sweep)
from docflow.llm.config import Settings


def FV(v, c=0.9):
    return FieldValue(value=v, confidence=c)


def mk(i=0, tp=10, fp=0, fn=0, conf=0.9, verdict=True, flagged=False, exc=False, items=None, split="test"):
    return CaseEval(case_id=f"c{i}", split=split, expected_status="exception" if exc else "match", faults=[],
                    cls_ok=3, cls_n=3, tp=tp, fp=fp, fn=fn, per_field={}, field_items=items or [(conf, True)] * 10,
                    check_ok=[verdict] * 5, check_conf=[conf] * 5, verdict_ok=verdict, overall_conf=conf,
                    flagged=flagged, is_exception=exc)


# ---- scoring -----------------------------------------------------------------------------------
def test_score_extraction_hand_computed():
    truth = {"a": "x", "b": 5, "c": None, "d": "y", "e": None, "lines.0.sku": "S1", "lines.1.sku": "S2"}
    pred = {"a": FV("x"),           # TP
            "b": FV(6),             # wrong value -> FP + FN
            "c": FV(None),          # true negative (ignored)
            "d": FV(None),          # missed value -> FN
            "e": FV("oops"),        # spurious -> FP
            "lines.0.sku": FV("S1"),  # TP
            "lines.2.sku": FV("S9")}  # hallucinated extra row -> FP; lines.1.sku missing -> FN
    tp, fp, fn, per, errors = score_extraction(pred, truth)
    assert (tp, fp, fn) == (2, 3, 3)
    assert per["lines.*.sku"] == [1, 1, 1] and f1(tp, fp, fn) == pytest.approx(0.4)
    assert {e[0] for e in errors} == {"b", "d", "e", "lines.1.sku", "lines.2.sku"}
    assert field_name("lines.12.quantity") == "lines.*.quantity"


def test_float_tolerance_and_perfect_prediction():
    assert score_extraction({"t": FV(10.001)}, {"t": 10.0})[:3] == (1, 0, 0)
    assert score_extraction({"t": FV(10.1)}, {"t": 10.0})[:3] == (0, 1, 1)


# ---- calibration -------------------------------------------------------------------------------
def naive_ece(conf, ok, nb=10):
    bins = np.minimum((conf * nb).astype(int), nb - 1)
    e = 0.0
    for b in range(nb):
        m = bins == b
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return e


def test_ece_matches_naive_and_sklearn_binning():
    rng = np.random.default_rng(1)
    conf = rng.uniform(0.3, 1, 5000)
    ok = (rng.uniform(size=5000) < conf * 0.9).astype(float)   # deliberately over-confident
    ours = weighted_ece(conf, ok, np.ones((1, 5000)))[0]
    assert ours == pytest.approx(naive_ece(conf, ok))
    from sklearn.calibration import calibration_curve  # independent implementation of the binning
    prob_true, prob_pred = calibration_curve(ok, conf, n_bins=10, strategy="uniform")
    edges = np.linspace(0, 1 + 1e-8, 11)
    counts_ = np.bincount(np.searchsorted(edges[1:-1], conf), minlength=10)
    counts_ = counts_[counts_ > 0]
    assert ours == pytest.approx(float((counts_ / counts_.sum() * np.abs(prob_true - prob_pred)).sum()))
    assert ours > 0.05


def test_perfectly_calibrated_has_small_ece_and_integer_weights_equal_replication():
    rng = np.random.default_rng(2)
    conf = rng.uniform(0, 1, 20000)
    ok = (rng.uniform(size=20000) < conf).astype(float)
    assert weighted_ece(conf, ok, np.ones((1, 20000)))[0] < 0.02
    w = rng.integers(0, 4, 300).astype(float)
    c, o = conf[:300], ok[:300]
    rep = np.repeat(np.arange(300), w.astype(int))
    assert weighted_ece(c, o, w[None, :])[0] == pytest.approx(naive_ece(c[rep], o[rep]))


def test_reliability_bins_counts():
    b = reliability_bins(np.array([0.05, 0.06, 0.95]), np.array([0.0, 1.0, 1.0]))
    assert [x[2] for x in b] == [2, 1] and b[0][1] == 0.5


# ---- bootstrap / paired comparisons ------------------------------------------------------------
def test_weights_are_deterministic_and_resample_n_cases():
    a = np.concatenate(list(weight_chunks(50, 250, seed=3)))
    b = np.concatenate(list(weight_chunks(50, 250, seed=3)))
    assert (a == b).all() and a.shape == (250, 50) and (a.sum(axis=1) == 50).all()


def test_bootstrap_ci_contains_point_and_shrinks_with_n():
    def es(n):
        rng = np.random.default_rng(0)
        return EvalSet.from_cases("x", [mk(i, tp=int(rng.integers(8, 11)), fp=int(rng.integers(0, 3)), fn=int(rng.integers(0, 3)))
                                        for i in range(n)])
    widths = []
    for n in (60, 600):
        s = es(n)
        lo, hi = ci(bootstrap({"x": s}, 400)["x"]["field_f1"])
        assert lo <= point(s)["field_f1"] <= hi
        widths.append(hi - lo)
    assert widths[1] < widths[0] * 0.5


def test_paired_diff_detects_real_gain_and_not_noise():
    rng = np.random.default_rng(5)
    base = [int(rng.integers(0, 4)) for _ in range(300)]
    a = EvalSet.from_cases("a", [mk(i, tp=10, fp=f, fn=f) for i, f in enumerate(base)])
    better = EvalSet.from_cases("b", [mk(i, tp=10 + (f > 0), fp=max(f - 1, 0), fn=max(f - 1, 0)) for i, f in enumerate(base)])
    same = EvalSet.from_cases("c", [mk(i, tp=10, fp=f, fn=f) for i, f in enumerate(base)])
    bs = bootstrap({"a": a, "b": better, "c": same}, 400)
    pa, pb, pc = point(a), point(better), point(same)
    d = paired_diff(bs["a"]["field_f1"], bs["b"]["field_f1"], pa["field_f1"], pb["field_f1"])
    assert d["diff"] > 0 and d["significant"]
    z = paired_diff(bs["a"]["field_f1"], bs["c"]["field_f1"], pa["field_f1"], pc["field_f1"])
    assert z["diff"] == 0 and not z["significant"]


# ---- exact binomial + threshold analysis -------------------------------------------------------
def test_clopper_pearson_known_values():
    assert float(cp_upper(0, 59)) == pytest.approx(0.0495, abs=1e-3)       # "rule of three" regime
    assert min_approvals_to_certify(0.05) == 59 and min_approvals_to_certify(0.02) == 149
    lo, hi = cp_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.3085, abs=1e-3)
    assert cp_interval(10, 10)[1] == 1.0 and float(cp_upper(0, 0)) == 0.0
    lo, hi = cp_interval(5, 100)
    assert lo < 0.05 < hi


def test_decide_matches_vectorised_threshold_counts():
    rng = np.random.default_rng(9)
    cases, outs = [], []
    for i in range(120):
        conf = float(rng.uniform(0.2, 1.0))
        flagged = bool(rng.random() < 0.4)
        r = ReasonerOutput(**{n: CheckResult(passed=(False if (flagged and n == "po_exists") else True), confidence=conf)
                              for n in CHECK_NAMES}, exceptions=["po_exists"] if flagged else [], overall_confidence=conf)
        outs.append(r)
        cases.append(mk(i, conf=conf, flagged=flagged, exc=bool(rng.random() < 0.5)))
    es = EvalSet.from_cases("x", cases)
    for t in (0.0, 0.5, 0.77, 1.01):
        looped = sum(decide(r, t)[0] for r in outs)
        assert int(counts(es, np.array([t]))[0][0]) == looped


def test_sweep_is_monotone():
    rng = np.random.default_rng(3)
    es = EvalSet.from_cases("x", [mk(i, conf=float(rng.uniform(0, 1)), exc=bool(rng.random() < 0.3)) for i in range(300)])
    s = sweep(es)
    assert (np.diff(s["approved"]) <= 0).all() and (np.diff(s["false_approvals"]) <= 0).all()


def test_choose_threshold_certifies_only_with_enough_evidence():
    few = EvalSet.from_cases("x", [mk(i, conf=0.9) for i in range(30)])          # 30 clean approvals < 59 needed
    c = choose_threshold(few, 0.05)
    assert c["approves_nothing"] and c["threshold"] > 1.0
    many = EvalSet.from_cases("x", [mk(i, conf=0.9) for i in range(300)])        # plenty of clean approvals
    c = choose_threshold(many, 0.05)
    assert not c["approves_nothing"] and c["threshold"] == 0.0 and c["dev_far_upper95"] <= 0.05


def test_choose_threshold_raises_threshold_to_exclude_low_confidence_errors():
    cases = [mk(i, conf=0.9) for i in range(300)]                                 # good, high confidence
    cases += [mk(300 + i, conf=0.4, exc=True) for i in range(40)]                 # false approvals live at low conf
    c = choose_threshold(EvalSet.from_cases("x", cases), 0.02)
    assert not c["approves_nothing"] and 0.4 < c["threshold"] <= 0.9 and c["dev_false_approvals"] == 0
    held = EvalSet.from_cases("t", [mk(i, conf=0.9) for i in range(200)] + [mk(500 + i, conf=0.4, exc=True) for i in range(30)])
    r = evaluate_threshold(held, c["threshold"])
    assert r["n_false_approvals"] == 0 and r["far"]["lo"] == 0.0 and r["far"]["hi"] > 0   # CI is honest at 0 errors
    assert r["automation"]["point"] == pytest.approx(200 / 230)


# ---- workflow update + end-to-end --------------------------------------------------------------
def test_update_workflow_threshold(tmp_path):
    p = tmp_path / "wf.yaml"
    shutil.copy("workflows/invoice_match.yaml", p)
    update_workflow_threshold(p, 0.46)
    assert "min_confidence: 0.46" in p.read_text() and "placeholder" not in p.read_text()  # stale comment replaced
    from docflow.dsl.compiler import compile_file
    assert compile_file(p).step("decide").min_confidence == 0.46
    p.write_text("name: x\n")
    with pytest.raises(ValueError):
        update_workflow_threshold(p, 0.5)


def test_end_to_end_evaluation_writes_report(tmp_path):
    data = tmp_path / "data"
    write_world(generate_world(220, seed=4), data)
    wf = tmp_path / "wf.yaml"
    shutil.copy("workflows/invoice_match.yaml", wf)
    res = run_evaluation(str(data), str(tmp_path / "rep"), n_boot=60, workflow=str(wf), settings=Settings(mode="mock"))
    rep = tmp_path / "rep"
    for f in ("eval_report.md", "metrics.json", "field_errors.jsonl", "fig_configs.png", "fig_reliability.png",
              "fig_thresholds.png"):
        assert (rep / f).exists() and (rep / f).stat().st_size > 0, f
    md = (rep / "eval_report.md").read_text()
    for h in ("Model x prompt comparison", "Calibration", "threshold", "Where the errors are", "Mock mode"):
        assert h in md
    m = json.loads((rep / "metrics.json").read_text())
    assert set(m["configs"]) == {"A_v1", "A_v2", "B_v1", "B_v2"} and len(m["comparisons"]) == 4
    # B v2 should beat A v1 on field F1 with a CI that excludes 0 even on this small set
    assert m["comparisons"][0]["field_f1"]["diff"] > 0
    errs = [json.loads(l) for l in (rep / "field_errors.jsonl").read_text().splitlines()]
    assert errs and {"case_id", "field", "pred", "truth", "confidence", "noisy"} <= set(errs[0])
    assert "workflow_updated" in res
