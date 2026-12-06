"""Run one (model slot, prompt version) configuration over cases and reduce to per-case eval records."""
from __future__ import annotations

from dataclasses import dataclass, field

from docflow.agents.fields import field_correctness, flatten_truth, values_equal
from docflow.agents.outputs import CHECK_NAMES
from docflow.agents.pipeline import process_case
from docflow.agents.tools import KnowledgeBackend, ToolRegistry
from docflow.eval.scoring import field_name, score_extraction
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway
from docflow.schemas import Case


@dataclass
class CaseEval:
    case_id: str
    split: str
    expected_status: str
    faults: list[str]
    cls_ok: int
    cls_n: int
    tp: int
    fp: int
    fn: int
    per_field: dict[str, list[int]]
    field_items: list[tuple[float, bool]]        # (confidence, correct) per ground-truth field
    check_ok: list[bool]
    check_conf: list[float]
    verdict_ok: bool
    overall_conf: float
    flagged: bool
    is_exception: bool
    doc_counts: list[dict] = field(default_factory=list)     # per document: type, noisy, tp/fp/fn
    field_errors: list[dict] = field(default_factory=list)   # every wrong field, for error analysis


def eval_case(case: Case, res) -> CaseEval:
    cls_ok = tp = fp = fn = 0
    per: dict[str, list[int]] = {}
    items, doc_counts, errors = [], [], []
    for d in case.documents:
        cls_ok += res.classifications[d.doc_id].doc_type == d.doc_type
        pred = res.extractions[d.doc_id].fields
        truth = flatten_truth(d.doc_type, d.truth)
        t, f_p, f_n, pf, errs = score_extraction(pred, truth)
        tp += t; fp += f_p; fn += f_n
        for k, v in pf.items():
            acc = per.setdefault(k, [0, 0, 0])
            for i in range(3):
                acc[i] += v[i]
        items += [(conf, ok) for _, ok, conf in field_correctness(pred, truth)]
        doc_counts.append({"doc_type": d.doc_type.value, "noisy": d.noisy, "tp": t, "fp": f_p, "fn": f_n})
        errors += [{"case_id": case.case_id, "doc_id": d.doc_id, "doc_type": d.doc_type.value,
                    "field": field_name(k), "key": k, "pred": pv, "truth": tv, "confidence": round(c, 4),
                    "noisy": d.noisy, "faults": [x.value for x in case.faults]} for k, pv, tv, c in errs]
    r = res.reasoning
    ck_ok = [getattr(case.checks, n) == getattr(r, n).passed for n in CHECK_NAMES]
    ck_conf = [getattr(r, n).confidence for n in CHECK_NAMES]
    return CaseEval(
        case_id=case.case_id, split=case.split, expected_status=case.expected_status,
        faults=[f.value for f in case.faults], cls_ok=cls_ok, cls_n=len(case.documents),
        tp=tp, fp=fp, fn=fn, per_field=per, field_items=items, check_ok=ck_ok, check_conf=ck_conf,
        verdict_ok=all(ck_ok), overall_conf=r.overall_confidence, flagged=bool(r.exceptions),
        is_exception=case.expected_status == "exception", doc_counts=doc_counts, field_errors=errors)


def run_config(cases: list[Case], backend: KnowledgeBackend, settings: Settings, slot: str, prompt_version: str,
               ground: bool = False) -> list[CaseEval]:
    gw, tools = LLMGateway(settings), ToolRegistry(backend)
    return [eval_case(c, process_case(c, gw, tools, slot, prompt_version, ground)) for c in cases]
