"""classify -> extract -> reason for one case (the unit the workflow engine will schedule later)."""
from __future__ import annotations

from dataclasses import dataclass

from docflow.agents.agents import ClassifierAgent, ExtractorAgent, ReasonerAgent
from docflow.agents.outputs import ClassifierOutput, ExtractionResult, ReasonerInput, ReasonerOutput
from docflow.agents.grounding import ground_extraction
from docflow.agents.tools import ScopedRegistry, ToolRegistry
from docflow.llm.gateway import LLMGateway
from docflow.schemas import Case


def select_best_extractions(
    cls_by_doc: dict[str, ClassifierOutput], ext_by_doc: dict[str, ExtractionResult]
) -> dict[str, ExtractionResult]:
    """One extraction per predicted doc type; if two docs share a type keep the more confident."""
    best: dict[str, tuple[float, ExtractionResult]] = {}
    for doc_id, c in cls_by_doc.items():
        cur = best.get(c.doc_type.value)
        if cur is None or c.confidence > cur[0]:
            best[c.doc_type.value] = (c.confidence, ext_by_doc[doc_id])
    return {k: v[1] for k, v in best.items()}


@dataclass
class CaseResult:
    case_id: str
    classifications: dict[str, ClassifierOutput]  # doc_id -> prediction
    extractions: dict[str, ExtractionResult]      # doc_id -> prediction
    reasoning: ReasonerOutput


GROUNDING_TOOLS = ("kg_find_vendor", "kg_find_item", "kg_get_item")


def process_case(case: Case, gw: LLMGateway, tools: ToolRegistry, slot="A", prompt_version="v1",
                 ground: bool = False) -> CaseResult:
    clf = ClassifierAgent(gw, slot, prompt_version)
    ext = ExtractorAgent(gw, slot, prompt_version)
    rea = ReasonerAgent(gw, tools, slot, prompt_version)
    cls, exts = {}, {}
    for d in case.documents:
        cls[d.doc_id] = clf.run(d.text)
        exts[d.doc_id] = ext.run(cls[d.doc_id].doc_type, d.text)
        if ground:   # Phase 9: snap OCR-noisy vendor/description/SKU to the knowledge graph
            exts[d.doc_id] = ground_extraction(exts[d.doc_id], ScopedRegistry(tools, GROUNDING_TOOLS))
    out = rea.run(ReasonerInput(extractions=select_best_extractions(cls, exts)))
    return CaseResult(case.case_id, cls, exts, out)
