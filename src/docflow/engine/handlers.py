"""What each plan step DOES. Shared by every executor (LangGraph and the reference loop)."""
from __future__ import annotations

from dataclasses import dataclass

from docflow.agents.agents import ClassifierAgent, ExtractorAgent, ReasonerAgent
from docflow.agents.outputs import ClassifierOutput, ExtractionResult, ReasonerInput, ReasonerOutput
from docflow.agents.grounding import ground_extraction
from docflow.agents.pipeline import GROUNDING_TOOLS, select_best_extractions
from docflow.agents.tools import ScopedRegistry, ToolRegistry
from docflow.dsl.plan import PlanStep
from docflow.engine.decision import decide
from docflow.engine.models import RunRecord
from docflow.llm.gateway import LLMGateway
from docflow.schemas import DocType


@dataclass
class StepResult:
    next: str | None
    output: dict


class Handlers:
    def __init__(self, gateway: LLMGateway, tools: ToolRegistry):
        self.gw, self.tools = gateway, tools

    def run(self, step: PlanStep, run: RunRecord) -> StepResult:
        return getattr(self, f"_{step.kind}")(step, run)

    # ---- agent steps ------------------------------------------------------------------
    def _agent(self, step: PlanStep, run: RunRecord) -> StepResult:
        d = run.data
        if step.agent == "classifier":
            agent = ClassifierAgent(self.gw, step.slot, step.prompt_version)
            outs = {doc.doc_id: agent.run(doc.text) for doc in run.documents}
            d["classifications"] = {k: v.model_dump(mode="json") for k, v in outs.items()}
            return StepResult(step.next, {"doc_types": {k: v.doc_type.value for k, v in outs.items()}})

        if step.agent == "extractor":
            agent = ExtractorAgent(self.gw, step.slot, step.prompt_version)
            exts = {}
            for doc in run.documents:
                dtype = DocType(d["classifications"][doc.doc_id]["doc_type"])
                exts[doc.doc_id] = agent.run(dtype, doc.text)
                enabled = [x for x in step.tools if x in GROUNDING_TOOLS]   # DSL `tools:` switches grounding on/off
                if enabled:
                    exts[doc.doc_id] = ground_extraction(exts[doc.doc_id], ScopedRegistry(self.tools, enabled))
            d["extractions"] = {k: v.model_dump(mode="json") for k, v in exts.items()}
            return StepResult(step.next, {"fields": {k: len(v.fields) for k, v in exts.items()}})

        if step.agent == "reasoner":
            cls = {k: ClassifierOutput.model_validate(v) for k, v in d["classifications"].items()}
            exts = {k: ExtractionResult.model_validate(v) for k, v in d["extractions"].items()}
            inp = ReasonerInput(extractions=select_best_extractions(cls, exts))
            scoped = ScopedRegistry(self.tools, step.tools)  # DSL narrowing, enforced at runtime
            res = ReasonerAgent(self.gw, scoped, step.slot, step.prompt_version).run(inp)
            d["reasoning"] = res.model_dump(mode="json")
            return StepResult(step.next, {"exceptions": res.exceptions,
                                          "overall_confidence": round(res.overall_confidence, 4)})
        raise ValueError(f"unknown agent {step.agent!r}")

    # ---- decision: auto-approve vs human review -----------------------------------------
    def _decision(self, step: PlanStep, run: RunRecord) -> StepResult:
        r = ReasonerOutput.model_validate(run.data["reasoning"])
        passed, reasons = decide(r, step.min_confidence, step.no_exceptions)
        run.data["decision"] = {"auto_approve": passed, "reasons": reasons,
                                "overall_confidence": r.overall_confidence, "min_confidence": step.min_confidence}
        return StepResult(step.on_pass if passed else step.on_fail, run.data["decision"])

    # ---- terminals (the executor changes the run status) --------------------------------
    def _human_review(self, step: PlanStep, run: RunRecord) -> StepResult:
        return StepResult(None, {"queue": step.queue or "review"})

    def _complete(self, step: PlanStep, run: RunRecord) -> StepResult:
        return StepResult(None, {})
