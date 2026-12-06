"""The three agents. Each is a thin class: pick model + prompt, call the gateway."""
from __future__ import annotations

from docflow.agents import live, mock_brain
from docflow.agents.outputs import ClassifierOutput, ExtractionResult, ReasonerInput, ReasonerOutput
from docflow.agents.prompts import PROMPTS
from docflow.agents.tools import ToolRegistry
from docflow.llm.gateway import LLMGateway
from docflow.schemas import DocType


class _Base:
    name = ""

    def __init__(self, gateway: LLMGateway, slot: str = "A", prompt_version: str = "v1"):
        self.gw, self.slot, self.pv = gateway, slot, prompt_version
        self.model = gateway.settings.model_id(slot)
        self.system_prompt = PROMPTS[self.name][prompt_version]


class ClassifierAgent(_Base):
    name = "classifier"

    def run(self, text: str) -> ClassifierOutput:
        return self.gw.run(
            agent=self.name, model=self.model, prompt_version=self.pv, input_text=text,
            output_type=ClassifierOutput,
            mock_fn=lambda ctx: mock_brain.mock_classify(text, ctx),
            live_fn=lambda: live.run_pydantic_agent(self.model, ClassifierOutput, self.system_prompt, text),
        )


class ExtractorAgent(_Base):
    name = "extractor"

    def run(self, doc_type: DocType, text: str) -> ExtractionResult:
        user = f"Document type: {doc_type.value}\n\n{text}"
        return self.gw.run(
            agent=self.name, model=self.model, prompt_version=self.pv, input_text=user,
            output_type=ExtractionResult,
            mock_fn=lambda ctx: mock_brain.mock_extract(doc_type, text, ctx),
            live_fn=lambda: live.run_pydantic_agent(self.model, ExtractionResult, self.system_prompt, user),
        )


class ReasonerAgent(_Base):
    name = "reasoner"

    def __init__(self, gateway, tools: ToolRegistry, slot="A", prompt_version="v1"):
        super().__init__(gateway, slot, prompt_version)
        self.tools = tools

    def run(self, inp: ReasonerInput) -> ReasonerOutput:
        user = inp.model_dump_json()
        return self.gw.run(
            agent=self.name, model=self.model, prompt_version=self.pv, input_text=user,
            output_type=ReasonerOutput,
            mock_fn=lambda ctx: mock_brain.mock_reason(inp, self.tools, ctx),
            live_fn=lambda: live.run_pydantic_agent(
                self.model, ReasonerOutput, self.system_prompt, user,
                tools=live.make_tools(self.tools, self.name)),
        )
