import pytest

from docflow.agents.fields import field_correctness, flatten_truth
from docflow.agents.outputs import CHECK_NAMES
from docflow.agents.pipeline import process_case
from docflow.agents.tools import ALLOWED_TOOLS, MasterDataBackend, ToolNotAllowed, ToolRegistry
from docflow.data.generator import generate_world, write_world
from docflow.llm.config import Settings
from docflow.llm.gateway import LLMGateway
from docflow.schemas import DocType


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    world = generate_world(150, seed=11)
    write_world(world, d)
    return world.cases, MasterDataBackend(d / "master")


def perfect_gateway(tmp_path):
    rates = {(f"mock:{s}", v): 0.0 for s in "AB" for v in ("v1", "v2")}
    return LLMGateway(Settings(mode="mock", cache_dir=tmp_path, mock_error_rates=rates))


# ---- tool allow-lists (enforced in code) ----------------------------------------------
def test_allow_lists_are_least_privilege():
    assert ALLOWED_TOOLS["classifier"] == frozenset()
    # the extractor may only do read-only KG lookups for grounding; no PO / history access, no writes
    assert ALLOWED_TOOLS["extractor"] == frozenset({"kg_find_vendor", "kg_find_item", "kg_get_item"})
    assert "record_decision" not in ALLOWED_TOOLS["reasoner"]


@pytest.mark.parametrize("agent,tool", [
    ("classifier", "kg_get_po"), ("extractor", "kg_get_po"), ("extractor", "record_decision"),
    ("reasoner", "record_decision"), ("unknown_agent", "kg_get_po"),
])
def test_forbidden_tool_calls_raise_and_are_audited(env, agent, tool):
    reg = ToolRegistry(env[1])
    with pytest.raises(ToolNotAllowed):
        reg.call(agent, tool)
    assert reg.audit[-1] == {"agent": agent, "tool": tool, "allowed": False}
    assert reg.decisions == []


def test_allowed_tool_call_works(env):
    reg = ToolRegistry(env[1])
    po = next(iter(env[1].pos))
    assert reg.call("reasoner", "kg_get_po", po_number=po)["po_number"] == po
    reg.call("engine", "record_decision", case_id="x", decision="approve")
    assert reg.decisions


# ---- agents with zero simulated error: logic must be exact ---------------------------------
def test_pipeline_is_exact_when_llm_is_perfect(env, tmp_path):
    cases, backend = env
    gw, reg = perfect_gateway(tmp_path), ToolRegistry(backend)
    cls_wrong = chk_wrong = 0
    fields = []
    for c in cases:
        r = process_case(c, gw, reg)
        for d in c.documents:
            cls_wrong += r.classifications[d.doc_id].doc_type != d.doc_type
            fields += field_correctness(r.extractions[d.doc_id].fields, flatten_truth(d.doc_type, d.truth))
        for n in CHECK_NAMES:
            chk_wrong += getattr(c.checks, n) != getattr(r.reasoning, n).passed
    assert cls_wrong == 0 and chk_wrong == 0
    assert sum(ok for _, ok, _ in fields) / len(fields) > 0.99  # only unrepairable noisy text fails
    assert not [a for a in reg.audit if not a["allowed"]]


def test_confidence_separates_right_from_wrong(env):
    cases, backend = env
    gw, reg = LLMGateway(Settings(mode="mock")), ToolRegistry(backend)
    right, wrong = [], []
    for c in cases:
        r = process_case(c, gw, reg, "A", "v1")
        for d in c.documents:
            for _, ok, conf in field_correctness(r.extractions[d.doc_id].fields, flatten_truth(d.doc_type, d.truth)):
                (right if ok else wrong).append(conf)
    assert wrong and sum(right) / len(right) > sum(wrong) / len(wrong) + 0.2


def test_model_b_v2_beats_model_a_v1(env):
    cases, backend = env
    def acc(slot, pv):
        gw, reg = LLMGateway(Settings(mode="mock")), ToolRegistry(backend)
        ok = n = 0
        for c in cases:
            r = process_case(c, gw, reg, slot, pv)
            for d in c.documents:
                f = field_correctness(r.extractions[d.doc_id].fields, flatten_truth(d.doc_type, d.truth))
                ok += sum(x for _, x, _ in f); n += len(f)
        return ok / n
    assert acc("B", "v2") > acc("A", "v1")


def test_extraction_output_is_validated_schema(env, tmp_path):
    cases, _ = env
    gw = perfect_gateway(tmp_path)
    from docflow.agents.agents import ExtractorAgent
    d = next(d for d in cases[0].documents if d.doc_type == DocType.INVOICE)
    out = ExtractorAgent(gw).run(DocType.INVOICE, d.text)
    assert out.doc_type == DocType.INVOICE and all(0 <= f.confidence <= 1 for f in out.fields.values())
