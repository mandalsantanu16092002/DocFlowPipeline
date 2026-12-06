import re
from pathlib import Path

import pytest

from docflow.agents.tools import ALLOWED_TOOLS
from docflow.dsl.compiler import CompileError, compile_file, compile_text
from docflow.dsl.plan import RunPlan

WF = Path("workflows")
GOOD = WF / "invoice_match.yaml"


def errors(name):
    with pytest.raises(CompileError) as e:
        compile_file(WF / "invalid" / name)
    return [(d.code, d.line) for d in e.value.diagnostics], e.value


def test_valid_workflow_compiles_to_topological_plan():
    plan = compile_file(GOOD)
    ids = [s.id for s in plan.steps]
    assert plan.start == ids[0] == "classify"
    pos = {s.id: i for i, s in enumerate(plan.steps)}
    for s in plan.steps:  # every edge points forward => acyclic, executable in order
        for t in (s.next, s.on_pass, s.on_fail):
            if t:
                assert pos[t] > pos[s.id]
    assert set(ids) == {"classify", "extract", "reason", "decide", "auto_approve", "human_review"}


def test_plan_resolves_defaults_and_tools():
    plan = compile_file(GOOD)
    reason, classify, decide = plan.step("reason"), plan.step("classify"), plan.step("decide")
    assert (classify.slot, classify.prompt_version, classify.tools) == ("A", "v2", [])
    assert set(reason.tools) == ALLOWED_TOOLS["reasoner"]
    assert (0.0 <= decide.min_confidence <= 1.0, decide.no_exceptions) == (True, True)
    assert plan.step("human_review").queue == "low_confidence"


def test_tools_default_to_allow_list_and_can_be_narrowed():
    text = GOOD.read_text().replace("tools: [kg_find_vendor, kg_get_po, history_lookup]", "tools: [kg_get_po]")
    assert compile_text(text).step("reason").tools == ["kg_get_po"]
    text = GOOD.read_text().replace("    tools: [kg_find_vendor, kg_get_po, history_lookup]\n", "")
    assert set(compile_text(text).step("reason").tools) == ALLOWED_TOOLS["reasoner"]


def test_hash_is_deterministic_and_changes_with_spec():
    a, b = compile_file(GOOD), compile_file(GOOD)
    c = compile_text(re.sub(r"min_confidence:\s*[0-9.]+", "min_confidence: 0.123", GOOD.read_text()))
    assert a.spec_hash == b.spec_hash != c.spec_hash


def test_plan_json_roundtrip():
    plan = compile_file(GOOD)
    assert RunPlan.model_validate_json(plan.model_dump_json()) == plan


@pytest.mark.parametrize("name,expected", [
    ("typo_field.yaml", [("E100", 12)]),
    ("unknown_step.yaml", [("E201", 8)]),
    ("cycle.yaml", [("E202", 12)]),
    ("missing_upstream.yaml", [("E205", 5)]),
    ("tool_not_allowed.yaml", [("E204", 8), ("E204", 17)]),
    ("bad_yaml.yaml", [("E001", 7)]),
    ("bad_threshold.yaml", [("E100", 12)]),
    ("bad_fields.yaml", [("E206", 5), ("E110", 10), ("E111", 12), ("E110", 17)]),
])
def test_invalid_workflows_report_code_and_exact_line(name, expected):
    got, _ = errors(name)
    assert got == expected


def test_error_text_is_human_readable():
    _, e = errors("typo_field.yaml")
    assert "typo_field.yaml:12: error[E100]" in str(e) and "did you mean 'tools'" in str(e)
    _, e = errors("unknown_step.yaml")
    assert "did you mean 'extract'" in str(e)


def test_duplicate_ids_and_keys_and_bad_start():
    base = GOOD.read_text()
    with pytest.raises(CompileError) as e:
        compile_text(base.replace("id: extract", "id: classify", 1))
    assert "E200" in e.value.codes
    with pytest.raises(CompileError) as e:
        compile_text(base.replace("start: classify", "start: nope"))
    assert e.value.codes == ["E207"] and e.value.diagnostics[0].line == 6
    with pytest.raises(CompileError) as e:
        compile_text("name: a\nname: b\nversion: 1\nstart: x\nsteps: []\n")
    assert "E002" in e.value.codes


def test_unreachable_step_and_non_mapping_and_empty():
    text = GOOD.read_text() + "  - id: orphan\n    type: complete\n"
    with pytest.raises(CompileError) as e:
        compile_text(text)
    assert e.value.codes == ["E203"]
    for bad in ["- a\n- b\n", "", "just a string"]:
        with pytest.raises(CompileError):
            compile_text(bad)
