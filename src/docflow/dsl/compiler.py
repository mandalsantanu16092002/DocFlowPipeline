"""YAML process definition -> validated RunPlan, with line-numbered diagnostics.

Stages: (1) YAML syntax  (2) structure via Pydantic  (3) semantics: ids, references, per-type
fields, tool allow-lists, prompt versions, cycles, reachability, and agent data-flow
(e.g. an extractor must be preceded by a classifier on EVERY path).
All problems found in a stage are reported together, not one at a time.
"""
from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from docflow.agents.prompts import PROMPTS
from docflow.agents.tools import ALLOWED_TOOLS
from docflow.dsl.lines import YamlSyntaxError, line_for, load_with_lines
from docflow.dsl.plan import PlanStep, RunPlan
from docflow.dsl.spec import ALLOWED_FIELDS, OPTIONAL_FIELDS, REQUIRED_FIELDS, WorkflowSpec

# Data-flow contract: which agent must have run before this one (on every path).
REQUIRES = {"classifier": set(), "extractor": {"classifier"}, "reasoner": {"extractor"}}


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    line: int

    def format(self, filename: str = "<workflow>") -> str:
        return f"{filename}:{self.line}: error[{self.code}]: {self.message}"


class CompileError(Exception):
    def __init__(self, diagnostics: list[Diagnostic], filename: str = "<workflow>"):
        self.diagnostics, self.filename = sorted(diagnostics, key=lambda d: (d.line, d.code)), filename
        super().__init__("\n".join(d.format(filename) for d in self.diagnostics))

    @property
    def codes(self) -> list[str]:
        return [d.code for d in self.diagnostics]


_KNOWN_FIELDS = sorted({"name", "version", "description", "start", "defaults", "steps", "id", "type", "slot",
                        "no_exceptions", "min_confidence"} | OPTIONAL_FIELDS)


def _schema_diagnostics(exc: ValidationError, lines) -> list[Diagnostic]:
    out = []
    for e in exc.errors():
        loc = tuple(e["loc"])
        field = loc[-1] if loc else ""
        if e["type"] == "extra_forbidden":
            hint = difflib.get_close_matches(str(field), _KNOWN_FIELDS, n=1)
            msg = f"unknown field {field!r}" + (f" (did you mean {hint[0]!r}?)" if hint else "")
        elif e["type"] == "missing":
            msg = f"missing required field {field!r}"
        else:
            msg = f"{'.'.join(map(str, loc)) or 'document'}: {e['msg']}"
        out.append(Diagnostic("E100", msg, line_for(lines, loc)))
    return out


def _spec_hash(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def compile_text(text: str, filename: str = "<workflow>") -> RunPlan:
    # ---- stage 1: syntax ------------------------------------------------------------
    try:
        data, lines, dups = load_with_lines(text)
    except YamlSyntaxError as e:
        raise CompileError([Diagnostic("E001", f"YAML syntax error: {e.message}", e.line)], filename) from None

    # ---- stage 2: structure ---------------------------------------------------------
    diags = [Diagnostic("E002", m, ln) for ln, m in dups]
    spec = None
    if not isinstance(data, dict):
        diags.append(Diagnostic("E100", "top level must be a mapping (name, version, start, steps, ...)", 1))
    else:
        try:
            spec = WorkflowSpec.model_validate(data)
        except ValidationError as e:
            diags += _schema_diagnostics(e, lines)
    if diags or spec is None:
        raise CompileError(diags, filename)

    # ---- stage 3: semantics ---------------------------------------------------------
    L = lambda *path: line_for(lines, path)
    steps = spec.steps
    index: dict[str, int] = {}
    for i, s in enumerate(steps):
        if s.id in index:
            diags.append(Diagnostic("E200", f"duplicate step id {s.id!r} (first defined on line {L('steps', index[s.id], 'id')})",
                                    L("steps", i, "id")))
        else:
            index[s.id] = i

    if spec.start not in index:
        diags.append(Diagnostic("E207", f"start step {spec.start!r} is not defined", L("start")))

    edges: dict[str, list[str]] = {}
    for i, s in enumerate(steps):
        given = {f for f in OPTIONAL_FIELDS if getattr(s, f) is not None}
        for f in sorted(given - ALLOWED_FIELDS[s.type]):
            diags.append(Diagnostic("E110", f"field {f!r} is not valid for step type {s.type!r}", L("steps", i, f)))
        for f in sorted(REQUIRED_FIELDS[s.type] - given):
            diags.append(Diagnostic("E111", f"step {s.id!r} (type {s.type}) is missing required field {f!r}", L("steps", i)))

        targets = [(f, getattr(s, f)) for f in ("next", "on_pass", "on_fail") if getattr(s, f) is not None
                   and f in ALLOWED_FIELDS[s.type]]
        for f, t in targets:
            if t not in index:
                near = difflib.get_close_matches(t, list(index), n=1)
                diags.append(Diagnostic("E201", f"step {s.id!r}: {f} refers to unknown step {t!r}"
                                        + (f" (did you mean {near[0]!r}?)" if near else ""), L("steps", i, f)))
        edges.setdefault(s.id, [])
        edges[s.id] = [t for _, t in targets if t in index]

        if s.type == "agent" and s.agent:
            allowed = ALLOWED_TOOLS[s.agent]
            for j, tool in enumerate(s.tools or []):
                if tool not in allowed:
                    diags.append(Diagnostic(
                        "E204", f"tool {tool!r} is not in the allow-list of agent {s.agent!r} "
                                f"(allowed: {sorted(allowed) or 'none'})", L("steps", i, "tools", j)))
            pv = s.prompt_version or spec.defaults.prompt_version
            if pv not in PROMPTS[s.agent]:
                diags.append(Diagnostic("E206", f"unknown prompt_version {pv!r} for agent {s.agent!r} "
                                                f"(available: {sorted(PROMPTS[s.agent])})",
                                        L("steps", i, "prompt_version") if s.prompt_version else L("defaults", "prompt_version")))

    if any(d.code in ("E200", "E201", "E207") for d in diags):  # graph analysis needs a sound graph
        raise CompileError(diags, filename)

    # cycles (loops are not allowed: a run plan must be a finite DAG)
    state: dict[str, int] = {}
    order: list[str] = []

    def dfs(n: str, stack: list[str]) -> None:
        state[n] = 1
        for t in edges[n]:
            if state.get(t) == 1:
                i = index[n]
                field = next(f for f in ("next", "on_pass", "on_fail") if getattr(steps[i], f) == t)
                diags.append(Diagnostic("E202", f"cycle: {' -> '.join(stack[stack.index(t):] + [n, t])}",
                                        L("steps", i, field)))
            elif t not in state:
                dfs(t, stack + [n])
        state[n] = 2
        order.append(n)

    dfs(spec.start, [])
    for i, s in enumerate(steps):
        if s.id not in state:
            diags.append(Diagnostic("E203", f"step {s.id!r} is unreachable from start {spec.start!r}", L("steps", i)))
    if any(d.code == "E202" for d in diags):
        raise CompileError(diags, filename)

    topo = list(reversed(order))  # reverse post-order of a DAG = topological order
    preds: dict[str, list[str]] = {n: [] for n in topo}
    for n in topo:
        for t in edges[n]:
            preds[t].append(n)

    # data-flow: required upstream producers must have run on every path
    ran: dict[str, set[str]] = {}
    for n in topo:
        s = steps[index[n]]
        before = set.intersection(*(ran[p] for p in preds[n])) if preds[n] else set()
        need = REQUIRES.get(s.agent, set()) if s.type == "agent" else ({"reasoner"} if s.type == "decision" else set())
        for r in sorted(need - before):
            diags.append(Diagnostic("E205", f"step {s.id!r} needs a {r!r} step to run before it on every path", L("steps", index[n])))
        ran[n] = before | ({s.agent} if s.type == "agent" and s.agent else set())
    if diags:
        raise CompileError(diags, filename)

    # ---- build plan -----------------------------------------------------------------
    plan_steps = []
    for n in topo:
        s = steps[index[n]]
        ps = PlanStep(id=s.id, kind=s.type, next=s.next, on_pass=s.on_pass, on_fail=s.on_fail, queue=s.queue)
        if s.type == "agent":
            ps.agent = s.agent
            ps.slot = s.slot or spec.defaults.slot
            ps.prompt_version = s.prompt_version or spec.defaults.prompt_version
            ps.tools = sorted(s.tools) if s.tools is not None else sorted(ALLOWED_TOOLS[s.agent])
        if s.type == "decision":
            ps.no_exceptions = s.auto_approve_if.no_exceptions
            ps.min_confidence = s.auto_approve_if.min_confidence
        if s.type == "human_review":
            ps.queue = s.queue or "review"
        plan_steps.append(ps)
    return RunPlan(name=spec.name, version=spec.version, spec_hash=_spec_hash(data),
                   start=spec.start, steps=plan_steps)


def compile_file(path: str | Path) -> RunPlan:
    p = Path(path)
    return compile_text(p.read_text(encoding="utf-8"), p.name)
