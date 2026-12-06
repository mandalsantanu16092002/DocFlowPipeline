"""Compile a workflow YAML.  python scripts/compile_workflow.py workflows/invoice_match.yaml [--json]"""
import argparse
import sys

from docflow.dsl.compiler import CompileError, compile_file

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    try:
        plan = compile_file(a.file)
    except CompileError as e:
        print(e, file=sys.stderr)
        print(f"\n{len(e.diagnostics)} error(s)", file=sys.stderr)
        sys.exit(1)
    if a.json:
        print(plan.model_dump_json(indent=2))
    else:
        print(f"OK  {plan.name} v{plan.version}  hash={plan.spec_hash[:12]}")
        for s in plan.steps:
            to = s.next or (f"pass->{s.on_pass} fail->{s.on_fail}" if s.kind == "decision" else "(end)")
            extra = f" [{s.agent}/{s.slot}/{s.prompt_version} tools={s.tools}]" if s.kind == "agent" else ""
            print(f"  {s.id:<14}{s.kind:<13}-> {to}{extra}")
