"""Deterministic stand-in for the LLM (LLM_MODE=mock).

It is a real parser + real check logic, plus simulated mistakes and confidence drawn from the
(model, prompt_version) error rate. Purpose: exercise the whole pipeline and eval harness at
zero cost. It does NOT measure real-LLM quality (see README).
"""
from __future__ import annotations

import datetime as dt
import difflib
import random
import re

from docflow.agents.outputs import (
    CHECK_NAMES, CheckResult, ClassifierOutput, ExtractionResult, FieldValue,
    ReasonerInput, ReasonerOutput,
)
from docflow.agents.tools import ToolRegistry
from docflow.llm.gateway import MockContext
from docflow.schemas import DocType

# ---- OCR repair helpers -----------------------------------------------------------------
_TO_DIGIT = {"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8", "Z": "2"}
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _fix(s: str) -> tuple[str, bool]:
    out = "".join(_TO_DIGIT.get(c, c) for c in s)
    return out, out != s


def _num(s: str):
    f, rep = _fix(s.strip().replace(" ", ""))
    try:
        return float(f.replace(",", "")), rep
    except ValueError:
        return None, True


def _int(s: str):
    v, rep = _num(s)
    return (None, True) if v is None else (int(round(v)), rep)


def _id(s: str, prefix: str):
    s = s.strip()
    parts = s.split("-")
    if len(parts) < 2:
        return (s or None), True
    rep = False
    head = parts[0]
    if head != prefix:
        rep = True
        head = prefix if len(head) == len(prefix) else head
    nums = []
    for p in parts[1:]:
        f, r = _fix(p)
        nums.append(f)
        rep |= r
    return "-".join([head] + nums), rep


def _vid(s: str):
    s = s.strip()
    if not s:
        return None, True
    f, rep = _fix(s[1:])
    return s[0] + f, rep


def _date(s: str):
    s = s.strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d %b %Y"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat(), False
        except ValueError:
            pass
    if "-" in s or "/" in s:
        f, _ = _fix(s)
        for fmt in ("%Y-%m-%d", "%d/%m/%Y"):
            try:
                return dt.datetime.strptime(f, fmt).date().isoformat(), True
            except ValueError:
                pass
        return None, True
    m = re.match(r"^([\dOolISBZ]{1,2})\s*([A-Za-z05]{3})\s*([\dOolISBZ]{4})$", s)
    if m:
        d, mon, y = _fix(m.group(1))[0], m.group(2).replace("0", "O").replace("5", "S"), _fix(m.group(3))[0]
        if mon.title() in _MONTHS:
            try:
                return dt.date(int(y), _MONTHS.index(mon.title()) + 1, int(d)).isoformat(), True
            except ValueError:
                pass
    return None, True


# ---- document parsing -------------------------------------------------------------------
def _lines(text: str) -> list[str]:
    return [l for l in text.split("\n") if l.strip()]


def _val(line: str) -> str:
    return line.partition(":")[2].strip()


def _row(line: str) -> list[str]:
    return [p.strip() for p in line.split("|")]


def parse_document(doc_type: DocType, text: str) -> dict:
    """-> {field: (value, repaired)}. value None with repaired=False means 'confidently absent'."""
    try:
        return _parse(doc_type, _lines(text))
    except (IndexError, ValueError):
        return {}


def _parse(doc_type: DocType, L: list[str]) -> dict:
    out: dict = {}
    if doc_type == DocType.INVOICE:
        out["invoice_number"] = _id(_val(L[1]), "INV")
        out["invoice_date"] = _date(_val(L[2]))
        out["vendor_name"] = (_val(L[3]), False)
        po = _val(L[4])
        out["po_number"] = (None, False) if po in ("-", "") else _id(po, "PO")
        out["subtotal"], out["tax"], out["total"] = (_num(_val(x)) for x in L[-3:])
        for i, r in enumerate(L[6:-3]):
            p = _row(r)
            out[f"lines.{i}.sku"] = _id(p[0], "SKU")
            out[f"lines.{i}.description"] = (p[1], False)
            out[f"lines.{i}.quantity"] = _int(p[2])
            out[f"lines.{i}.unit_price"] = _num(p[3])
            out[f"lines.{i}.amount"] = _num(p[4])
    elif doc_type == DocType.PURCHASE_ORDER:
        out["po_number"] = _id(_val(L[1]), "PO")
        out["po_date"] = _date(_val(L[2]))
        m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", _val(L[3]))
        out["vendor_id"] = _vid(m.group(2)) if m else (None, True)
        out["vendor_name"] = (m.group(1), False) if m else (_val(L[3]), True)
        out["total"] = _num(_val(L[-1]))
        for i, r in enumerate(L[5:-1]):
            p = _row(r)
            out[f"lines.{i}.sku"] = _id(p[0], "SKU")
            out[f"lines.{i}.description"] = (p[1], False)
            out[f"lines.{i}.quantity"] = _int(p[2])
            out[f"lines.{i}.unit_price"] = _num(p[3])
    else:
        out["gr_number"] = _id(_val(L[1]), "GRN")
        out["po_number"] = _id(_val(L[2]), "PO")
        out["receipt_date"] = _date(_val(L[3]))
        for i, r in enumerate(L[5:]):
            p = _row(r)
            out[f"lines.{i}.sku"] = _id(p[0], "SKU")
            out[f"lines.{i}.quantity_received"] = _int(p[1])
    return out


# ---- simulated mistakes + confidence ----------------------------------------------------
def _suspicious(v) -> bool:
    return isinstance(v, str) and bool(re.search(r"[A-Za-z][01258][A-Za-z]|\b[0-9][A-Za-z]{3,}", v))


def _corrupt(v, rng: random.Random):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return max(0, v + rng.choice([-1, 1, 2]))
    if isinstance(v, float):
        return round(v * rng.uniform(0.85, 1.15), 2)
    digits = [i for i, c in enumerate(v) if c.isdigit()]
    if digits:
        i = rng.choice(digits)
        return v[:i] + str((int(v[i]) + rng.randint(1, 9)) % 10) + v[i + 1:]
    return v[:-1] if len(v) > 1 else v


def _field(key: str, v, rep: bool, ctx: MockContext) -> FieldValue:
    rng = ctx.rng
    if v is None:
        conf = rng.uniform(0.1, 0.45) if rep else rng.uniform(0.85, 0.98)
        return FieldValue(value=None, confidence=conf)
    if rng.random() < ctx.error_rate * 0.2:  # simulated LLM slip; confidence only partly reflects it
        return FieldValue(value=_corrupt(v, rng), confidence=rng.uniform(0.35, 0.85))
    if rep or _suspicious(v):
        return FieldValue(value=v, confidence=rng.uniform(0.5, 0.8))
    return FieldValue(value=v, confidence=rng.uniform(0.82, 0.99))


def mock_extract(doc_type: DocType, text: str, ctx: MockContext) -> ExtractionResult:
    parsed = parse_document(doc_type, text)
    return ExtractionResult(
        doc_type=doc_type,
        fields={k: _field(k, v, rep, ctx) for k, (v, rep) in parsed.items()},
    )


# ---- classifier -------------------------------------------------------------------------
_HEADERS = {
    DocType.INVOICE: "TAX INVOICE",
    DocType.PURCHASE_ORDER: "PURCHASE ORDER",
    DocType.GOODS_RECEIPT: "GOODS RECEIPT NOTE",
}
_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z"}


def mock_classify(text: str, ctx: MockContext) -> ClassifierOutput:
    first = next((l for l in text.split("\n") if l.strip()), "").upper()
    first = "".join(_TO_LETTER.get(c, c) for c in first)
    scored = sorted(
        ((difflib.SequenceMatcher(None, first, h).ratio(), t) for t, h in _HEADERS.items()),
        key=lambda x: -x[0],
    )
    ratio, best = scored[0]
    if ctx.rng.random() < ctx.error_rate * 0.2:
        wrong = ctx.rng.choice([t for t in DocType if t != best])
        return ClassifierOutput(doc_type=wrong, confidence=ctx.rng.uniform(0.4, 0.85))
    return ClassifierOutput(doc_type=best, confidence=min(0.99, ctx.rng.uniform(0.72, 0.8) + 0.2 * ratio))


# ---- reasoner ---------------------------------------------------------------------------
def _conf(*confs: float, ctx: MockContext) -> float:
    return max(0.05, min(0.99, min(confs) * ctx.rng.uniform(0.93, 1.0)))


def mock_reason(inp: ReasonerInput, tools: ToolRegistry, ctx: MockContext) -> ReasonerOutput:
    A = "reasoner"
    inv = inp.extractions.get(DocType.INVOICE.value)
    gr = inp.extractions.get(DocType.GOODS_RECEIPT.value)
    f = inv.fields if inv else {}
    g = lambda k: f[k].value if k in f else None
    c = lambda k: f[k].confidence if k in f else 0.1

    po_ref = g("po_number")
    po = tools.call(A, "kg_get_po", po_number=po_ref) if po_ref else None
    results: dict[str, CheckResult] = {}

    results["po_exists"] = CheckResult(
        passed=po is not None, confidence=_conf(c("po_number"), ctx=ctx),
        evidence=f"PO ref {po_ref!r} {'found' if po else 'not found'} in knowledge graph")

    if po is None:
        for n in ("vendor_match", "amount_match", "quantity_match"):
            results[n] = CheckResult(passed=None, confidence=results["po_exists"].confidence,
                                     evidence="no PO on file; not checkable")
    else:
        vend = tools.call(A, "kg_find_vendor", name=g("vendor_name") or "")
        results["vendor_match"] = CheckResult(
            passed=bool(vend and vend["vendor_id"] == po["vendor_id"]),
            confidence=_conf(c("vendor_name"), c("po_number"), ctx=ctx),
            evidence=f"invoice vendor resolves to {vend['vendor_id'] if vend else None}, PO vendor {po['vendor_id']}")

        sub, tot = g("subtotal"), g("total")
        if isinstance(sub, (int, float)) and isinstance(tot, (int, float)):
            ok = abs(sub - po["total"]) <= 0.01 * po["total"] and abs(tot - round(sub * 1.18, 2)) <= 0.02
        else:
            ok = False
        results["amount_match"] = CheckResult(
            passed=ok, confidence=_conf(c("subtotal"), c("total"), ctx=ctx),
            evidence=f"invoice subtotal {sub} vs PO total {po['total']}; total {tot}")

        if gr is None:
            results["quantity_match"] = CheckResult(passed=None, confidence=0.3, evidence="no goods receipt")
        else:
            recv = {}
            for k, fv in gr.fields.items():
                m = re.fullmatch(r"lines\.(\d+)\.sku", k)
                if m:
                    recv[fv.value] = gr.fields.get(f"lines.{m.group(1)}.quantity_received")
            ok, confs, i = True, [], 0
            while f"lines.{i}.sku" in f:
                sku, q = g(f"lines.{i}.sku"), g(f"lines.{i}.quantity")
                r = recv.get(sku)
                confs += [c(f"lines.{i}.quantity"), r.confidence if r else 0.1]
                if r is None or not isinstance(r.value, (int, float)) or not isinstance(q, (int, float)) \
                        or r.value < q:
                    ok = False
                i += 1
            results["quantity_match"] = CheckResult(
                passed=ok, confidence=_conf(*(confs or [0.1]), ctx=ctx),
                evidence=f"{i} invoice lines compared with goods receipt")

    vendor_id = po["vendor_id"] if po else None
    if vendor_id is None and g("vendor_name"):
        v = tools.call(A, "kg_find_vendor", name=g("vendor_name"))
        vendor_id = v["vendor_id"] if v else None
    inv_no = g("invoice_number")
    if vendor_id and inv_no:
        seen = tools.call(A, "history_lookup", vendor_id=vendor_id, invoice_number=inv_no)
        results["not_duplicate"] = CheckResult(
            passed=seen is None, confidence=_conf(c("invoice_number"), ctx=ctx),
            evidence=f"invoice {inv_no} {'already paid on ' + seen['paid_date'] if seen else 'not in history'}")
    else:
        results["not_duplicate"] = CheckResult(passed=True, confidence=0.4, evidence="vendor unknown; cannot check history")

    for n in CHECK_NAMES:  # simulated slip: wrong verdict, lowish confidence
        r = results[n]
        if r.passed is not None and ctx.rng.random() < ctx.error_rate * 0.3:
            results[n] = CheckResult(passed=not r.passed, confidence=ctx.rng.uniform(0.35, 0.8), evidence=r.evidence)

    return ReasonerOutput(
        **results,
        exceptions=[n for n in CHECK_NAMES if results[n].passed is False],
        overall_confidence=min(results[n].confidence for n in CHECK_NAMES),
    )
