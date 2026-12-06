# DocFlow: Evaluated LLM Agent Pipeline

LLM agents that classify, extract and reason over invoices, purchase orders and goods receipts, run by a
YAML-defined workflow on a persisted state machine, **measured** by an eval harness, and backed by a human-review
console whose corrections feed an error-analysis loop. Everything runs offline in mock/cached LLM mode (zero API cost).

**Stack:** Python 3.11, Pydantic v2 + Pydantic AI, LangGraph, FastAPI, PostgreSQL (SQLAlchemy 2.0), Neo4j (Cypher),
React (Vite), pytest, numpy / pandas / scikit-learn, Docker Compose, GitHub Actions.

## What is in the repo

| Capability | Where | Phase |
|---|---|---|
| Agents classify / extract / reason with Pydantic structured outputs, per-field confidence, tool allow-lists enforced in code | `src/docflow/agents/` | 3 |
| Knowledge graph queried with Cypher (JSON backend behind the same interface) | `src/docflow/graph/` | 4 |
| YAML process DSL + compiler -> validated run plan (line-numbered errors, data-flow checks, `spec_hash`) | `src/docflow/dsl/`, `workflows/` | 5 |
| Run plans executed by a FastAPI + PostgreSQL state machine (LangGraph or reference loop, optimistic locking, audit trail) | `src/docflow/engine/`, `src/docflow/api/` | 6 |
| Eval harness: synthetic fault-injected data, field F1, paired bootstrap CIs, ECE, thresholds chosen on dev and reported on test | `src/docflow/data/`, `src/docflow/eval/` | 1, 7 |
| React reviewer console: low-confidence queue, edit fields, corrections saved as labelled examples | `web/`, `engine/queue.py`, `engine/examples.py` | 8 |
| Documented error-analysis loop with a measured fix (KG grounding) and a labelled regression set | `docs/ERROR_ANALYSIS.md`, `agents/grounding.py` | 9 |

`docs/RESUME_TRACEABILITY.md` maps every resume claim to the file and test that backs it.

```
 documents ──> classifier ──> extractor ──(KG grounding)──> reasoner (3-way match, Cypher tools) ──> decision
   (text)       Pydantic AI agents, tools gated by ALLOWED_TOOLS                                        │
                                                                          confidence >= threshold ──────┤──> auto-approve
 YAML workflow ──compiler──> run plan ──> state machine (FastAPI + PostgreSQL)                          └──> awaiting_review
                                                                                                             │
  eval harness (F1, CIs, ECE, FAR bound) ──sets threshold──> workflow     React console <─ queue ───────────┘
          ^                                                                     │ corrections
          └────────── error analysis <── labelled examples <───────────────────┘
```

## Headline results (mock LLM, 1500 synthetic cases, held-out test = 1036)
| Metric | Value |
|---|---|
| Field F1, production config (model B, prompt v2, KG grounding) | 0.987 (before grounding 0.980; paired CI of the gain +0.0058 to +0.0075) |
| Auto-approval at a 2% false-approval target | 32.6% automation, 1.2% false approvals (exact 95% CI 0.3-3.0%); threshold chosen on dev only |
| Calibration (field ECE) | 0.094 |
| Reviewer loop | corrections coerced by field type, stored as idempotent `LabelledExample`s, replayed as a regression set |

**Read this carefully:** the "models" are deterministic simulations, so these numbers prove that the pipeline and the
measurement are sound, not how well a real LLM would do. The 2% target is *not* demonstrated on test (the CI upper bound
is 3.0%). Live mode (Pydantic AI adapter, `LLM_MODE=live`) exists but is untested against a real API.

## Quick start (Windows PowerShell; Linux/macOS: use `source .venv/bin/activate`)
```powershell
python -m venv .venv ; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt ; pip install -e .
python scripts/generate_dataset.py --n 300 --seed 42 --out data
pytest -q                                                       # Postgres/Neo4j tests are skipped unless RUN_PG / RUN_NEO4J = 1
python scripts/generate_dataset.py --n 1500 --seed 42 --out data_eval
python scripts/run_eval.py --data data_eval --out reports --max-false-approval 0.02 --write-workflow workflows/invoice_match.yaml
```
Full stack (API + databases + console): see the Phase 6, 4 and 8 sections. CI (`.github/workflows/ci.yml`) runs the
Python tests against real Postgres and Neo4j services, a mock-mode eval smoke run, and the console's tests + build.

## Known limitations
* Mock LLM only validated end to end; the live adapter is unverified. Numbers are not real-model quality.
* Synthetic documents (generated text, not scanned PDFs); the OCR noise is generated, so noise-related gains are partly by construction.
* Tables are created with `create_all` (no Alembic); runs execute synchronously inside the request (no worker queue).
* Console cannot change a document's type or add a field the extractor missed; approve-only reviews create no label.
* The label store validates consistency only at export/replay time, not at write time.
* Grounding assumes closed vocabularies (vendors, catalog items); unknown vendors are flagged, not learned.

## Phase 1: synthetic dataset
Each *case* = invoice (+ PO + goods receipt when a PO exists) with clean ground truth, the
rendered scan-like text the agents see, the injected faults, and per-check labels.
Faults: `wrong_amount`, `missing_po`, `duplicate_invoice`, `vendor_mismatch`,
`quantity_mismatch`, `ocr_noise` (text corrupted, truth stays clean).
Cases are split `dev` (prompt tuning) / `test` (reporting). Master data (vendors, items, POs,
invoice history) is written to `data/master/` and later loaded into Neo4j / PostgreSQL.

## Phase 2: LLM gateway (`src/docflow/llm/`)
All agent calls go through `LLMGateway.run(...)`; behaviour is chosen by env var `LLM_MODE`:

| mode | behaviour | cost |
|---|---|---|
| `mock` (default) | deterministic simulated LLM; error rate depends on model (`mock:A` weaker, `mock:B` stronger) and prompt version (v2 better than v1) | 0 |
| `cached` | replay recorded outputs from `data/llm_cache`; a miss raises `CacheMiss` | 0 |
| `live` | real call (OpenAI or Anthropic via `LLM_PROVIDER`), written through to the cache | API cost |

Note: mock-mode numbers validate the *harness and pipeline*, not real-LLM quality. Real results
come from recording a `live` run once and replaying it in `cached` mode.

## Phase 3: agents (`src/docflow/agents/`)
| Agent | Input -> Pydantic output | Tools (allow-list) |
|---|---|---|
| classifier | document text -> `ClassifierOutput(doc_type, confidence)` | none |
| extractor | text + doc type -> `ExtractionResult`: flat dict of `FieldValue(value, confidence)` | `kg_find_vendor`, `kg_find_item`, `kg_get_item` (read-only, used for Phase 9 grounding) |
| reasoner | extracted docs -> `ReasonerOutput`: 5 `CheckResult(passed, confidence, evidence)` | `kg_find_vendor`, `kg_get_po`, `history_lookup` |

**Allow-lists are enforced in code**: every tool call goes through `ToolRegistry.call(agent, tool, ...)`,
which raises `ToolNotAllowed` and writes an audit record for anything outside `ALLOWED_TOOLS`. In live
mode the Pydantic AI agent is also *constructed* with only its allowed tools (defence in depth).
Only the workflow engine may call `record_decision`.

Prompts are versioned (`prompts.py`, v1 vs v2) so prompt comparisons are reproducible.
Sanity run: `python scripts/run_agents.py --data data --split dev --grid`

## Phase 4: Neo4j knowledge graph (`src/docflow/graph/`)
Vendors, items, purchase orders and previously-paid invoices are loaded into Neo4j; the reasoner's three
tools (`kg_find_vendor`, `kg_get_po`, `history_lookup`) run **Cypher** (`graph/queries.py`) through the same
`KnowledgeBackend` interface as the JSON backend, so the agents are unchanged.

```
(PurchaseOrder)-[:ISSUED_TO]->(Vendor)   (PurchaseOrder)-[:HAS_LINE {idx,quantity,unit_price}]->(Item)
(Vendor)-[:SUPPLIES]->(Item)             (Vendor)-[:HAS_PAID]->(PaidInvoice)
```
```powershell
docker compose up -d neo4j                      # wait ~30s until healthy
python scripts/load_graph.py --master data/master --clear
$env:KG_BACKEND="neo4j" ; python scripts/run_agents.py --data data --split dev
$env:RUN_NEO4J="1" ; pytest tests/test_neo4j_integration.py -q   # reloads data/master, checks Neo4j == JSON reference
```
Cypher uses query parameters only (no string-built queries). OCR-noisy vendor names are resolved with an
exact Cypher match first, then fuzzy ranking over the vendor nodes.

## Phase 5: YAML process DSL + compiler (`src/docflow/dsl/`)
A workflow is a small YAML file (`workflows/invoice_match.yaml`). The compiler turns it into a validated,
topologically-ordered **run plan** (JSON) that the Phase 6 state machine executes.

```powershell
python scripts/compile_workflow.py workflows/invoice_match.yaml          # prints the plan
python scripts/compile_workflow.py workflows/invalid/typo_field.yaml     # prints line-numbered errors
```
Step types: `agent` (classifier / extractor / reasoner, with optional `tools:` narrowing),
`decision` (`auto_approve_if: {no_exceptions, min_confidence}` with `on_pass` / `on_fail`),
`human_review`, `complete`.

| Code | Meaning |
|---|---|
| E001 / E002 | YAML syntax error / duplicate key |
| E100 | wrong structure: unknown field (with "did you mean"), missing field, bad value or range |
| E110 / E111 | field not valid for / missing for this step type |
| E200 / E201 / E207 | duplicate step id / reference to unknown step / unknown `start` |
| E202 / E203 | cycle / unreachable step |
| E204 | tool not in the agent's code-level allow-list (the same `ALLOWED_TOOLS` enforced at runtime) |
| E205 | data-flow: e.g. an extractor with no classifier before it on every path |
| E206 | unknown prompt version |

Errors look like `typo_field.yaml:12: error[E100]: unknown field 'tols' (did you mean 'tools'?)`.
The plan carries a `spec_hash` so persisted runs can be tied to the exact workflow that produced them.

## Phase 6: state-machine execution + API (`src/docflow/engine/`, `src/docflow/api/`)
The compiled run plan is executed as a **persisted state machine**. Run status moves only along
`pending -> running -> awaiting_review | completed | failed` (`awaiting_review -> completed | failed`);
any other transition raises. Every step writes an event row *before* moving on, and saves use
**optimistic locking** (`version`), so two reviewers can't silently overwrite each other.

* **LangGraph** compiles the plan into a `StateGraph` (one node per step, a conditional edge per decision).
  A 10-line reference loop (`ENGINE=simple`) runs the same step handlers; a parity test asserts both agree.
* **PostgreSQL via SQLAlchemy 2.0**: tables `runs` (status, version, JSON state) and `step_events` (audit trail).
* **Decision step**: auto-approve only if the reasoner found no exceptions AND `overall_confidence >= min_confidence`;
  otherwise the run waits in `awaiting_review`. A workflow's `tools:` list narrows the reasoner's tools at runtime.

| Endpoint | Purpose |
|---|---|
| `POST /runs` | submit documents; runs the workflow, returns the run |
| `GET /runs?status=awaiting_review` | the reviewer queue |
| `GET /runs/{id}` | run with full event trail |
| `POST /runs/{id}/review` | `approve` / `correct` (with field corrections) / `reject` |
| `GET /workflow`, `GET /health` | compiled plan, liveness |

```powershell
docker compose up -d postgres
$env:DATABASE_URL="postgresql+psycopg://docflow:docflow@localhost:5432/docflow"
uvicorn docflow.api.app:create_app --factory --port 8000        # Swagger UI: http://localhost:8000/docs
python scripts/submit_cases.py --data data --split dev --n 30   # in a second terminal
$env:RUN_PG="1" ; pytest tests/test_sql_store.py -q             # same contract tests on PostgreSQL
```
Limitations: tables are created with `create_all` (no Alembic migrations yet); runs execute synchronously
inside the request (fine for mock/cached mode, a queue/worker would be needed for slow live LLMs).

## Phase 7: evaluation harness (`src/docflow/eval/`, `reports/`)
```powershell
python scripts/generate_dataset.py --n 1500 --seed 42 --out data_eval     # ~1000 test cases => usable CIs
python scripts/run_eval.py --data data_eval --out reports --max-false-approval 0.02 --write-workflow workflows/invoice_match.yaml
```
| What | How |
|---|---|
| **Field-level F1** | slot-filling counts per ground-truth field (`scoring.py`): match = TP, wrong value = FP+FN, missed = FN, spurious/hallucinated = FP, null==null ignored; per-field and clean-vs-noisy breakdowns |
| **Bootstrap 95% CIs** | 1000 resamples of whole **cases** (fields in a case are correlated), implemented as multinomial weights so two systems share the same resamples -> **paired** differences for model A vs B and prompt v1 vs v2 |
| **Calibration** | ECE over 10 equal-width bins for extractor fields, reasoner checks and the case verdict + reliability diagrams; ECE cross-checked in tests against scikit-learn's binning |
| **Thresholds** | auto-approve iff no flagged exception AND `overall_confidence >= t`. `t` is **chosen on dev** as the lowest value whose exact (Clopper-Pearson) 95% upper bound on the false-approval rate is <= the target, then **reported on held-out test**. The result is written into the workflow YAML and re-compiled |

Why exact binomial bounds for approvals: a percentile bootstrap cannot express uncertainty when zero errors were
observed (it reported an upper bound of 0.000 on the first run and chose `min_confidence = 0`). Certifying a 2%
false-approval rate with zero observed errors needs >= 149 auto-approved dev cases, which is why the harness wants a
~1500-case dataset (the 300-case default cannot certify any threshold, and says so).

### Results (mock LLM mode, 1500 cases, seed 42; full tables in `reports/eval_report.md`)
* Model/prompt effects on field F1 are all significant under the paired bootstrap (e.g. prompt v1->v2 on model B: +0.011, CI [+0.008, +0.015]).
* Production config B/v2 (with Phase 9 KG grounding): field F1 0.987, classifier accuracy 0.990, case-verdict accuracy 0.854, extractor-field ECE 0.094.
* Chosen `min_confidence` 0.67 (dev: 0 false approvals in 159 auto-approved). On the held-out test split: **32.6% automation**, false-approval rate **1.2%** (exact 95% CI 0.3-3.0%, i.e. the 2% target is *not* demonstrated on test). Before grounding it was 0.46 / 35.2% / 1.4%.
* Weakest fields before Phase 9: `lines.*.description`, `vendor_name` (free text hit by OCR noise) - the starting point of the error analysis below.

> **Mock mode caveat:** the "models" are simulated, so these numbers validate the harness and pipeline, not real-LLM quality.

## Phase 8: reviewer console + corrections as labelled examples (`web/`, `engine/queue.py`, `engine/examples.py`)
Low-confidence runs wait in `awaiting_review`. The console lists them **least confident first**, shows the raw document text beside an editable table of extracted fields (confidence as text + bar, not colour alone), the reasoner's five checks and why the run was not auto-approved. Actions: **Approve**, **Save corrections & approve** (`correct`), **Reject** (real exception; edits are still kept as labels).

Every correction is coerced by field type (`coerce_value`; bad input is a 422 and the run stays pending), then stored as an idempotent `LabelledExample` (`<run_id>:<doc_id>`) holding text, truth (after correction), the original prediction + confidence, reviewer and workflow spec hash. These feed the Phase 9 error-analysis loop.

| Endpoint | Purpose |
|---|---|
| `GET /queue` | pending runs, least confident first |
| `GET /stats` | counts by status, auto-approved, labelled examples |
| `GET /examples` | labelled examples |
| `POST /runs/{id}/review` | `approve` / `correct` / `reject` (+ `corrections`) |

```powershell
# terminal 1: API (use your port)
uvicorn docflow.api.app:create_app --factory --port 8001
# terminal 2: submit cases so something is in the queue
python scripts/submit_cases.py --url http://localhost:8001 --n 30
# terminal 3: console (needs Node 18+)
cd web
npm install
$env:VITE_API_TARGET="http://localhost:8001"; npm run dev      # open http://localhost:5173
npm test                                                        # frontend logic + API-contract tests
# optional: let a ground-truth "reviewer" clear the queue, then export labels
python scripts/simulate_reviewer.py --url http://localhost:8001
python scripts/export_examples.py --url http://localhost:8001 --out data/labelled/corrections.jsonl
```
Known limitations: tables are created with `create_all` (no migrations); runs execute synchronously inside the request; the console cannot change document type; a field the extractor missed entirely cannot be added; approve-only reviews create no labelled example (nothing was corrected).

## Phase 9: error-analysis loop (`docs/ERROR_ANALYSIS.md`, `agents/grounding.py`)
The weakest fields were free text hit by OCR noise (`lines.*.description`, `vendor_name`). They are closed vocabularies
in the knowledge graph, so the extractor now **grounds** its output: snap to the canonical vendor/catalog name, fill or
repair description <-> SKU, and cap confidence where they disagree. Grounding uses read-only KG tools under the existing
allow-list and is switched per workflow step (`tools:` on `extract`; `tools: []` disables it).
```powershell
python scripts/error_analysis.py --data data_eval --labelled data/labelled/corrections.jsonl
python scripts/run_eval.py --data data_eval --out reports --max-false-approval 0.02 --write-workflow workflows/invoice_match.yaml
python scripts/run_eval.py --data data_eval --out reports_noground --no-grounding      # ablation
```
Held-out test (mock mode): field F1 0.980 -> 0.987 (paired CI +0.0058..+0.0075), 275 fields fixed, 0 newly broken. Not improved:
automation (35.2% -> 32.6% at the same 2% target) and field calibration (ECE +0.003). Both are stated in the doc.



## Application Preview

### 1. Reviewer Dashboard

Confidence-based review queue with workflow statistics,
automatic approvals, and labelled feedback examples.

![Reviewer Dashboard](docs/screenshots/reviewer_dashboard.png)

### 2. Document Intelligence

Document classification, structured field extraction,
editable predictions, and field-level confidence scores.

![Document Intelligence](docs/screenshots/document_review.png)

### 3. Knowledge Graph Reasoning and Human-in-the-Loop Review

Three-way matching between invoices, purchase orders,
and goods receipts, with evidence-based validation,
exception detection, and human correction controls.

![Human Review](docs/screenshots/human_review.png)

## Evaluation Visualizations

### Model and Prompt Comparison

![Model Comparison](reports/fig_configs.png)

### Confidence Calibration

![Reliability Diagram](reports/fig_reliability.png)

### Automation and False-Approval Threshold

![Threshold Analysis](reports/fig_thresholds.png)

> All reported LLM evaluation metrics are obtained in
> deterministic mock mode and validate the evaluation
> methodology rather than real commercial LLM performance.

[![CI](https://github.com/mandalsantanu16092002/DocFlowPipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/mandalsantanu16092002/DocFlowPipeline/actions/workflows/ci.yml)

