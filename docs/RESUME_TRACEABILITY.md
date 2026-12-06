# Resume claim -> code map (updated every phase)

| Resume claim | Where it lives | Status |
|---|---|---|
| Synthetic fault-injected dataset | `src/docflow/data/` | Phase 1 done |
| Pydantic structured outputs | `src/docflow/schemas.py` (+ agents) | schemas done; agents Phase 3 |
| Classify / extract / reason agents, per-field confidence | `src/docflow/agents/` (`agents.py`, `outputs.py`) | Phase 3 done (live path untested) |
| Tool allow-lists enforced in code | `agents/tools.py` (`ALLOWED_TOOLS`, `ToolRegistry.call`), `tests/test_agents.py` | Phase 3 done |
| YAML DSL + compiler (validation, line-numbered errors) -> run plan | `src/docflow/dsl/`, `workflows/`, `tests/test_dsl.py` | Phase 5 done |
| FastAPI / PostgreSQL state machine (LangGraph) | `engine/` (models, executor, sql_store), `api/app.py`, `tests/test_engine.py`, `test_sql_store.py`, `test_api.py` | Phase 6 done (LangGraph / SQL / API tested on the author's machine against real PostgreSQL) |
| Neo4j graph queried via Cypher | `src/docflow/graph/queries.py`, `neo4j_backend.py`, `docker-compose.yml` | Phase 4 done, verified on real Neo4j (graph == JSON reference) |
| Field-level F1, bootstrap 95% CIs (1000 resamples), ECE + reliability diagram, auto-approve vs review thresholds, model A/B and prompt v1/v2 comparison | `src/docflow/eval/` (`scoring`, `stats`, `thresholds`, `harness`), `reports/`, `tests/test_eval.py` | Phase 7 done |
| React reviewer console queues low-confidence outputs; corrections saved as labelled examples | `web/` (console), `engine/queue.py`, `engine/examples.py`, `engine/executor.py::review`, `sql_store.py` (`labelled_examples`), `scripts/simulate_reviewer.py`, `scripts/export_examples.py`, `tests/test_engine.py`, `web/tests/` | Phase 8 done (browser-verified: edited fields -> labelled example -> JSONL export; logic + real-API contract tested with `node --test`) |
| Documented error-analysis loop (taxonomy -> fix -> before/after on held-out test; corrections replayed as a regression set) | `docs/ERROR_ANALYSIS.md`, `agents/grounding.py`, `eval/error_analysis.py`, `scripts/error_analysis.py`, `reports/error_analysis.json`, `tests/test_grounding.py` | Phase 9 done |
| One thin LLM wrapper (OpenAI/Anthropic via env), zero-cost mock mode | `src/docflow/llm/` | Phase 2 done |
| CI: Python tests on real Postgres + Neo4j services, eval smoke run, console tests + build | `.github/workflows/ci.yml` | Phase 10 (workflow validated locally by simulating each job on a clean checkout; first hosted run pending) |

## Bullet-by-bullet check (the resume text is only as strong as what is below)
| Resume bullet | What is true in this repo | Do **not** claim |
|---|---|---|
| LLM agents classify/extract/reason with Pydantic structured outputs, per-field confidence, tool allow-lists | all three agents return Pydantic models; `ToolRegistry.call` raises `ToolNotAllowed` and audits; DSL can only narrow, never widen (E204) | accuracy of a real LLM: results are from a deterministic mock |
| YAML DSL + compiler -> run plans executed by FastAPI/PostgreSQL state machine; Neo4j KG via Cypher | 8 invalid fixtures with line-numbered codes; transitions + optimistic locking tested on SQLite and PostgreSQL; graph results equal the JSON reference on a real Neo4j | production scale or a worker queue: runs are synchronous |
| Eval harness: synthetic fault-injected data, field F1, bootstrap CIs, ECE, thresholds | 1500 cases, 6 fault types; case-level paired bootstrap (1000); ECE cross-checked against scikit-learn; threshold chosen on dev with exact bounds, reported on held-out test | that the 2% false-approval target is met on test (CI upper bound 3.0%) |
| React reviewer console queues low-confidence outputs, saves corrections as labelled examples, drives an error-analysis loop | verified in a browser; labels validated against their document text; one full loop documented with before/after (F1 0.980 -> 0.987, 275 fixed, 0 broken) | that grounding raised automation: it did not (35.2% -> 32.6%), and ECE was marginally worse |
