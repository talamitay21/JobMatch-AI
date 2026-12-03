# JobMatch AI: status

Last updated: 2026-12-03

## Overall

Status: **all phases built and verified on this machine.** Real-data labels are still pending (see checklist).

| Phase | Scope | Status |
|---|---|---|
| 0 | Scaffolding, venv, pinned deps, Ollama models, Streamlit boots | Completed |
| 1 | Ledger loader, polite description fetcher, cosine baseline | Completed |
| 2 | PostgreSQL + pgvector store, HNSW index, filtered search with citations | Completed |
| 3 | Guardrail, LangGraph router/matcher/SQL/report, Streamlit UI | Completed |
| 4 | Model-agnostic LLM client, FastAPI `/health` `/ingest` `/match` `/ask` | Completed |
| 5 | Labels template, ranking/latency eval, injection eval, pytest, CI | Completed (ranking labels: `Awaiting User Data`) |
| 6 | README, final status | Completed |

| Input | Status |
|---|---|
| `data/Job_Ledger.csv` | Awaiting User Data (copied from your Desktop `Job_Ledger.csv`; 60 rows loaded) |
| `data/resume.pdf` | Awaiting User Data (not present; fixture `tests/fixtures/sample_resume.pdf` is used) |
| `eval/labeled_jobs_template.csv` `fit_label` column | Awaiting User Data (30 rows, all blank) |

## Checklist: files waiting for you

- [ ] Put your real resume at `data/resume.pdf` (the folder currently has no `resume.pdf`; your Desktop has several `Tal_Amitay_Resume_*.pdf` variants, which were deliberately not used).
- [ ] Confirm `data/Job_Ledger.csv` is the file you want (a copy of your Desktop `Job_Ledger.csv`).
- [ ] Fill `fit_label` (`good` / `medium` / `bad`) in `eval/labeled_jobs_template.csv`. The template's 30 rows are fixture jobs, so for a real evaluation replace them with rows from your real ledger.
- [ ] Then run `make ingest`, followed by `python eval/run_eval.py` to get Precision@10 and NDCG@10.

## Commands run and verified outputs

Environment: Windows 11, Python 3.13.14, Docker 28.1.1 (`pgvector/pgvector:pg16`), Ollama installed locally, models `llama3.1:8b` (4.9 GB), `nomic-embed-text` (274 MB), `qwen2.5:3b` (1.9 GB). Compute device: see decisions.

- `docker compose up -d --wait db` -> container healthy.
- `python scripts/ingest.py --no-fetch` -> rows_total 63, loaded 60, skipped_status 1, skipped_empty 2, jobs_stored 60, chunks_stored 60.
- `python scripts/ingest.py` (with fetch) -> `data/descriptions/fetch_summary.json`: fetched 1, skipped 59 (44 with no public http(s) URL, 15 LinkedIn).
- `python scripts/rank_baseline.py` -> top-20 cosine ranking printed (fixture resume, real ledger, 1559 embedding tokens).
- `python -m pytest -q` -> **69 passed** (includes live pgvector tests against the running container).
- Simulated CI: fresh `pgvector/pgvector:pg16` container with the CI credentials on port 5433 -> ruff clean, **69 passed, 0 skipped**.
- `mingw32-make` (from msys64) used as `make`: `db-up`, `lint`, `test` executed and passed; `ingest`, `run`, `api`, `eval` checked with `-n` (dry run).
- `python -m ruff check .` -> All checks passed.
- LangGraph smoke run on live services: stats route -> `by_status` (40 handled, 13 applied, 2 submitted, ...); match route; doc_qa route with citations; report route wrote `exports/matches-*.csv` and `.md`.
- `GET /health` -> `{"status":"ok","database":"ok","model_endpoint":"ok"}`; `POST /ask` stats -> `{"jobs": "60"}`.
- Streamlit: `src/chat_ui.py` served HTTP 200 on port 8501.
- `python eval/injection/run_injection_eval.py` -> see results below.
- `python eval/run_eval.py` -> see results below.

## Measured results (from `eval/results.md`)

Prompt-injection guardrail (32 malicious, 5 benign; synthetic descriptions):
- Block rate 100.0% (32/32), strip rate 100.0% (32/32), false positives 0/5.
- Caveat: the cases were written alongside the rules, so these numbers are in-sample. They are not a held-out measurement.

Ranking and latency (local Ollama, top-5 jobs per query, 3 resume variants):

| Model | p50 latency | p95 latency | Tokens/query | Valid LLM output |
|---|---|---|---|---|
| llama3.1:8b | 27.9 s | 43.8 s | 1412 | 100% |
| qwen2.5:3b | 23.5 s | 46.9 s | 2702 | 67% |

Automated fixture benchmark (proxy labels: good = at least 2 stack technologies match the fixture resume skills): cosine Precision@10 0.800, NDCG@10 0.924 over 30 fixture jobs. The proxy measures keyword overlap, not real fit.

- p95 over 3 queries is not a stable percentile.
- Precision@10 and NDCG@10: awaiting labels (`Awaiting User Data`).

## Architectural decisions

- Router is deterministic keyword rules, not an LLM call. This makes routing testable and free. Unmatched questions default to doc QA.
- The LLM never writes SQL. Stats questions use fixed, parameterized templates, executed through a SELECT-only validator inside a read-only transaction.
- Guardrail runs at ingest (descriptions are sanitized and stored clean) and again before every LLM call (chunks are re-sanitized and wrapped in boundary tags).
- Matching falls back to cosine ranking when the LLM output cannot be parsed or the endpoint fails, and the output says so (`source: cosine-fallback`).
- Scores are clamped to 1-10 instead of rejecting the whole batch. Citations always come from retrieval, never from the model.
- `max_tokens=1200` caps output. Without it, qwen2.5:3b produced a 26k-token runaway generation during the eval.
- The first Ollama embedding call crashed in its CUDA runner ("PTX compiled with an unsupported toolchain"). The server was restarted with `CUDA_VISIBLE_DEVICES=-1`, which made embeddings and llama3.1 work. A later `ollama ps` showed qwen2.5:3b loaded at 100% GPU, so the device used for each model during the eval was not pinned. Treat the latency table as measured on this machine, not as a CPU-only figure.
- No `make` is installed on this Windows machine. The Makefile targets were run as their underlying commands.
- Fixture data is synthetic (fictional employers and a fictional candidate). The four injection payloads are deliberate.
- Ledger rows with `Status = n/a` (resume-variant notes such as "Base resume") are not postings and are skipped. Rows with no company and no title are skipped too.

## Log

- 2026-12-03: Project created at `Desktop/JobMatch-AI` (not in `student_hub`). Git initialized on `main`, author Tal Amitay.
- 2026-12-03: Phase 0 done. Venv created, dependencies pinned in `requirements.txt`, Ollama installed and models pulled.
- 2026-12-03: Phase 1 done. Loader, fetcher (robots.txt, per-domain rate limit, LinkedIn skip, 401/403/429 skip), cosine baseline.
- 2026-12-03: Phase 2 done. pgvector schema, HNSW index, filtered search with citations. One parameter-order bug was found and fixed by review before the first run.
- 2026-12-03: Phase 3 done. Guardrail, LangGraph graph, Streamlit UI. A router-edge bug (`match` vs `matcher`) was caught by the smoke test and fixed.
- 2026-12-03: Phase 4 done. OpenAI-compatible client, FastAPI endpoints (`/health` checked against live DB and model).
- 2026-12-03: Phase 5 done. Pytest suite (48 passing), CI workflow, both evals run. The first ranking eval runaway-generated and was fixed with `max_tokens`.
- 2026-12-03: Phase 6 done. README written with measured numbers only.
- 2026-12-03 (later): Gap-closing round. Added proxy-label fixture benchmark (after a parser bug made every proxy label "bad": PDF text collapses newlines, so the Skills line was not found; fixed and re-run). Human-label metric path covered by unit tests with known values. Added stubbed API and LangGraph flow tests (all routes). Query-time guardrail flags are now persisted to data/guardrail_events.jsonl. A stats test was hiding a fresh-database failure; it now initializes the schema and runs. CI pinned to Python 3.13, the version tested.
