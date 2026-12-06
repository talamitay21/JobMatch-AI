# JobMatch AI

An agentic RAG system that matches a software engineering resume against a personal job ledger. It runs locally on Ollama and PostgreSQL + pgvector, and every retrieved result carries a citation. Job text is treated as untrusted: a prompt-injection guardrail runs before anything reaches the LLM.

Built by Tal Amitay. MIT License, Copyright (c) 2026 Tal Amitay.

## What it does

- **Ingests** a job ledger CSV and a resume PDF. Rows that are rejected, closed, or duplicates are filtered out, and location, date, and URL fields are normalized.
- **Fetches descriptions** politely: robots.txt is checked, each domain is rate-limited, LinkedIn is never fetched, 401/403/429 responses and bot-block pages are skipped, and results are cached.
- **Retrieves** with pgvector (HNSW, cosine) with city, date-range, and status filters.
- **Routes** questions through a LangGraph workflow to one of four nodes: match, doc Q&A, read-only SQL stats, or report export (CSV and Markdown).
- **Guards** every job description against prompt injection: pattern rules, obfuscation handling, sentence stripping, and boundary tags.
- **Serves** a Streamlit chat and dashboard and a FastAPI service.

## Screenshots

The initial chat screen:

![JobMatch AI chat, initial screen](docs/screenshots/chat-initial.png)

A stats question. The stats route reports the row count, not the rows:

![Stats answer](docs/screenshots/chat-stats.png)

To regenerate them: `pip install -r requirements-dev.txt`, then `python scripts/capture_chat_screenshots.py`, with Ollama and PostgreSQL running. The script uses the Microsoft Edge install on the machine (Playwright, dev-only), so no browser binaries are downloaded or committed. The script also captures a match answer, which lists job titles, companies and source links from the author's private ledger. Do not commit that output to the public repository.

## Architecture

```mermaid
flowchart LR
    CSV[(data/Job_Ledger.csv)] --> L[Loader<br/>filter + normalize]
    PDF[(data/resume.pdf)] --> RP[Resume parser]
    L --> F[Description fetcher<br/>robots.txt, rate limit, cache]
    F --> G[Guardrail<br/>strip injections at ingest]
    G --> E[Chunk + embed<br/>nomic-embed-text]
    E --> V[(PostgreSQL + pgvector<br/>jobs, job_chunks HNSW)]

    UI[Streamlit chat UI] --> R
    API[FastAPI<br/>/health /ingest /match /ask] --> R
    R{LangGraph router}
    R -->|match| M[Matcher]
    R -->|doc_qa| Q[Doc Q&A]
    R -->|stats| S[SQL stats tool<br/>SELECT-only, read-only tx]
    R -->|report| M --> X[Report export<br/>CSV + Markdown]
    M --> G2[Guardrail<br/>re-sanitize + wrap]
    Q --> G2
    G2 --> LLM[LLM client<br/>OpenAI-compatible: Ollama or cloud]
    M --> V
    Q --> V
    S --> V
    RP --> M
```

## Setup

Prerequisites: Python 3.12+, Docker, and [Ollama](https://ollama.com).

```bash
make setup    # venv, pinned deps, pulls llama3.1:8b and nomic-embed-text, creates .env
make db-up    # starts pgvector/pgvector:pg16 with a healthcheck
make run      # Streamlit UI on http://localhost:8501
```

Then `make ingest` loads `data/Job_Ledger.csv` and `data/resume.pdf` (or their fixtures when absent). The FastAPI service runs with `make api`, and `make test` and `make lint` run the test suite and ruff.

On Windows without `make`, run the underlying commands from the Makefile directly (for example `.venv\Scripts\python.exe -m streamlit run src/chat_ui.py`).

Use another OpenAI-compatible provider by setting `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY`, `CHAT_MODEL`, and `EMBED_MODEL` in `.env`. The embedding dimension must match `EMBED_DIM` (768 for `nomic-embed-text`).

## Tests and CI

- `pytest`: 73 tests cover the CSV loader, description fetcher (robots, LinkedIn skip, 403 skip, caching), chunking, guardrail, read-only SQL enforcement, LangGraph routing, pgvector retrieval with filters and citations, and FastAPI endpoints. The pgvector tests run against the live database and are skipped when it is unreachable. One dashboard test calls the LLM and runs only with `JOBMATCH_UI_LLM=1`.
- `.github/workflows/ci.yml` runs ruff and pytest against a `pgvector/pgvector:pg16` service container on Python 3.13. The same steps were run locally against a fresh pgvector container with the CI credentials: 72 passed, 1 skipped (the LLM-backed dashboard test).

## CI/CD

- **Pull requests:** `.github/workflows/ci.yml` runs ruff and pytest (with a pgvector service container) and builds the Docker image without pushing it, so a broken Dockerfile fails the PR. Nothing is published.
- **Push to `main`:** after a successful CI run, `.github/workflows/cd.yml` builds the image and pushes it to GitHub Container Registry (GHCR), tagged `sha-<short commit>` and `latest`.
- **Tag `v*`:** the same workflow also pushes the version tag (for example `1.2.0`) and creates a GitHub Release with generated notes.
- **Image:** `ghcr.io/talamitay21/jobmatch-ai`. One image serves both parts: the default command runs the FastAPI service, and the compose file runs the Streamlit UI with a different command. The image contains no data, models or secrets.
- **Run from the published image:** `docker pull ghcr.io/talamitay21/jobmatch-ai:latest`, then `JOBMATCH_IMAGE=ghcr.io/talamitay21/jobmatch-ai:latest docker compose up -d --no-build`. If the package is private, run `docker login ghcr.io` first with a token that has `read:packages`. Ollama must listen on all interfaces (`OLLAMA_HOST=0.0.0.0`) for the containers to reach it at `host.docker.internal`.
- The workflows only build and publish the image. Nothing is deployed to a server or cloud host.

## Measured results

All numbers below come from `eval/results.md`, generated by the scripts in `eval/`. Nothing is estimated.

### Prompt-injection guardrail

Synthetic job descriptions (`eval/injection/cases.py`). 32 malicious cases across 13 families (including encoded and obfuscated payloads) and 5 benign controls.

| Metric | Result |
|---|---|
| Block rate (flagged) | 32/32 = 100.0% |
| Strip rate (payload removed before the LLM) | 32/32 = 100.0% |
| False positives on benign controls | 0/5 = 0.0% |

These cases were written alongside the detection rules, so the result is in-sample. It shows the rules cover these families, not how they perform on unseen attacks.

### Ranking quality

Two kinds of ranking metric, reported separately:

- **Automated fixture benchmark (proxy labels, not human judgment).** A fixture job counts as good when at least 2 of its stack technologies appear in the fixture resume's skills, medium for 1, bad for 0. Cosine ranking of the 30 fixture jobs gives Precision@10 = 0.800 and NDCG@10 = 0.924 (19 good, 8 medium, 3 bad proxy labels). The proxy rewards keyword overlap, so this checks the pipeline, not real fit.
- **Human labels (real ledger and resume).** 91 postings from the author's own ledger, each labeled good, medium or bad. The labels were proposed by AI models and reviewed by the author. The labels file is private and git-ignored (`data/labeled_jobs.csv`).

Results on the same 91 labels (`eval/results.md`):

| Ranking method | Precision@10 | NDCG@10 |
|---|---|---|
| Cosine similarity (embeddings) | 0.200 | 0.324 |
| Keyword overlap (fixed tech-term list) | 0.500 | 0.447 |
| LLM matcher (llama3.1:8b) | 0.400 | 0.487 |

What these numbers do and do not show:

- **Small sample.** 91 postings, one reviewer. A difference of a few points is within noise.
- **Keyword overlap scored higher than the LLM matcher on Precision@10.** On NDCG@10 the LLM matcher is higher (0.487 against 0.447). The LLM first omitted 15 of 91 jobs from its output. Re-asking for the omitted jobs scored all 91 but left Precision@10 at 0.400; NDCG@10 moved from 0.488 to 0.487.
- **Cosine similarity only for the embedding row.** The embedding ranking does not use the LLM.
- **Most jobs matched on title and company.** 90 of the 91 postings have no description in the cache, so they were embedded from their title and company only. A posting's requirements (for example, a completed M.Sc.) are invisible to every method here. This is the main limit of the results.
- **Labels are not independent ground truth.** They were proposed by AI models and reviewed by the author, so they reflect one person's judgment.

### Latency and token usage

Top-5 matched jobs per query, 3 resume variants, local Ollama:

| Model | p50 latency | p95 latency | Tokens per query | Valid LLM output |
|---|---|---|---|---|
| llama3.1:8b | 28.1 s | 29.3 s | 1,452 | 100% |
| qwen2.5:3b | 10.4 s | 17.8 s | 1,510 | 100% |

These were measured on CPU-only Ollama (2026-12-06). The earlier run (2026-12-03) mixed CPU and GPU, so its latency numbers are not comparable. The p95 figures come from only 3 queries per model, so they are rough. Cost is $0 locally. A cloud provider's per-token price is not measured here.

## Project layout

```
src/
  config.py            settings (.env)
  ingestion/           loader, fetcher, resume parser, pipeline
  vector_store.py      pgvector schema, HNSW index, filtered search, read-only SQL guard
  llm/client.py        OpenAI-compatible client, token accounting
  agents/              guardrail, matcher, sql_tool, report, graph (LangGraph)
  api/main.py          FastAPI service
  chat_ui.py           Streamlit UI
scripts/               ingest, rank_baseline, make_fixtures
eval/                  run_eval.py, injection/, results.md
tests/                 pytest suite and synthetic fixtures
```

## Data and privacy

`data/`, `exports/`, and `.env` are git-ignored. This includes the real job ledger, the resume, the human labels (`data/labeled_jobs.csv`), and the fetched descriptions. The repository shows aggregate results only. `data/labeled_jobs.example.csv` is a fictional file that shows the label format. The fixtures in `tests/fixtures/` are synthetic: fictional employers and a fictional candidate. Job descriptions fetched from the web are cached locally only.

## Status

See [STATUS.md](STATUS.md) for the phase table, the decision log, and the checklist of inputs still awaiting the owner.

## License

MIT. See [LICENSE](LICENSE).
