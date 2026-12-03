"""FastAPI service: health, ingestion, matching and LangGraph question routing."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agents.graph import run_query
from src.agents.matcher import MatchEvaluation, parse_filter_dates, run_match
from src.config import get_settings
from src.ingestion.pipeline import run_ingest
from src.ingestion.resume import extract_pdf_text
from src.llm.client import LLMClient
from src.vector_store import VectorStore

app = FastAPI(title="JobMatch AI", version="0.1.0")


class Filters(BaseModel):
    city: str | None = None
    date_from: date | None = None
    date_to: date | None = None
    status: str | None = None


class MatchRequest(BaseModel):
    resume_text: str | None = None
    resume_path: str | None = None
    filters: Filters = Field(default_factory=Filters)
    k: int = Field(default=10, ge=1, le=50)


class MatchResponse(BaseModel):
    matches: list[MatchEvaluation]
    warnings: list[str]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    filters: Filters = Field(default_factory=Filters)
    k: int = Field(default=10, ge=1, le=50)


class AskResponse(BaseModel):
    route: str
    answer: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    matches: list[MatchEvaluation] = Field(default_factory=list)
    stats: list[dict[str, Any]] = Field(default_factory=list)
    export_paths: dict[str, str] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    fetch: bool = True
    embed: bool = True


class HealthResponse(BaseModel):
    status: str
    database: str
    model_endpoint: str
    model_detail: str


def _filters(model: Filters) -> dict[str, Any]:
    return {k: v for k, v in model.model_dump().items() if v not in (None, "")}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    db_ok = VectorStore().ping()
    model_ok, detail = LLMClient().health()
    status = "ok" if db_ok and model_ok else "degraded"
    return HealthResponse(
        status=status,
        database="ok" if db_ok else "unreachable",
        model_endpoint="ok" if model_ok else "unreachable",
        model_detail=detail,
    )


@app.post("/ingest")
def ingest(req: IngestRequest) -> dict[str, Any]:
    report = run_ingest(fetch=req.fetch, embed=req.embed)
    return {
        "ledger_source": report.ledger_source,
        "loaded": report.load.loaded,
        "skipped": report.load.skipped_status + report.load.skipped_empty,
        "jobs_stored": report.jobs_stored,
        "chunks_stored": report.chunks_stored,
        "guard_flagged_jobs": report.guard_flagged_jobs,
        "guard_stripped_sentences": report.guard_stripped_sentences,
        "notes": report.notes,
    }


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest) -> MatchResponse:
    if req.resume_text:
        resume = req.resume_text
    elif req.resume_path:
        path = Path(req.resume_path)
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise HTTPException(status_code=400, detail="resume_path must point to an existing PDF")
        resume = extract_pdf_text(path)
    else:
        raise HTTPException(status_code=400, detail="provide resume_text or resume_path")

    filters = parse_filter_dates(_filters(req.filters))
    matches, warnings = run_match(VectorStore(), LLMClient(), resume, k=req.k, filters=filters)
    return MatchResponse(matches=matches, warnings=warnings)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    state = run_query(req.question, filters=_filters(req.filters), k=req.k)
    return AskResponse(
        route=state.get("route", "doc_qa"),
        answer=state.get("answer", ""),
        citations=state.get("citations", []),
        matches=[MatchEvaluation(**m) for m in state.get("matches", [])],
        stats=state.get("stats_rows", []),
        export_paths=state.get("export_paths", {}),
    )


def settings_snapshot() -> dict[str, str]:
    s = get_settings()
    return {"provider": s.llm_provider, "chat_model": s.chat_model, "embed_model": s.embed_model}
