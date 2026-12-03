"""End-to-end ingestion: ledger -> descriptions -> guardrail -> chunks -> embeddings -> pgvector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.agents.guardrail import persist_events, sanitize_untrusted
from src.config import get_settings
from src.ingestion.fetcher import (
    FetchSummary,
    fetch_descriptions,
    load_cached_description,
)
from src.ingestion.loader import JobRecord, LoadReport, load_ledger


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks, preferring to break on whitespace."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def job_document(job: JobRecord) -> str:
    """Text that represents one job for embedding (title, company, place, sanitized description)."""
    header = f"{job.title} at {job.company or 'unknown company'}. Location: {job.city or 'unspecified'}."
    return f"{header} {job.description}".strip()


@dataclass
class IngestReport:
    ledger_source: str
    load: LoadReport
    fetch: FetchSummary | None = None
    jobs_stored: int = 0
    chunks_stored: int = 0
    guard_flagged_jobs: int = 0
    guard_stripped_sentences: int = 0
    notes: list[str] = field(default_factory=list)


def resolve_ledger(preferred: Path | None = None) -> tuple[Path, str]:
    settings = get_settings()
    candidate = preferred or settings.ledger_path
    if candidate.exists():
        return candidate, "data"
    return settings.fixture_ledger_path, "fixture"


def run_ingest(
    ledger_path: Path | None = None,
    fetch: bool = True,
    embed: bool = True,
    store=None,
    llm=None,
    descriptions_dir: Path | None = None,
) -> IngestReport:
    from src.llm.client import LLMClient
    from src.vector_store import VectorStore

    settings = get_settings()
    path, source = resolve_ledger(ledger_path)
    records, load_report = load_ledger(path)
    report = IngestReport(ledger_source=f"{source}:{path.name}", load=load_report)

    cache_dir = descriptions_dir or (
        settings.descriptions_dir if source == "data" else settings.fixture_ledger_path.parent / "descriptions"
    )
    if fetch and source == "data":
        report.fetch = fetch_descriptions(records, cache_dir=cache_dir)
    elif source == "fixture":
        report.notes.append("Using fixture ledger; descriptions read from tests/fixtures/descriptions/.")

    store = store or VectorStore()
    llm = llm or (LLMClient() if embed else None)
    store.init_schema()

    events_path = settings.data_dir / "guardrail_events.jsonl"
    for job in records:
        raw = load_cached_description(job.job_id, cache_dir) or ""
        guard = sanitize_untrusted(raw)
        if guard.flagged:
            report.guard_flagged_jobs += 1
            report.guard_stripped_sentences += guard.stripped_count
            persist_events(guard.events, source=job.job_id, path=events_path)
        job.description = guard.text
        store.upsert_job(job, description=guard.text)
        report.jobs_stored += 1

        if embed and llm is not None:
            chunks = chunk_text(job_document(job), settings.chunk_chars, settings.chunk_overlap)
            vectors = llm.embed(chunks) if chunks else []
            report.chunks_stored += store.replace_chunks(job, chunks, vectors)

    return report
