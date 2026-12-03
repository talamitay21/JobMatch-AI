"""Phase 1 baseline: rank jobs by cosine similarity between resume and job embeddings.

No database is used here. Resume: data/resume.pdf, or tests/fixtures/sample_resume.pdf if missing.
Jobs: the ledger (data/Job_Ledger.csv, or the fixture ledger) plus cached descriptions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.guardrail import sanitize_untrusted
from src.config import get_settings
from src.ingestion.fetcher import load_cached_description
from src.ingestion.loader import load_ledger
from src.ingestion.pipeline import job_document, resolve_ledger
from src.ingestion.resume import load_resume_text, resolve_resume_path
from src.llm.client import LLMClient


def cosine_rank(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q = query / (np.linalg.norm(query) or 1.0)
    m = matrix / np.clip(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12, None)
    return m @ q


def main(top: int = 20) -> int:
    settings = get_settings()
    resume_path = resolve_resume_path()
    ledger_path, source = resolve_ledger()
    records, report = load_ledger(ledger_path)
    cache_dir = settings.descriptions_dir if source == "data" else settings.fixture_ledger_path.parent / "descriptions"
    for job in records:
        job.description = sanitize_untrusted(load_cached_description(job.job_id, cache_dir) or "").text

    llm = LLMClient()
    resume_text = load_resume_text(resume_path)
    job_texts = [job_document(j) for j in records]
    vectors = np.array(llm.embed([resume_text, *job_texts]), dtype=np.float64)
    scores = cosine_rank(vectors[0], vectors[1:])
    order = np.argsort(-scores)

    print(f"resume: {resume_path.name} ({'real' if resume_path == settings.resume_path else 'fixture'})")
    print(f"ledger: {ledger_path.name} ({source}), loaded {report.loaded} of {report.total_rows} rows")
    print(f"embedding model: {settings.embed_model}, tokens used: {llm.usage.total_tokens}")
    print(f"{'rank':>4}  {'score':>6}  {'company':<26} title")
    for rank, idx in enumerate(order[:top], start=1):
        job = records[idx]
        print(f"{rank:>4}  {scores[idx]:>6.4f}  {job.company[:26]:<26} {job.title}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
