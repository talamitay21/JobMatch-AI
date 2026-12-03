"""Resume loading: PDF text extraction with a fixture fallback."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader

from src.config import get_settings
from src.ingestion.loader import normalize_whitespace


def extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return normalize_whitespace("\n".join(pages))


def resolve_resume_path(preferred: Path | None = None) -> Path:
    """Return data/resume.pdf when present, otherwise the committed fixture resume."""
    settings = get_settings()
    candidate = preferred or settings.resume_path
    if candidate.exists():
        return candidate
    return settings.fixture_resume_path


def load_resume_text(path: Path | None = None) -> str:
    return extract_pdf_text(resolve_resume_path(path))
