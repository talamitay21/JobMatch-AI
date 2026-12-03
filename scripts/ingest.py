"""Entry point for `make ingest`: ledger -> descriptions -> guardrail -> pgvector."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingestion.pipeline import run_ingest


def main() -> int:
    no_fetch = "--no-fetch" in sys.argv
    no_embed = "--no-embed" in sys.argv
    report = run_ingest(fetch=not no_fetch, embed=not no_embed)
    summary = {
        "ledger_source": report.ledger_source,
        "rows_total": report.load.total_rows,
        "loaded": report.load.loaded,
        "skipped_status": report.load.skipped_status,
        "skipped_empty": report.load.skipped_empty,
        "fetch": report.fetch.model_dump() if report.fetch else None,
        "jobs_stored": report.jobs_stored,
        "chunks_stored": report.chunks_stored,
        "guard_flagged_jobs": report.guard_flagged_jobs,
        "guard_stripped_sentences": report.guard_stripped_sentences,
        "notes": report.notes,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
