"""Build data/labeled_jobs.csv (private, git-ignored) from the REAL ledger for human fit labelling.

Takes the first 30 loaded postings that have a company and title, in ledger order. Fill fit_label
with good / medium / bad. Descriptions are shown for context when a cached one exists.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings
from src.ingestion.fetcher import load_cached_description
from src.ingestion.loader import load_ledger
from src.ingestion.pipeline import resolve_ledger

OUT = ROOT / "data" / "labeled_jobs.csv"  # private: never write real ledger rows into tracked folders
N = 30


def main() -> int:
    path, source = resolve_ledger()
    if source != "data":
        print("data/Job_Ledger.csv not found; refusing to label fixture jobs")
        return 1
    records, _ = load_ledger(path)
    picked = [r for r in records if r.company and r.title][:N]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["job_id", "company", "title", "city", "source_url", "description_excerpt", "fit_label"])
        for r in picked:
            desc = load_cached_description(r.job_id, get_settings().descriptions_dir) or ""
            w.writerow([r.job_id, r.company, r.title, r.city, r.source_url, desc[:300], ""])
    print(f"wrote {len(picked)} real postings to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
