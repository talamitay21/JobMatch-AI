"""Parse and normalize the job ledger CSV.

Input columns: Job ID, Company, Title, Location, URL, Date found, Resume file, Status.
"""

from __future__ import annotations

import csv
import hashlib
import re
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field

EXCLUDED_STATUS_PATTERN = re.compile(r"rejected|closed|duplicate", re.IGNORECASE)

# Known location aliases (English and Hebrew) mapped to one canonical city name.
CITY_ALIASES: dict[str, str] = {
    "tel aviv": "Tel Aviv",
    "tel-aviv": "Tel Aviv",
    "tel aviv-yafo": "Tel Aviv",
    "tel aviv yafo": "Tel Aviv",
    "תל אביב": "Tel Aviv",
    "תל אביב-יפו": "Tel Aviv",
    "herzliya": "Herzliya",
    "herzlia": "Herzliya",
    "הרצליה": "Herzliya",
    "ramat gan": "Ramat Gan",
    "רמת גן": "Ramat Gan",
    "petah tikva": "Petah Tikva",
    "petach tikva": "Petah Tikva",
    "פתח תקווה": "Petah Tikva",
    "jerusalem": "Jerusalem",
    "ירושלים": "Jerusalem",
    "haifa": "Haifa",
    "חיפה": "Haifa",
    "beer sheva": "Beer Sheva",
    "beer-sheva": "Beer Sheva",
    "be'er sheva": "Beer Sheva",
    "באר שבע": "Beer Sheva",
    "netanya": "Netanya",
    "נתניה": "Netanya",
    "raanana": "Ra'anana",
    "ra'anana": "Ra'anana",
    "רעננה": "Ra'anana",
    "rishon lezion": "Rishon LeZion",
    "rishon le zion": "Rishon LeZion",
    "ראשון לציון": "Rishon LeZion",
}

DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%Y", "%m/%d/%Y")


class JobRecord(BaseModel):
    job_id: str
    company: str = ""
    title: str = ""
    city: str = ""
    location: str = ""
    source_url: str = ""
    date_found: date | None = None
    resume_file: str = ""
    status: str = ""
    description: str = Field(default="", description="Filled from description cache, if any.")


class LoadReport(BaseModel):
    total_rows: int = 0
    loaded: int = 0
    skipped_status: int = 0
    skipped_empty: int = 0
    skipped_reasons: list[str] = Field(default_factory=list)


def normalize_whitespace(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text.replace("\u200b", "").replace("﻿", "")).strip()


def normalize_city(location: str | None) -> str:
    """Map a free-text location to a canonical city. Unknown locations pass through cleaned."""
    cleaned = normalize_whitespace(location)
    if not cleaned:
        return ""
    # Take the first comma-separated part: "Tel Aviv, Israel" -> "Tel Aviv".
    head = cleaned.split(",")[0].strip()
    key = head.lower()
    return CITY_ALIASES.get(key, CITY_ALIASES.get(head, head))


def normalize_date(value: str | None) -> date | None:
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def normalize_url(value: str | None) -> str:
    cleaned = normalize_whitespace(value)
    if not cleaned:
        return ""
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", cleaned):
        cleaned = "https://" + cleaned
    parts = urlsplit(cleaned)
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, parts.query, ""))


def make_job_id(row: dict[str, str]) -> str:
    """Use the ledger's Job ID when present, otherwise derive a stable id from row content."""
    explicit = normalize_whitespace(row.get("Job ID"))
    if explicit:
        return explicit
    basis = "|".join(
        normalize_whitespace(row.get(k)).lower()
        for k in ("Company", "Title", "Resume file", "Date found")
    )
    return "gen-" + hashlib.sha1(basis.encode("utf-8")).hexdigest()[:12]


def _is_excluded_status(status: str) -> bool:
    return bool(EXCLUDED_STATUS_PATTERN.search(status))


def load_ledger(path: Path) -> tuple[list[JobRecord], LoadReport]:
    """Read the ledger CSV, drop excluded or empty rows and normalize the rest."""
    report = LoadReport()
    records: list[JobRecord] = []
    seen_ids: set[str] = set()

    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            report.total_rows += 1
            status = normalize_whitespace(row.get("Status"))
            company = normalize_whitespace(row.get("Company"))
            title = normalize_whitespace(row.get("Title"))
            job_id = make_job_id(row)

            if _is_excluded_status(status):
                report.skipped_status += 1
                report.skipped_reasons.append(f"{job_id}: status '{status}'")
                continue
            if status.lower() == "n/a":
                # Resume-variant bookkeeping rows (e.g. "Base resume") are not postings.
                report.skipped_empty += 1
                report.skipped_reasons.append(f"{job_id}: not a posting (status n/a)")
                continue
            if not company and not title:
                # e.g. a note row such as the base resume entry: nothing to match against.
                report.skipped_empty += 1
                report.skipped_reasons.append(f"{job_id}: no company or title")
                continue
            if job_id in seen_ids:
                report.skipped_status += 1
                report.skipped_reasons.append(f"{job_id}: duplicate id")
                continue
            seen_ids.add(job_id)

            location = normalize_whitespace(row.get("Location"))
            records.append(
                JobRecord(
                    job_id=job_id,
                    company=company,
                    title=title,
                    city=normalize_city(location),
                    location=location,
                    source_url=normalize_url(row.get("URL")),
                    date_found=normalize_date(row.get("Date found")),
                    resume_file=normalize_whitespace(row.get("Resume file")),
                    status=status,
                )
            )
            report.loaded += 1

    return records, report
