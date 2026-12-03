from datetime import date

from src.config import ROOT
from src.ingestion.loader import (
    load_ledger,
    normalize_city,
    normalize_date,
    normalize_url,
    normalize_whitespace,
)

FIXTURE = ROOT / "tests" / "fixtures" / "Job_Ledger.sample.csv"


def test_whitespace_and_zero_width_are_normalized():
    assert normalize_whitespace("  Senior\u200b   Engineer \n ") == "Senior Engineer"


def test_city_aliases_map_english_and_hebrew():
    assert normalize_city("Tel Aviv-Yafo") == "Tel Aviv"
    assert normalize_city("תל אביב") == "Tel Aviv"
    assert normalize_city("Herzliya, Israel") == "Herzliya"
    assert normalize_city("Unknown Town") == "Unknown Town"
    assert normalize_city("") == ""


def test_dates_accept_iso_and_day_first_formats():
    assert normalize_date("2026-10-29") == date(2026, 10, 29)
    assert normalize_date("29/10/2026") == date(2026, 10, 29)
    assert normalize_date("not a date") is None
    assert normalize_date("") is None


def test_urls_get_scheme_and_lowercase_host():
    assert normalize_url("Jobs.Example.com/Path?x=1") == "https://jobs.example.com/Path?x=1"
    assert normalize_url("http://Example.COM/a") == "http://example.com/a"


def test_loader_filters_rejected_closed_duplicate_and_bookkeeping_rows():
    records, report = load_ledger(FIXTURE)
    statuses = {r.status for r in records}
    assert not any(s.lower().startswith(("rejected", "closed", "duplicate")) for s in statuses)
    assert report.skipped_status == 5  # 1 Rejected, 2 closed, 2 Duplicate in the fixture
    assert report.skipped_empty == 1  # the "Base resume" n/a bookkeeping row
    assert report.loaded == len(records)
    assert all(r.company or r.title for r in records)


def test_loader_produces_stable_ids_and_normalized_fields():
    records, _ = load_ledger(FIXTURE)
    by_id = {r.job_id: r for r in records}
    assert "1005" in by_id
    job = by_id["1005"]
    assert job.city == "Tel Aviv"
    assert job.date_found == date(2026, 10, 31)
    assert job.source_url.startswith("https://")
