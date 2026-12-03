"""FastAPI endpoints with the model, database and ingestion stubbed: success and error paths."""

import pytest
from fastapi.testclient import TestClient

from src.agents.matcher import MatchEvaluation
from src.api import main as api
from src.ingestion.loader import LoadReport
from src.ingestion.pipeline import IngestReport

client = TestClient(api.app)


def _evaluation(job_id="j1", score=7):
    return MatchEvaluation(job_id=job_id, company="Acme", title="Backend", score=score,
                           matched_skills=["Python"], missing_skills=["Go"], summary="ok")


def test_match_success_returns_validated_matches(monkeypatch):
    captured = {}

    def fake_run_match(store, llm, resume, k, filters):
        captured.update(resume=resume, k=k, filters=filters)
        return [_evaluation()], ["note"]

    monkeypatch.setattr(api, "run_match", fake_run_match)
    resp = client.post("/match", json={"resume_text": "Skills: Python", "k": 3,
                                        "filters": {"city": "Tel Aviv", "date_from": "2026-10-01"}})
    assert resp.status_code == 200
    body = resp.json()
    assert body["matches"][0]["job_id"] == "j1" and body["matches"][0]["score"] == 7
    assert body["warnings"] == ["note"]
    assert captured["k"] == 3 and captured["resume"] == "Skills: Python"
    assert captured["filters"]["city"] == "Tel Aviv"


def test_match_rejects_score_out_of_range_in_response_model():
    with pytest.raises(ValueError):
        MatchEvaluation(job_id="x", company="", title="", score=11)


def test_match_reads_pdf_path(monkeypatch, tmp_path):
    from src.config import get_settings

    pdf = get_settings().fixture_resume_path
    monkeypatch.setattr(api, "run_match", lambda *a, **k: ([], []))
    resp = client.post("/match", json={"resume_path": str(pdf)})
    assert resp.status_code == 200 and resp.json()["matches"] == []


def test_ask_routes_through_graph_and_returns_fields(monkeypatch):
    def fake_run_query(question, filters, k):
        return {"route": "stats", "answer": "Stats (total): 1 row(s).", "citations": [],
                "matches": [], "stats_rows": [{"jobs": "60"}], "export_paths": {}}

    monkeypatch.setattr(api, "run_query", fake_run_query)
    resp = client.post("/ask", json={"question": "How many jobs in total?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["route"] == "stats" and body["stats"] == [{"jobs": "60"}]


def test_ingest_reports_counts(monkeypatch):
    from src.ingestion.fetcher import FetchSummary

    report = IngestReport(ledger_source="fixture:x.csv",
                          load=LoadReport(total_rows=5, loaded=3, skipped_status=1, skipped_empty=1),
                          fetch=FetchSummary(), jobs_stored=3, chunks_stored=4,
                          guard_flagged_jobs=1, guard_stripped_sentences=2)
    monkeypatch.setattr(api, "run_ingest", lambda fetch, embed: report)
    resp = client.post("/ingest", json={"fetch": False, "embed": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["loaded"] == 3 and body["skipped"] == 2 and body["guard_stripped_sentences"] == 2


def test_match_without_resume_is_400():
    assert client.post("/match", json={"k": 2}).status_code == 400


def test_ask_rejects_oversized_question():
    assert client.post("/ask", json={"question": "x" * 2001}).status_code == 422
