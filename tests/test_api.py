from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_match_requires_resume_input():
    resp = client.post("/match", json={"k": 3})
    assert resp.status_code == 400


def test_match_rejects_non_pdf_path(tmp_path):
    bogus = tmp_path / "resume.txt"
    bogus.write_text("x", encoding="utf-8")
    resp = client.post("/match", json={"resume_path": str(bogus)})
    assert resp.status_code == 400


def test_ask_validates_question_length():
    resp = client.post("/ask", json={"question": ""})
    assert resp.status_code == 422


def test_health_reports_component_status_shape():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) >= {"status", "database", "model_endpoint", "model_detail"}
    assert body["status"] in {"ok", "degraded"}
