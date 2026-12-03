import random
from datetime import date

import pytest

from src.config import get_settings
from src.ingestion.loader import JobRecord
from src.vector_store import VectorStore
from tests.conftest import requires_db

DIM = get_settings().embed_dim


def _vec(seed: int) -> list[float]:
    rng = random.Random(seed)
    return [rng.uniform(-1, 1) for _ in range(DIM)]


@pytest.fixture
def store():
    s = VectorStore()
    s.init_schema()
    jobs = [
        JobRecord(job_id="test-a", company="Alpha", title="Backend", city="Tel Aviv",
                  source_url="https://a.example.test/1", date_found=date(2026, 10, 1), status="APPLIED"),
        JobRecord(job_id="test-b", company="Beta", title="Frontend", city="Haifa",
                  source_url="https://b.example.test/2", date_found=date(2026, 11, 1), status="handled"),
    ]
    for job in jobs:
        s.upsert_job(job, description="synthetic")
        s.replace_chunks(job, [f"{job.title} chunk"], [_vec(hash(job.job_id) % 1000)])
    yield s
    with s.connect() as conn:
        conn.execute("DELETE FROM jobs WHERE job_id LIKE 'test-%'")
        conn.commit()


@requires_db
def test_search_returns_mandatory_citations(store):
    hits = store.search(_vec(hash("test-a") % 1000), k=5)
    assert hits
    cite = hits[0].citation()
    assert set(cite) == {"job_id", "company", "title", "source_url", "chunk_index"}


@requires_db
def test_metadata_filters_apply(store):
    by_city = store.search(_vec(1), k=10, city="Haifa")
    assert by_city and all(h.city == "Haifa" for h in by_city)
    by_date = store.search(_vec(1), k=10, date_from=date(2026, 10, 15), date_to=date(2026, 12, 1))
    assert by_date and all(h.job_id == "test-b" for h in by_date if h.job_id.startswith("test-"))
    by_status = store.search(_vec(1), k=10, status="applied")
    assert all("APPLIED" in h.status.upper() for h in by_status)


@requires_db
def test_hnsw_index_exists(store):
    with store.connect() as conn:
        row = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE tablename = 'job_chunks' AND indexname = 'job_chunks_embedding_hnsw'"
        ).fetchone()
    assert row and "hnsw" in row[0] and "vector_cosine_ops" in row[0]


@requires_db
def test_readonly_query_runs_and_cannot_write(store):
    from src.vector_store import ReadOnlyViolation, run_readonly_query

    rows = run_readonly_query("SELECT count(*) AS n FROM jobs WHERE job_id LIKE %(p)s", {"p": "test-%"})
    assert rows[0]["n"] >= 2
    with pytest.raises(ReadOnlyViolation):
        run_readonly_query("DELETE FROM jobs")
