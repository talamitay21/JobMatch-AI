"""PostgreSQL + pgvector storage: structured jobs table, chunk embeddings, filtered search.

Tables
- jobs: one row per job posting (structured SQL analytics).
- job_chunks: chunk text + vector(EMBED_DIM) + denormalized metadata, HNSW cosine index.

Every search result carries mandatory citation fields:
job_id, company, title, source_url, chunk_index.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

import psycopg
from psycopg.rows import dict_row

from src.config import get_settings
from src.ingestion.loader import JobRecord


class ReadOnlyViolation(ValueError):
    """Raised when a SQL statement is not a single read-only SELECT."""


FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|merge|call|do|"
    r"vacuum|attach|set|commit|rollback|execute|reindex|cluster|lock|listen|notify)\b",
    re.IGNORECASE,
)


def validate_select_only(sql: str) -> str:
    """Accept exactly one SELECT (or WITH ... SELECT) statement and nothing else."""
    cleaned = sql.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()
    if ";" in cleaned:
        raise ReadOnlyViolation("multiple statements are not allowed")
    if "--" in cleaned or "/*" in cleaned:
        raise ReadOnlyViolation("SQL comments are not allowed")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise ReadOnlyViolation("only SELECT statements are allowed")
    match = FORBIDDEN_SQL.search(cleaned)
    if match:
        raise ReadOnlyViolation(f"forbidden keyword: {match.group(1).upper()}")
    return cleaned


def run_readonly_query(sql: str, params: dict[str, Any] | None = None, dsn: str | None = None) -> list[dict]:
    """Run a validated SELECT inside a read-only transaction and roll it back."""
    statement = validate_select_only(sql)
    with psycopg.connect(dsn or get_settings().database_url) as conn:
        conn.read_only = True
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(statement, params or {})
            rows = cur.fetchall()
        conn.rollback()
    return rows


def vector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


@dataclass
class ChunkHit:
    job_id: str
    company: str
    title: str
    city: str
    date_found: date | None
    status: str
    source_url: str
    chunk_index: int
    chunk_text: str
    score: float

    def citation(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "company": self.company,
            "title": self.title,
            "source_url": self.source_url,
            "chunk_index": self.chunk_index,
        }


class VectorStore:
    def __init__(self, dsn: str | None = None) -> None:
        self.dsn = dsn or get_settings().database_url
        self.dim = get_settings().embed_dim

    def connect(self) -> psycopg.Connection:
        return psycopg.connect(self.dsn)

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1")
            return True
        except psycopg.Error:
            return False

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id       TEXT PRIMARY KEY,
                    company      TEXT NOT NULL DEFAULT '',
                    title        TEXT NOT NULL DEFAULT '',
                    city         TEXT NOT NULL DEFAULT '',
                    location     TEXT NOT NULL DEFAULT '',
                    source_url   TEXT NOT NULL DEFAULT '',
                    date_found   DATE,
                    resume_file  TEXT NOT NULL DEFAULT '',
                    status       TEXT NOT NULL DEFAULT '',
                    description  TEXT NOT NULL DEFAULT '',
                    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS job_chunks (
                    id           BIGSERIAL PRIMARY KEY,
                    job_id       TEXT NOT NULL REFERENCES jobs(job_id) ON DELETE CASCADE,
                    chunk_index  INT  NOT NULL,
                    chunk_text   TEXT NOT NULL,
                    embedding    vector({self.dim}) NOT NULL,
                    company      TEXT NOT NULL DEFAULT '',
                    title        TEXT NOT NULL DEFAULT '',
                    city         TEXT NOT NULL DEFAULT '',
                    date_found   DATE,
                    status       TEXT NOT NULL DEFAULT '',
                    source_url   TEXT NOT NULL DEFAULT '',
                    UNIQUE (job_id, chunk_index)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS job_chunks_embedding_hnsw "
                "ON job_chunks USING hnsw (embedding vector_cosine_ops)"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS job_chunks_city_idx ON job_chunks (city)")
            conn.execute("CREATE INDEX IF NOT EXISTS jobs_date_idx ON jobs (date_found)")
            conn.commit()

    def upsert_job(self, job: JobRecord, description: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (job_id, company, title, city, location, source_url,
                                  date_found, resume_file, status, description, updated_at)
                VALUES (%(job_id)s, %(company)s, %(title)s, %(city)s, %(location)s, %(source_url)s,
                        %(date_found)s, %(resume_file)s, %(status)s, %(description)s, now())
                ON CONFLICT (job_id) DO UPDATE SET
                    company = EXCLUDED.company, title = EXCLUDED.title, city = EXCLUDED.city,
                    location = EXCLUDED.location, source_url = EXCLUDED.source_url,
                    date_found = EXCLUDED.date_found, resume_file = EXCLUDED.resume_file,
                    status = EXCLUDED.status, description = EXCLUDED.description, updated_at = now()
                """,
                {
                    "job_id": job.job_id,
                    "company": job.company,
                    "title": job.title,
                    "city": job.city,
                    "location": job.location,
                    "source_url": job.source_url,
                    "date_found": job.date_found,
                    "resume_file": job.resume_file,
                    "status": job.status,
                    "description": description,
                },
            )
            conn.commit()

    def replace_chunks(self, job: JobRecord, chunks: list[str], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        with self.connect() as conn:
            conn.execute("DELETE FROM job_chunks WHERE job_id = %s", (job.job_id,))
            for index, (text, vec) in enumerate(zip(chunks, embeddings, strict=True)):
                conn.execute(
                    """
                    INSERT INTO job_chunks (job_id, chunk_index, chunk_text, embedding, company, title,
                                            city, date_found, status, source_url)
                    VALUES (%s, %s, %s, %s::vector, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        job.job_id, index, text, vector_literal(vec), job.company, job.title,
                        job.city, job.date_found, job.status, job.source_url,
                    ),
                )
            conn.commit()
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        k: int = 20,
        city: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        status: str | None = None,
    ) -> list[ChunkHit]:
        clauses: list[str] = []
        qvec = vector_literal(query_vector)
        filter_params: list[Any] = []
        if city:
            clauses.append("city = %s")
            filter_params.append(city)
        if date_from:
            clauses.append("date_found >= %s")
            filter_params.append(date_from)
        if date_to:
            clauses.append("date_found <= %s")
            filter_params.append(date_to)
        if status:
            clauses.append("status ILIKE %s")
            filter_params.append(f"%{status}%")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        # Placeholder order: score vector, filters..., ORDER BY vector, LIMIT.
        params: list[Any] = [qvec, *filter_params, qvec, k]
        sql = f"""
            SELECT job_id, company, title, city, date_found, status, source_url, chunk_index,
                   chunk_text, 1 - (embedding <=> %s::vector) AS score
            FROM job_chunks
            {where}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        with self.connect() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [
            ChunkHit(
                job_id=r["job_id"], company=r["company"], title=r["title"], city=r["city"],
                date_found=r["date_found"], status=r["status"], source_url=r["source_url"],
                chunk_index=r["chunk_index"], chunk_text=r["chunk_text"], score=float(r["score"]),
            )
            for r in rows
        ]

    def count_jobs(self) -> int:
        with self.connect() as conn:
            return conn.execute("SELECT count(*) FROM jobs").fetchone()[0]
