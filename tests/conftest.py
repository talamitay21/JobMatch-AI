"""Shared test setup: offline by default; DB-backed tests are skipped when PostgreSQL is unreachable."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("DATABASE_URL", "postgresql://jobmatch:jobmatch_local_dev@localhost:5432/jobmatch")


def _db_available() -> bool:
    import psycopg

    try:
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001 - any connection failure means "skip DB tests"
        return False


requires_db = pytest.mark.skipif(not _db_available(), reason="PostgreSQL not reachable")
