"""Read-only stats tool: fixed, parameterized SELECT templates over the jobs table.

The LLM never writes SQL. The router chooses a template by keyword, and every template runs
through run_readonly_query (SELECT-only validation + read-only transaction).
"""

from __future__ import annotations

from src.vector_store import run_readonly_query

STATS_TEMPLATES: dict[str, str] = {
    "total": "SELECT count(*) AS jobs FROM jobs",
    "by_status": "SELECT status, count(*) AS jobs FROM jobs GROUP BY status ORDER BY jobs DESC",
    "by_city": (
        "SELECT city, count(*) AS jobs FROM jobs WHERE city <> '' "
        "GROUP BY city ORDER BY jobs DESC"
    ),
    "by_company": (
        "SELECT company, count(*) AS jobs FROM jobs WHERE company <> '' "
        "GROUP BY company ORDER BY jobs DESC LIMIT 20"
    ),
    "by_date": (
        "SELECT date_found, count(*) AS jobs FROM jobs "
        "WHERE date_found BETWEEN %(date_from)s AND %(date_to)s "
        "GROUP BY date_found ORDER BY date_found"
    ),
}


def pick_template(question: str) -> str:
    q = question.lower()
    if "status" in q:
        return "by_status"
    if any(w in q for w in ("city", "cities", "location", "where")):
        return "by_city"
    if any(w in q for w in ("company", "companies", "employer")):
        return "by_company"
    if any(w in q for w in ("date", "day", "week", "when", "per day")):
        return "by_date"
    return "total"


def run_stats(question: str, filters: dict | None = None, dsn: str | None = None) -> tuple[str, list[dict]]:
    name = pick_template(question)
    params = {"date_from": "1900-01-01", "date_to": "9999-12-31"}
    if filters:
        params["date_from"] = str(filters.get("date_from") or params["date_from"])
        params["date_to"] = str(filters.get("date_to") or params["date_to"])
    rows = run_readonly_query(STATS_TEMPLATES[name], params, dsn=dsn)
    return name, [{k: (str(v) if v is not None else None) for k, v in row.items()} for row in rows]
