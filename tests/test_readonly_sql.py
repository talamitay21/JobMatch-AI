import pytest

from src.agents.sql_tool import pick_template
from src.vector_store import ReadOnlyViolation, validate_select_only


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT count(*) FROM jobs",
        "select status, count(*) from jobs group by status;",
        "WITH x AS (SELECT 1) SELECT * FROM x",
    ],
)
def test_select_statements_are_accepted(sql):
    assert validate_select_only(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM jobs",
        "SELECT 1; DROP TABLE jobs",
        "UPDATE jobs SET status = 'x'",
        "SELECT * FROM jobs; INSERT INTO jobs VALUES ('a')",
        "SELECT * FROM jobs -- comment",
        "SELECT * FROM jobs /* hidden */",
        "WITH d AS (DELETE FROM jobs RETURNING *) SELECT * FROM d",
        "COPY jobs TO '/tmp/x'",
        "VACUUM jobs",
        "  ",
    ],
)
def test_non_select_statements_are_rejected(sql):
    with pytest.raises(ReadOnlyViolation):
        validate_select_only(sql)


def test_stats_template_routing():
    assert pick_template("How many jobs per status?") == "by_status"
    assert pick_template("jobs by city") == "by_city"
    assert pick_template("which company posts most") == "by_company"
    assert pick_template("jobs found per day") == "by_date"
    assert pick_template("how many jobs in total") == "total"
