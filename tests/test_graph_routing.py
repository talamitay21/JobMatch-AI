import pytest

from src.agents.graph import classify_route


@pytest.mark.parametrize(
    ("question", "route"),
    [
        ("Rank my best matches for this resume", "match"),
        ("Which jobs fit a Python backend profile?", "match"),
        ("How many jobs per status do I have?", "stats"),
        ("Give me a breakdown by city", "stats"),
        ("Export the top matches to CSV", "report"),
        ("Write a markdown report of matches", "report"),
        ("What does the Mobileye posting ask for in experience?", "doc_qa"),
    ],
)
def test_router_classifies_common_queries(question, route):
    assert classify_route(question) == route


def test_report_takes_priority_over_match_keywords():
    # "export" wins over "match" so a report request does not silently run only the ranking.
    assert classify_route("export matches") == "report"
