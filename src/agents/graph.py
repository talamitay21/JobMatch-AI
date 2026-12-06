"""LangGraph workflow: router -> matcher | doc_qa | sql stats | report.

Routes
- match:  rank jobs against the resume (LLM evaluation with validated output)
- doc_qa: answer a question grounded in retrieved job chunks, with citations
- stats:  read-only SQL template over the jobs table
- report: run match, then export CSV + Markdown to exports/
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.guardrail import (
    BOUNDARY_NOTICE,
    persist_events,
    sanitize_untrusted,
    wrap_untrusted,
)
from src.agents.matcher import (
    MatchEvaluation,
    parse_filter_dates,
    retrieve_per_job,
    run_match,
)
from src.agents.report import export_matches
from src.agents.sql_tool import run_stats
from src.config import get_settings
from src.ingestion.resume import load_resume_text
from src.llm.client import LLMClient
from src.vector_store import VectorStore

Route = Literal["match", "doc_qa", "stats", "report"]


class GraphState(TypedDict, total=False):
    question: str
    filters: dict[str, Any]
    k: int
    resume_text: str
    route: Route
    matches: list[dict[str, Any]]
    warnings: list[str]
    answer: str
    citations: list[dict[str, Any]]
    stats_template: str
    stats_rows: list[dict[str, Any]]
    export_paths: dict[str, str]


ROUTE_RULES: list[tuple[Route, re.Pattern[str]]] = [
    ("report", re.compile(r"\b(export|report|download|csv|markdown|spreadsheet)\b", re.IGNORECASE)),
    ("stats", re.compile(r"\b(how many|count|number of|total|average|breakdown|statistics|stats|per (city|status|company|day)|by (status|city|company))\b", re.IGNORECASE)),
    ("match", re.compile(r"\b(match|matches|fit|suitable|best jobs?|rank|recommend|which jobs?|top jobs?)\b", re.IGNORECASE)),
]


def classify_route(question: str) -> Route:
    """Deterministic routing by keyword; anything unmatched is a document question."""
    for route, pattern in ROUTE_RULES:
        if pattern.search(question):
            return route
    return "doc_qa"


def _store() -> VectorStore:
    return VectorStore()


def _llm() -> LLMClient:
    return LLMClient()


def router_node(state: GraphState) -> GraphState:
    return {"route": classify_route(state.get("question", ""))}


def _resume(state: GraphState) -> str:
    return state.get("resume_text") or load_resume_text()


def _match_answer(matches, warnings: list[str]) -> str:
    """Plain-text answer for the chat: the ranked matches, with any warnings."""
    if not matches:
        text = "No jobs matched the current filters."
    else:
        lines = [f"{i}. {m.title} at {m.company}: {m.score}/10. {m.summary}" for i, m in enumerate(matches[:10], 1)]
        text = "Top matches:\n" + "\n".join(lines)
    if warnings:
        text += "\n\nNotes: " + "; ".join(warnings)
    return text


def matcher_node(state: GraphState) -> GraphState:
    filters = parse_filter_dates(state.get("filters", {}))
    matches, warnings = run_match(_store(), _llm(), _resume(state), k=state.get("k", 10), filters=filters)
    citations = [c.model_dump() for m in matches for c in m.citations]
    return {
        "matches": [m.model_dump() for m in matches],
        "warnings": warnings,
        "answer": _match_answer(matches, warnings),
        "citations": citations,
    }


def doc_qa_node(state: GraphState) -> GraphState:
    question = state.get("question", "")
    llm = _llm()
    filters = parse_filter_dates(state.get("filters", {}))
    hits = retrieve_per_job(_store(), llm, question, state.get("k", 5), filters)
    blocks, citations = [], []
    for hit in hits:
        guard = sanitize_untrusted(hit.chunk_text)
        if guard.flagged:
            persist_events(guard.events, source=f"doc_qa:{hit.job_id}", path=get_settings().data_dir / "guardrail_events.jsonl")
        blocks.append(f"{hit.title} at {hit.company}\n{wrap_untrusted(guard.text)}")
        citations.append(hit.citation())
    system = (
        "Answer the question using only the job excerpts provided. Cite job ids inline. "
        f"{BOUNDARY_NOTICE}"
    )
    answer = llm.chat(system, f"QUESTION: {question}\n\n" + "\n\n".join(blocks)) if blocks else (
        "No indexed job matches the current filters."
    )
    return {"answer": answer, "citations": citations}


def stats_node(state: GraphState) -> GraphState:
    question = state.get("question", "")
    filters = parse_filter_dates(state.get("filters", {}))
    name, rows = run_stats(question, filters)
    return {"stats_template": name, "stats_rows": rows, "answer": f"Stats ({name}): {len(rows)} row(s)."}


def report_node(state: GraphState) -> GraphState:
    matches = [MatchEvaluation(**m) for m in state.get("matches", [])]
    paths = export_matches(matches)
    return {"export_paths": paths, "answer": f"Exported {len(matches)} matches to {paths['csv']} and {paths['markdown']}."}


ROUTE_TO_NODE = {"match": "matcher", "report": "matcher", "doc_qa": "doc_qa", "stats": "stats"}


def _after_router(state: GraphState) -> str:
    return ROUTE_TO_NODE.get(state.get("route", "doc_qa"), "doc_qa")


def _after_matcher(state: GraphState) -> str:
    return "report" if state.get("route") == "report" else END


@lru_cache
def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("router", router_node)
    graph.add_node("matcher", matcher_node)
    graph.add_node("doc_qa", doc_qa_node)
    graph.add_node("stats", stats_node)
    graph.add_node("report", report_node)
    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        _after_router,
        {"matcher": "matcher", "doc_qa": "doc_qa", "stats": "stats"},
    )
    graph.add_conditional_edges("matcher", _after_matcher, {"report": "report", END: END})
    graph.add_edge("doc_qa", END)
    graph.add_edge("stats", END)
    graph.add_edge("report", END)
    return graph.compile()


def run_query(question: str, filters: dict | None = None, k: int = 10, resume_text: str | None = None) -> GraphState:
    state: GraphState = {"question": question, "filters": filters or {}, "k": k}
    if resume_text:
        state["resume_text"] = resume_text
    return build_graph().invoke(state)
