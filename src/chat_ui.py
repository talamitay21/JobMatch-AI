"""Streamlit UI: chat with the LangGraph workflow plus a job-matching dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.agents.graph import run_query
from src.agents.matcher import parse_filter_dates
from src.agents.report import export_matches
from src.config import get_settings
from src.ingestion.resume import load_resume_text

st.set_page_config(page_title="JobMatch AI", layout="wide")
st.title("JobMatch AI")

with st.sidebar:
    st.header("Filters")
    city = st.text_input("City", placeholder="e.g. Tel Aviv")
    date_range = st.date_input("Date found (from / to)", value=())
    status = st.text_input("Status contains", placeholder="e.g. APPLIED")
    top_k = st.slider("Top-k", min_value=1, max_value=30, value=10)
    st.caption(f"Model: {get_settings().chat_model} · Embeddings: {get_settings().embed_model}")

date_from = date_range[0] if isinstance(date_range, tuple) and len(date_range) >= 1 else None
date_to = date_range[1] if isinstance(date_range, tuple) and len(date_range) == 2 else None
filters = parse_filter_dates({
    "city": city or None,
    "status": status or None,
    "date_from": date_from.isoformat() if date_from else None,
    "date_to": date_to.isoformat() if date_to else None,
})

chat_tab, dashboard_tab = st.tabs(["Chat", "Match dashboard"])

with chat_tab:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            for cite in msg.get("citations", []):
                st.caption(f"[{cite['job_id']}] {cite['title']} - {cite['company']} · chunk {cite['chunk_index']} · {cite.get('source_url') or 'no URL'}")

    prompt = st.chat_input("Ask about matches, stats, or job descriptions")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"), st.spinner("Running LangGraph workflow..."):
                try:
                    state = run_query(prompt, filters=filters, k=top_k)
                    answer = state.get("answer", "")
                    citations = state.get("citations", [])
                    st.markdown(f"_route: {state.get('route')}_\n\n{answer}")
                    for cite in citations:
                        st.caption(f"[{cite['job_id']}] {cite['title']} - {cite['company']} · chunk {cite['chunk_index']}")
                    st.session_state.messages.append({"role": "assistant", "content": f"_route: {state.get('route')}_\n\n{answer}", "citations": citations})
                except Exception as exc:  # noqa: BLE001 - show the failure in the UI instead of crashing
                    st.error(f"Request failed: {type(exc).__name__}: {exc}")

with dashboard_tab:
    st.subheader("Ranked matches for the resume")
    resume_file = get_settings().resume_path
    st.caption(f"Resume: {resume_file if resume_file.exists() else 'fixture (data/resume.pdf not found)'}")
    if st.button("Run matching", type="primary"):
        with st.spinner("Scoring matches..."):
            try:
                state = run_query("rank my best matches", filters=filters, k=top_k, resume_text=load_resume_text())
                st.session_state.matches = state.get("matches", [])
                st.session_state.match_warnings = state.get("warnings", [])
            except Exception as exc:  # noqa: BLE001
                st.error(f"Matching failed: {type(exc).__name__}: {exc}")

    matches = st.session_state.get("matches", [])
    for warning in st.session_state.get("match_warnings", []):
        st.warning(warning)
    if matches:
        for idx, m in enumerate(matches, start=1):
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{idx}. {m['title']}** - {m['company']}")
                right.metric("Score", f"{m['score']}/10")
                st.write(m.get("summary", ""))
                st.write("Matched: " + (", ".join(m.get("matched_skills") or []) or "n/a"))
                st.write("Missing: " + (", ".join(m.get("missing_skills") or []) or "n/a"))
                for cite in m.get("citations", []):
                    link = cite.get("source_url") or "no public URL"
                    st.caption(f"Citation: job {cite['job_id']} · chunk {cite['chunk_index']} · {link}")
        if st.button("Export CSV + Markdown"):
            from src.agents.matcher import MatchEvaluation

            paths = export_matches([MatchEvaluation(**m) for m in matches])
            st.success(f"Exported to {paths['csv']} and {paths['markdown']}")
    else:
        st.info("Press 'Run matching' to rank jobs against the resume.")
