"""Streamlit UI checks with AppTest (no browser). The LLM-backed dashboard run is opt-in."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import requires_db

# AppTest resolves relative paths against this test file, so use an absolute path.
APP = str(Path(__file__).resolve().parent.parent / "src" / "chat_ui.py")


def test_app_loads_with_tabs_and_filters():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Chat", "Match dashboard"]
    assert [t.label for t in at.sidebar.text_input] == ["City", "Status contains"]
    assert len(at.chat_input) == 1


@requires_db
def test_chat_stats_question_returns_stats_route():
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.chat_input[0].set_value("How many jobs per status do I have?").run()
    assert not at.exception
    assistant = " ".join(x.value for m in at.chat_message if m.name == "assistant" for x in m.markdown)
    assert "Stats (by_status)" in assistant


@pytest.mark.skipif(os.environ.get("JOBMATCH_UI_LLM") != "1", reason="set JOBMATCH_UI_LLM=1 to run the LLM-backed dashboard")
def test_dashboard_matching_renders_cards():
    at = AppTest.from_file(APP, default_timeout=900).run()
    at.button[0].click().run()
    assert not at.exception
    assert len(at.metric) > 0
