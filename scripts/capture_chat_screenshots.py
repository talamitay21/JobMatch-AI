"""Capture README screenshots of real chat answers from the running Streamlit app.

Dev-only: needs requirements-dev.txt (Playwright). Uses the Microsoft Edge install on this machine
(channel="msedge"), so no browser binaries are downloaded or committed. Ollama and PostgreSQL must
be running. Output: docs/screenshots/*.png.

    python scripts/capture_chat_screenshots.py
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
PORT = 8501
URL = f"http://localhost:{PORT}"

# (output file, question). The match question is routed to the matcher; the stats question to SQL stats.
SHOTS = [
    ("chat-match.png", "Which jobs match my resume best? Give citations."),
    ("chat-stats.png", "How many jobs are in the ledger by status?"),
]


def wait_for_app(timeout: float = 90.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(URL, timeout=3) as resp:
                if resp.status == 200:
                    return
        except OSError:
            time.sleep(1)
    raise RuntimeError(f"Streamlit did not start at {URL}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "src/chat_ui.py",
         "--server.headless", "true", "--server.port", str(PORT)],
        cwd=ROOT,
    )
    try:
        wait_for_app()
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1280, "height": 1000})
            page.goto(URL)
            page.wait_for_selector('textarea[data-testid="stChatInputTextArea"]', timeout=60000)
            for index, (name, question) in enumerate(SHOTS, start=1):
                box = page.locator('textarea[data-testid="stChatInputTextArea"]')
                box.fill(question)
                box.press("Enter")
                # The answer is complete when the workflow spinner is gone and the route line
                # ("route: ...") has been rendered for this exchange.
                spinner = page.get_by_text("Running LangGraph workflow")
                try:
                    spinner.first.wait_for(state="visible", timeout=10000)  # fast answers may skip the spinner
                    spinner.wait_for(state="detached", timeout=900000)
                except PlaywrightTimeoutError:
                    pass
                page.wait_for_function(
                    "n => (document.body.innerText.split('route:').length - 1) >= n",
                    arg=index,
                    timeout=60000,
                )
                page.wait_for_timeout(1500)
                # Streamlit scrolls inside its own container, so capture the answer element itself.
                page.locator('[data-testid="stChatMessage"]').last.screenshot(path=str(OUT / name))
                print(f"saved {OUT / name}")
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
