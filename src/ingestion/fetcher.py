"""Fetch job description text from public job pages, politely.

Rules enforced:
- robots.txt must allow the URL for our user agent (urllib.robotparser)
- linkedin.com is never fetched
- per-domain rate limit (minimum delay between requests to the same host)
- 401/403/429 responses and bot-block pages are skipped, never retried
- successful fetches are cached as JSON in data/descriptions/<job_id>.json
"""

from __future__ import annotations

import json
import time
import urllib.robotparser
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from src.config import get_settings
from src.ingestion.loader import JobRecord, normalize_whitespace

USER_AGENT = "JobMatchAI/0.1 (personal job-matching research bot; contact: local)"
BLOCKED_STATUS = {401, 403, 429}
BOT_BLOCK_MARKERS = (
    "captcha",
    "cf-chl",
    "access denied",
    "are you a robot",
    "unusual traffic",
    "enable javascript and cookies",
)
MIN_DESCRIPTION_CHARS = 200
SKIP_DOMAINS = ("linkedin.com",)


class FetchSummary(BaseModel):
    fetched: list[str] = Field(default_factory=list)
    cached: list[str] = Field(default_factory=list)
    skipped: dict[str, str] = Field(default_factory=dict, description="job_id -> reason")


class DomainRateLimiter:
    """Ensures at least `min_delay` seconds between requests to the same host."""

    def __init__(self, min_delay: float) -> None:
        self.min_delay = min_delay
        self._last: dict[str, float] = defaultdict(float)

    def wait(self, host: str) -> None:
        elapsed = time.monotonic() - self._last[host]
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)
        self._last[host] = time.monotonic()


def _is_skipped_domain(host: str) -> bool:
    return any(host == d or host.endswith("." + d) for d in SKIP_DOMAINS)


def _robots_allows(client: httpx.Client, url: str, cache: dict[str, urllib.robotparser.RobotFileParser]) -> bool:
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    parser = cache.get(origin)
    if parser is None:
        parser = urllib.robotparser.RobotFileParser()
        try:
            resp = client.get(origin + "/robots.txt", timeout=10)
            if resp.status_code >= 400:
                parser.parse([])  # no robots file: allowed by convention
            else:
                parser.parse(resp.text.splitlines())
        except httpx.HTTPError:
            # Unreachable robots.txt: be conservative and do not fetch this host.
            parser.disallow_all = True
        cache[origin] = parser
    return parser.can_fetch(USER_AGENT, url)


def extract_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form"]):
        tag.decompose()
    main = soup.find("main") or soup.find("article") or soup.body or soup
    return normalize_whitespace(main.get_text(" "))


def is_bot_block(html: str, text: str) -> bool:
    if len(text) < MIN_DESCRIPTION_CHARS:
        lowered = html.lower()
        return any(marker in lowered for marker in BOT_BLOCK_MARKERS)
    return False


def cache_path(job_id: str, cache_dir: Path) -> Path:
    safe = "".join(ch for ch in job_id if ch.isalnum() or ch in "-_")
    return cache_dir / f"{safe}.json"


def load_cached_description(job_id: str, cache_dir: Path) -> str | None:
    path = cache_path(job_id, cache_dir)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("text") or None


def fetch_descriptions(
    jobs: list[JobRecord],
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
    min_delay: float | None = None,
) -> FetchSummary:
    settings = get_settings()
    cache_dir = cache_dir or settings.descriptions_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    limiter = DomainRateLimiter(settings.fetch_min_delay_seconds if min_delay is None else min_delay)
    owns_client = client is None
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=settings.fetch_timeout_seconds,
        follow_redirects=True,
    )
    robots_cache: dict[str, urllib.robotparser.RobotFileParser] = {}
    summary = FetchSummary()

    try:
        for job in jobs:
            if cache_path(job.job_id, cache_dir).exists():
                summary.cached.append(job.job_id)
                continue
            if not job.source_url.startswith(("http://", "https://")):
                summary.skipped[job.job_id] = "no public http(s) URL"
                continue
            host = urlsplit(job.source_url).netloc
            if _is_skipped_domain(host):
                summary.skipped[job.job_id] = "linkedin.com is never fetched"
                continue
            if not _robots_allows(client, job.source_url, robots_cache):
                summary.skipped[job.job_id] = "disallowed by robots.txt"
                continue

            limiter.wait(host)
            try:
                resp = client.get(job.source_url)
            except httpx.HTTPError as exc:
                summary.skipped[job.job_id] = f"request error: {type(exc).__name__}"
                continue
            if resp.status_code in BLOCKED_STATUS:
                summary.skipped[job.job_id] = f"HTTP {resp.status_code}"
                continue
            if resp.status_code >= 400:
                summary.skipped[job.job_id] = f"HTTP {resp.status_code}"
                continue

            text = extract_text(resp.text)
            if is_bot_block(resp.text, text):
                summary.skipped[job.job_id] = "bot-block page"
                continue
            if len(text) < MIN_DESCRIPTION_CHARS:
                summary.skipped[job.job_id] = "page too short to be a description"
                continue

            payload = {
                "job_id": job.job_id,
                "source_url": job.source_url,
                "fetched_at": datetime.now(UTC).isoformat(),
                "text": text,
            }
            cache_path(job.job_id, cache_dir).write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            summary.fetched.append(job.job_id)
    finally:
        if owns_client:
            client.close()

    (cache_dir / "fetch_summary.json").write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )
    return summary
