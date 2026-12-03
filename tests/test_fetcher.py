import httpx

from src.ingestion.fetcher import extract_text, fetch_descriptions, is_bot_block
from src.ingestion.loader import JobRecord

LONG_BODY = "<html><body><main>" + ("Build reliable backend services in Python. " * 12) + "</main></body></html>"


def _job(job_id: str, url: str) -> JobRecord:
    return JobRecord(job_id=job_id, company="Acme", title="Engineer", source_url=url)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), headers={"User-Agent": "test"})


def test_fetch_respects_robots_skips_linkedin_and_blocked_status(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            host = request.url.host
            body = "User-agent: *\nDisallow: /private\n" if host == "ok.example.test" else "User-agent: *\nDisallow: /\n"
            return httpx.Response(200, text=body)
        if request.url.path == "/forbidden":
            return httpx.Response(403, text="nope")
        return httpx.Response(200, text=LONG_BODY, headers={"content-type": "text/html"})

    jobs = [
        _job("ok-1", "https://ok.example.test/jobs/1"),
        _job("private-1", "https://ok.example.test/private/9"),
        _job("li-1", "https://www.linkedin.com/jobs/view/1/"),
        _job("forbidden-1", "https://ok.example.test/forbidden"),
        _job("nourl", ""),
        _job("blocked-host", "https://blocked.example.test/x"),
    ]
    summary = fetch_descriptions(jobs, cache_dir=tmp_path, client=_client(handler), min_delay=0)

    assert summary.fetched == ["ok-1"]
    assert summary.skipped["private-1"] == "disallowed by robots.txt"
    assert summary.skipped["li-1"] == "linkedin.com is never fetched"
    assert summary.skipped["forbidden-1"] == "HTTP 403"
    assert summary.skipped["nourl"] == "no public http(s) URL"
    assert summary.skipped["blocked-host"] == "disallowed by robots.txt"
    assert (tmp_path / "ok-1.json").exists()
    assert (tmp_path / "fetch_summary.json").exists()


def test_second_run_uses_cache(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="")
        return httpx.Response(200, text=LONG_BODY)

    job = [_job("c-1", "https://ok.example.test/jobs/c1")]
    fetch_descriptions(job, cache_dir=tmp_path, client=_client(handler), min_delay=0)
    second = fetch_descriptions(job, cache_dir=tmp_path, client=_client(handler), min_delay=0)
    assert second.cached == ["c-1"]


def test_bot_block_page_is_detected():
    html = "<html><body>Please complete the CAPTCHA to continue</body></html>"
    assert is_bot_block(html, extract_text(html))
