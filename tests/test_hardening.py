"""Phase 7: retries, SSRF guard, rate limit, idempotency, retry endpoint, cost tracking."""

import json
import shutil
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from langchain_core.messages import AIMessage

from app import url_guard
from app.controllers.rate_limit import RateLimiter
from app.nodes import JobTextError, fetch_job_text
from app.retry import is_transient, wait_for, with_retries
from app.usage import CURRENT_NODE, UsageTracker
from app.web_search import MemoryCache, TavilySearch
from tests.conftest import AUTH
from tests.fakes import fake_chat
from tests.graph_fixtures import SAMPLE_JOB, job_analysis, scripted_model
from tests.test_api_runs import SAMPLE, _wait_for

needs_tectonic = pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic missing")
GEMINI_429 = "429 RESOURCE_EXHAUSTED. Quota exceeded. Please retry in 11.8s."


# --- retries ---------------------------------------------------------------------------------


def test_transient_errors_are_told_apart() -> None:
    assert is_transient(RuntimeError(GEMINI_429))
    assert is_transient(RuntimeError("503 UNAVAILABLE"))
    assert is_transient(httpx.ReadTimeout("slow"))
    assert not is_transient(RuntimeError("400 INVALID_ARGUMENT: bad schema"))
    assert not is_transient(ValueError("API key not valid"))


def test_wait_uses_the_servers_hint_else_backoff() -> None:
    assert wait_for(RuntimeError(GEMINI_429), 0) == pytest.approx(12.3)
    assert [wait_for(RuntimeError("503"), n) for n in range(3)] == [1.0, 2.0, 4.0]


async def test_with_retries_recovers_from_transient_errors(no_retry_waits: list[float]) -> None:
    calls = []

    async def flaky() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("503 UNAVAILABLE")
        return "ok"

    assert await with_retries(flaky, "test") == "ok"
    assert len(calls) == 3 and no_retry_waits == [1.0, 2.0]


async def test_with_retries_gives_up_after_three_retries() -> None:
    calls = []

    async def down() -> None:
        calls.append(1)
        raise RuntimeError(GEMINI_429)

    with pytest.raises(RuntimeError):
        await with_retries(down, "test")
    assert len(calls) == 4  # 1 try + 3 retries


async def test_permanent_errors_are_not_retried() -> None:
    calls = []

    async def bad() -> None:
        calls.append(1)
        raise ValueError("400 bad request")

    with pytest.raises(ValueError):
        await with_retries(bad, "test")
    assert len(calls) == 1


async def test_tavily_is_retried_on_a_server_error() -> None:
    replies = iter([httpx.Response(503), httpx.Response(200, json={"results": [{"url": "u"}]})])
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: next(replies)))
    results = await TavilySearch("key", MemoryCache(), http).search("orbequill")
    assert results[0]["url"] == "u"


# --- SSRF guard ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/runs",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/job",
        "http://[::1]/job",
        "http://localhost/job",
        "ftp://example.com/job",
    ],
)
async def test_private_and_non_http_urls_are_blocked(url: str) -> None:
    with pytest.raises(url_guard.UnsafeUrlError):
        await url_guard.check_url(url)


async def test_public_urls_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    async def public(host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(url_guard, "resolve", public)
    await url_guard.check_url("https://jobs.example.com/123")


async def test_a_redirect_to_a_private_address_is_blocked(
    monkeypatch: pytest.MonkeyPatch, make_deps: Any
) -> None:
    async def fake_resolve(host: str) -> list[str]:
        return ["127.0.0.1"] if host == "127.0.0.1" else ["93.184.216.34"]

    monkeypatch.setattr(url_guard, "resolve", fake_resolve)
    redirect = httpx.Response(302, headers={"Location": "http://127.0.0.1/admin"})
    deps = make_deps(scripted_model())
    deps.http = lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda _: redirect))
    with pytest.raises(JobTextError, match="private or local"):
        await fetch_job_text("https://jobs.example.com/1", deps)


async def test_api_rejects_an_unsafe_job_url(live_client: AsyncClient) -> None:
    rid = (await live_client.post("/resumes", json=SAMPLE, headers=AUTH)).json()["id"]
    body = {"resume_id": rid, "job_url": "http://169.254.169.254/latest/meta-data/"}
    resp = await live_client.post("/runs", json=body, headers=AUTH)
    assert resp.status_code == 422 and resp.json()["error"]["code"] == "unsafe_url"


# --- rate limit and idempotency --------------------------------------------------------------


def test_rate_limiter_uses_a_sliding_minute() -> None:
    limiter = RateLimiter(per_minute=2)
    assert limiter.hit("k", now=0) is None
    assert limiter.hit("k", now=10) is None
    assert limiter.hit("k", now=20) == pytest.approx(40)
    assert limiter.hit("other", now=20) is None  # per API key
    assert limiter.hit("k", now=61) is None  # the first hit left the window


async def _resume(client: AsyncClient) -> str:
    return str((await client.post("/resumes", json=SAMPLE, headers=AUTH)).json()["id"])


async def test_api_returns_429_with_retry_after(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    live_app.state.deps.chat = fake_chat(scripted_model())
    rid = await _resume(live_client)  # 1 hit
    live_app.state.rate_limiter = RateLimiter(per_minute=2)
    body = {"resume_id": rid, "job_text": SAMPLE_JOB}
    codes = [(await live_client.post("/runs", json=body, headers=AUTH)) for _ in range(3)]
    assert [r.status_code for r in codes] == [202, 202, 429]
    assert codes[2].json()["error"]["code"] == "rate_limited"
    assert int(codes[2].headers["Retry-After"]) > 0
    await live_app.state.runner.wait_idle()


async def test_idempotency_key_returns_the_same_run(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    live_app.state.deps.chat = fake_chat(scripted_model())
    rid = await _resume(live_client)
    body = {"resume_id": rid, "job_text": SAMPLE_JOB}
    headers = {**AUTH, "Idempotency-Key": "abc-1"}
    first = await live_client.post("/runs", json=body, headers=headers)
    second = await live_client.post("/runs", json=body, headers=headers)
    assert first.json()["run_id"] == second.json()["run_id"]
    other = await live_client.post(
        "/runs", json={**body, "job_text": SAMPLE_JOB + " again"}, headers=headers
    )
    assert other.status_code == 422
    assert other.json()["error"]["code"] == "idempotency_key_reused"
    assert len(live_app.state.runs._runs) == 1
    await live_app.state.runner.wait_idle()


# --- retry endpoint --------------------------------------------------------------------------


@needs_tectonic
async def test_a_failed_run_retries_from_the_failed_node(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    model = scripted_model()
    model.structured["JobAnalysis"] = []  # analyze_job fails
    live_app.state.deps.chat = fake_chat(model)
    rid = await _resume(live_client)
    run_id = (
        await live_client.post(
            "/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH
        )
    ).json()["run_id"]
    failed = await _wait_for(live_client, run_id, {"failed"})
    assert failed["current_node"] == "analyze_job"

    model.structured["JobAnalysis"] = [job_analysis()]  # the "outage" is over
    resp = await live_client.post(f"/runs/{run_id}/retry", headers=AUTH)
    assert resp.status_code == 202
    done = await _wait_for(live_client, run_id, {"completed", "failed"})
    assert done["status"] == "completed", done["error"]
    started = [
        e.data["node"]
        for e in live_app.state.events.history(run_id)
        if e.type == "progress" and e.data["status"] == "started"
    ]
    assert started[0] == "analyze_job"  # load_inputs was not repeated

    again = await live_client.post(f"/runs/{run_id}/retry", headers=AUTH)
    assert again.status_code == 409 and again.json()["error"]["code"] == "not_failed"


# --- cost tracking ---------------------------------------------------------------------------


def test_usage_is_recorded_per_node_with_cost() -> None:
    tracker = UsageTracker()
    msg = AIMessage(
        content="",
        usage_metadata={"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200},
    )
    tracker.record("gemini-2.5-flash", msg)  # no node running: ignored
    token = CURRENT_NODE.set(("r1", "write_resume"))
    tracker.record("gemini-2.5-flash", msg)
    tracker.record("gemini-2.5-flash", msg)
    CURRENT_NODE.reset(token)
    report = tracker.report("r1")
    assert report["by_node"]["write_resume"]["calls"] == 2
    assert report["input_tokens"] == 2000 and report["output_tokens"] == 400
    assert report["total_cost_usd"] == pytest.approx((2000 * 0.30 + 400 * 2.50) / 1e6)


@needs_tectonic
async def test_cost_per_run_appears_in_the_report(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    model = scripted_model()
    usage = {"input_tokens": 5000, "output_tokens": 500, "total_tokens": 5500}
    for turn in model.tool_turns:
        turn.usage_metadata = usage
    live_app.state.deps.chat = fake_chat(model)
    rid = await _resume(live_client)
    run_id = (
        await live_client.post(
            "/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH
        )
    ).json()["run_id"]
    done = await _wait_for(live_client, run_id, {"completed", "failed"})
    cost = done["report"]["usage"]
    assert cost["by_node"]["match_requirements"]["calls"] == 2
    assert cost["total_cost_usd"] == pytest.approx(2 * (5000 * 0.30 + 500 * 2.50) / 1e6)
    assert json.dumps(done["report"])  # still plain JSON
