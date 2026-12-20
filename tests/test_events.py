"""Phase 6: progress events (in memory), the SSE endpoint and the demo page."""

import asyncio
import json
import shutil
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.controllers.run_controller import sse_stream
from app.repositories.event_repository import Event, EventRepository
from tests.conftest import AUTH
from tests.fakes import fake_chat
from tests.graph_fixtures import SAMPLE_JOB, scripted_model
from tests.test_api_runs import SAMPLE, _wait_for

needs_tectonic = pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic missing")


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n") if not line.startswith(":"))
        if "event" in lines:
            events.append((lines["event"], json.loads(lines["data"])))
    return events


# --- EventRepository -----------------------------------------------------------------------


async def test_subscriber_gets_history_then_live_events_and_stops_at_completed() -> None:
    repo = EventRepository()
    repo.publish("r1", "progress", node="load_inputs", status="started")
    received: list[str] = []

    async def listen() -> None:
        async for event in repo.subscribe("r1"):
            received.append(event.type)

    task = asyncio.create_task(listen())
    await asyncio.sleep(0)
    repo.publish("r1", "needs_input", questions=[])
    repo.publish("r1", "completed", pdf_url="/runs/r1/pdf")
    repo.publish("r1", "progress", node="late", status="started")  # after the end: not seen
    await asyncio.wait_for(task, 1)
    assert received == ["progress", "needs_input", "completed"]
    assert repo.history("r1")[0].data["ts"]


async def test_a_late_subscriber_replays_a_finished_run() -> None:
    repo = EventRepository()
    repo.publish("r1", "failed", error="boom")
    assert [e.type async for e in repo.subscribe("r1")] == ["failed"]


async def test_sse_stream_sends_heartbeats_while_idle() -> None:
    async def silent() -> AsyncIterator[Event]:
        await asyncio.sleep(10)
        yield Event("never", {})

    stream = sse_stream(silent(), heartbeat=0.01)
    assert await anext(stream) == ": ping\n\n"
    await stream.aclose()


# --- API -------------------------------------------------------------------------------------


async def _start(client: AsyncClient) -> str:
    rid = (await client.post("/resumes", json=SAMPLE, headers=AUTH)).json()["id"]
    resp = await client.post("/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH)
    return str(resp.json()["run_id"])


@needs_tectonic
async def test_events_stream_in_order_for_a_run(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    live_app.state.deps.chat = fake_chat(scripted_model())
    run_id = await _start(live_client)
    await _wait_for(live_client, run_id, {"completed", "failed"})

    resp = await live_client.get(f"/runs/{run_id}/events", headers=AUTH)
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(resp.text)
    assert events[0] == ("progress", {**events[0][1], "node": "load_inputs", "status": "started"})
    started = [d["node"] for t, d in events if t == "progress" and d["status"] == "started"]
    assert started == [
        "load_inputs",
        "analyze_job",
        "match_requirements",
        "clarify_gaps",
        "write_resume",
        "critique",
        "render_pdf",
    ]
    critique = next(d for t, d in events if t == "critique")
    assert (critique["revision"], critique["passed"]) == (1, True)
    assert events[-1] == ("completed", {**events[-1][1], "pdf_url": f"/runs/{run_id}/pdf"})


@needs_tectonic
async def test_events_include_the_interrupt_and_continue_after_answers(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    live_app.state.deps.chat = fake_chat(scripted_model(go="missing"))
    run_id = await _start(live_client)
    await _wait_for(live_client, run_id, {"awaiting_input"})

    history = live_app.state.events.history(run_id)
    assert history[-1].type == "needs_input"
    question = history[-1].data["questions"][0]
    assert question["requirement"] == "Go"

    answers = {"answers": [{"question_id": question["id"], "answer": "no"}]}
    await live_client.post(f"/runs/{run_id}/answers", json=answers, headers=AUTH)
    await _wait_for(live_client, run_id, {"completed", "failed"})

    types = [
        t
        for t, _ in parse_sse((await live_client.get(f"/runs/{run_id}/events", headers=AUTH)).text)
    ]
    assert types.index("needs_input") < types.index("critique") < types.index("completed")
    assert types[-1] == "completed"


async def test_failed_runs_emit_a_failed_event(live_app: FastAPI, live_client: AsyncClient) -> None:
    model = scripted_model()
    model.structured["JobAnalysis"] = []  # analyze_job will raise
    live_app.state.deps.chat = fake_chat(model)
    run_id = await _start(live_client)
    await _wait_for(live_client, run_id, {"failed"})
    events = parse_sse((await live_client.get(f"/runs/{run_id}/events", headers=AUTH)).text)
    assert events[-1][0] == "failed" and "analyze_job" in events[-1][1]["error"]


async def test_events_need_auth_and_a_known_run(live_client: AsyncClient) -> None:
    assert (await live_client.get("/runs/nope/events")).status_code == 401
    assert (await live_client.get("/runs/nope/events", headers=AUTH)).status_code == 404


async def test_demo_page_is_served_without_auth(client: AsyncClient) -> None:
    resp = await client.get("/")
    assert resp.status_code == 200
    assert "Resume Tailor Agent" in resp.text and "/events" in resp.text
