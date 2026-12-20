"""Runs API end to end: real Postgres + checkpointer, fake LLM, real Tectonic when available."""

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from tests.api.conftest import requires_services
from tests.conftest import AUTH
from tests.fakes import fake_chat
from tests.graph.conftest import SAMPLE_JOB, scripted_model

pytestmark = [pytest.mark.integration, requires_services]

SAMPLE = json.loads(
    (Path(__file__).resolve().parents[2] / "data" / "sample_resume.json").read_text()
)


async def _resume_id(client: AsyncClient) -> str:
    resp = await client.post("/resumes", json=SAMPLE, headers=AUTH)
    return str(resp.json()["id"])


async def _wait_for(client: AsyncClient, run_id: str, statuses: set[str]) -> dict[str, Any]:
    for _ in range(300):
        body: dict[str, Any] = (await client.get(f"/runs/{run_id}", headers=AUTH)).json()
        if body["status"] in statuses:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"run never reached {statuses}: {body}")


@pytest.fixture
def fake_llm(live_app: FastAPI) -> None:
    live_app.state.deps.chat = fake_chat(scripted_model())


@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic missing")
async def test_run_completes_and_serves_pdf_and_tex(
    live_client: AsyncClient, fake_llm: None
) -> None:
    rid = await _resume_id(live_client)
    resp = await live_client.post(
        "/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH
    )
    assert resp.status_code == 202
    run_id = resp.json()["run_id"]
    assert resp.json()["status"] == "queued"

    body = await _wait_for(live_client, run_id, {"completed", "failed"})
    assert body["status"] == "completed", body["error"]
    assert body["current_node"] == "render_pdf"
    assert body["job_title"] == "Backend Engineer, GenAI Platform"
    assert body["report"]["revisions"] == 1

    pdf = await live_client.get(f"/runs/{run_id}/pdf", headers=AUTH)
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")
    tex = await live_client.get(f"/runs/{run_id}/tex", headers=AUTH)
    assert tex.status_code == 200
    assert tex.headers["content-type"].startswith("text/plain")
    assert r"\begin{document}" in tex.text


async def test_pdf_is_404_until_complete(live_app: FastAPI, live_client: AsyncClient) -> None:
    model = scripted_model()
    model.gate = asyncio.Event()  # the run blocks in analyze_job until we open the gate
    live_app.state.deps.chat = fake_chat(model)
    rid = await _resume_id(live_client)
    run_id = (
        await live_client.post(
            "/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH
        )
    ).json()["run_id"]
    await _wait_for(live_client, run_id, {"running"})

    resp = await live_client.get(f"/runs/{run_id}/pdf", headers=AUTH)
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_ready"

    model.gate.set()
    await live_app.state.runner.wait_idle()


async def test_failed_node_is_recorded(live_app: FastAPI, live_client: AsyncClient) -> None:
    def broken(role: str):  # type: ignore[no-untyped-def]
        raise RuntimeError("LLM exploded")

    live_app.state.deps.chat = broken
    rid = await _resume_id(live_client)
    run_id = (
        await live_client.post(
            "/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH
        )
    ).json()["run_id"]
    body = await _wait_for(live_client, run_id, {"failed", "completed"})
    assert body["status"] == "failed"
    assert body["current_node"] == "analyze_job"
    assert "LLM exploded" in body["error"]


@pytest.mark.parametrize(
    ("payload", "code"),
    [
        ({"job_text": "x" * 300, "job_url": "https://example.com/job"}, "validation_error"),
        ({}, "validation_error"),
        ({"job_text": "too short"}, "invalid_job_text"),
        ({"job_text": "x" * 20_001}, "invalid_job_text"),
    ],
)
async def test_bad_run_requests_are_422(
    live_client: AsyncClient, payload: dict[str, Any], code: str
) -> None:
    rid = await _resume_id(live_client)
    resp = await live_client.post("/runs", json={"resume_id": rid, **payload}, headers=AUTH)
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == code


async def test_unknown_resume_is_404(live_client: AsyncClient) -> None:
    resp = await live_client.post(
        "/runs",
        json={"resume_id": "00000000-0000-0000-0000-000000000000", "job_text": SAMPLE_JOB},
        headers=AUTH,
    )
    assert resp.status_code == 404


async def test_unknown_run_is_404(live_client: AsyncClient) -> None:
    for rid in ("00000000-0000-0000-0000-000000000000", "nope"):
        assert (await live_client.get(f"/runs/{rid}", headers=AUTH)).status_code == 404
        assert (await live_client.get(f"/runs/{rid}/pdf", headers=AUTH)).status_code == 404


async def test_runs_need_api_key(live_client: AsyncClient) -> None:
    assert (await live_client.post("/runs", json={})).status_code == 401
    assert (await live_client.get("/runs/x")).status_code == 401
