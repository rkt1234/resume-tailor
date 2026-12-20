"""Phase 4 API: pause -> questions -> answers (409 on a double answer)."""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from tests.conftest import AUTH
from tests.fakes import fake_chat
from tests.graph_fixtures import SAMPLE_JOB, scripted_model

SAMPLE = json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "sample_resume.json").read_text()
)
YES = [{"question_id": "q1", "answer": "yes", "evidence": "Built services in Go"}]


@pytest.fixture(autouse=True)
def no_latex(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.latex import RenderResult, render_tex

    monkeypatch.setattr(
        "app.nodes.render_to_fit",
        lambda doc, kws: RenderResult(tex=render_tex(doc), pdf=b"%PDF-x", pages=1),
    )


async def _wait_for(client: AsyncClient, run_id: str, statuses: set[str]) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for _ in range(300):
        body = (await client.get(f"/runs/{run_id}", headers=AUTH)).json()
        if body["status"] in statuses:
            return body
        await asyncio.sleep(0.05)
    raise AssertionError(f"run never reached {statuses}: {body}")


async def _paused_run(app: FastAPI, client: AsyncClient) -> str:
    app.state.deps.chat = fake_chat(scripted_model(go="missing"))
    rid = (await client.post("/resumes", json=SAMPLE, headers=AUTH)).json()["id"]
    resp = await client.post("/runs", json={"resume_id": rid, "job_text": SAMPLE_JOB}, headers=AUTH)
    run_id: str = resp.json()["run_id"]
    body = await _wait_for(client, run_id, {"awaiting_input", "failed", "completed"})
    assert body["status"] == "awaiting_input", body
    return run_id


async def test_paused_run_shows_questions_then_completes(
    live_app: FastAPI, live_client: AsyncClient
) -> None:
    run_id = await _paused_run(live_app, live_client)
    body = (await live_client.get(f"/runs/{run_id}", headers=AUTH)).json()
    assert body["current_node"] == "clarify_gaps"
    assert [q["requirement"] for q in body["questions"]] == ["Go"]

    resp = await live_client.post(f"/runs/{run_id}/answers", json={"answers": YES}, headers=AUTH)
    assert resp.status_code == 202
    done = await _wait_for(live_client, run_id, {"completed", "failed"})
    assert done["status"] == "completed", done["error"]
    assert done["questions"] is None


async def test_double_answer_is_409(live_app: FastAPI, live_client: AsyncClient) -> None:
    run_id = await _paused_run(live_app, live_client)
    first, second = await asyncio.gather(
        live_client.post(f"/runs/{run_id}/answers", json={"answers": YES}, headers=AUTH),
        live_client.post(f"/runs/{run_id}/answers", json={"answers": YES}, headers=AUTH),
    )
    assert sorted([first.status_code, second.status_code]) == [202, 409]
    await live_app.state.runner.wait_idle()
    again = await live_client.post(f"/runs/{run_id}/answers", json={"answers": YES}, headers=AUTH)
    assert again.status_code == 409
    assert again.json()["error"]["code"] == "not_awaiting_input"


@pytest.mark.parametrize(
    ("answers", "message"),
    [
        ([], "missing answers for q1"),
        ([{"question_id": "q1", "answer": "yes"}], "needs evidence"),
        ([*YES, {"question_id": "q9", "answer": "no"}], "unknown question ids q9"),
        ([*YES, *YES], "only once"),
    ],
)
async def test_invalid_answers_are_422_and_keep_the_run_paused(
    live_app: FastAPI, live_client: AsyncClient, answers: list[dict[str, str]], message: str
) -> None:
    run_id = await _paused_run(live_app, live_client)
    resp = await live_client.post(
        f"/runs/{run_id}/answers", json={"answers": answers}, headers=AUTH
    )
    assert resp.status_code == 422
    assert message in resp.json()["error"]["message"]
    body = (await live_client.get(f"/runs/{run_id}", headers=AUTH)).json()
    assert body["status"] == "awaiting_input"


async def test_evidence_over_300_chars_is_422(live_app: FastAPI, live_client: AsyncClient) -> None:
    run_id = await _paused_run(live_app, live_client)
    long = [{"question_id": "q1", "answer": "yes", "evidence": "x" * 301}]
    resp = await live_client.post(f"/runs/{run_id}/answers", json={"answers": long}, headers=AUTH)
    assert resp.status_code == 422
