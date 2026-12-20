"""Shared fixtures. Tests need no keys, no network and no services: the LLM is faked and all
storage is in memory."""

import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

# Tests must never pick up a developer's real .env keys.
os.environ["API_KEYS"] = "test-key"
os.environ["GOOGLE_API_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""

from app.config import get_settings  # noqa: E402
from app.main import create_app  # noqa: E402
from tests.graph_fixtures import graph, make_deps, model  # noqa: E402,F401  (graph fixtures)

get_settings.cache_clear()

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}


@pytest.fixture
def app() -> FastAPI:
    """App without lifespan (for routes that need no state, e.g. /health and auth)."""
    return create_app()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c


@pytest.fixture
async def live_app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncIterator[FastAPI]:
    """The full app with its lifespan: in-memory repositories, graph and runner."""
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    get_settings.cache_clear()
    app = create_app()
    async with app.router.lifespan_context(app):
        yield app
    get_settings.cache_clear()


@pytest.fixture
async def live_client(live_app: FastAPI) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=live_app), base_url="http://test") as c:
        yield c


@pytest.fixture(autouse=True)
def no_retry_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Retries happen but never actually sleep; the waits are recorded for assertions."""
    waits: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr("app.retry.sleep", fake_sleep)
    return waits
