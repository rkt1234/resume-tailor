"""Shared test fixtures. Unit tests need no keys, no network and no running services."""

import os
from collections.abc import AsyncIterator

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

# Tests must never pick up a developer's real .env keys.
os.environ["API_KEYS"] = "test-key"
os.environ["GOOGLE_API_KEY"] = ""
os.environ["TAVILY_API_KEY"] = ""
os.environ["LANGSMITH_API_KEY"] = ""

from app.config import get_settings  # noqa: E402
from app.main import create_app  # noqa: E402

get_settings.cache_clear()

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}


@pytest.fixture
def app() -> FastAPI:
    """App without lifespan: tests put whatever fakes they need on `app.state`."""
    return create_app()


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
