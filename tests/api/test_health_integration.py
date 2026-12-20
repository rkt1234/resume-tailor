"""/health against real Postgres + Redis (compose `test` profile). Skipped if not set."""

import os

import pytest
from httpx import ASGITransport, AsyncClient

from app.config import get_settings
from app.main import create_app

pytestmark = pytest.mark.integration

DB_URL = os.environ.get("TEST_DATABASE_URL")
REDIS_URL = os.environ.get("TEST_REDIS_URL")


@pytest.mark.skipif(not (DB_URL and REDIS_URL), reason="TEST_DATABASE_URL/TEST_REDIS_URL not set")
async def test_health_with_real_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", DB_URL or "")
    monkeypatch.setenv("REDIS_URL", REDIS_URL or "")
    get_settings.cache_clear()
    app = create_app()
    try:
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.get("/health")
        checks = resp.json()["checks"]
        assert checks["db"] == "ok"
        assert checks["redis"] == "ok"
    finally:
        get_settings.cache_clear()
