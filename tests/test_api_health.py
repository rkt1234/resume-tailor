import pytest
from httpx import AsyncClient

from app.controllers import health_controller


async def test_health_ok_without_api_key(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health_controller.shutil, "which", lambda _: "/usr/bin/tectonic")
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "checks": {"tectonic": "ok"}}


async def test_health_reports_missing_tectonic(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health_controller.shutil, "which", lambda _: None)
    resp = await client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["checks"] == {"tectonic": "fail"}
