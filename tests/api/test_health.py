from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.api import health


class FakeConn:
    async def __aenter__(self) -> "FakeConn":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def execute(self, _: Any) -> None:
        return None


class FakeEngine:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def connect(self) -> FakeConn:
        if self.fail:
            raise ConnectionError("db down")
        return FakeConn()


class FakeRedis:
    def __init__(self, ok: bool = True) -> None:
        self.ok = ok

    async def ping(self) -> bool:
        if not self.ok:
            raise ConnectionError("redis down")
        return True


@pytest.fixture
def tectonic_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health.shutil, "which", lambda _: "/usr/bin/tectonic")


async def test_health_ok(app: FastAPI, client: AsyncClient, tectonic_present: None) -> None:
    app.state.engine = FakeEngine()
    app.state.redis = FakeRedis()
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "checks": {"db": "ok", "redis": "ok", "tectonic": "ok"},
    }


async def test_health_needs_no_api_key(
    app: FastAPI, client: AsyncClient, tectonic_present: None
) -> None:
    app.state.engine = FakeEngine()
    app.state.redis = FakeRedis()
    assert (await client.get("/health")).status_code == 200


async def test_health_reports_failing_dependencies(
    app: FastAPI, client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    app.state.engine = FakeEngine(fail=True)
    app.state.redis = FakeRedis(ok=False)
    monkeypatch.setattr(health.shutil, "which", lambda _: None)
    resp = await client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["checks"] == {"db": "fail", "redis": "fail", "tectonic": "fail"}
