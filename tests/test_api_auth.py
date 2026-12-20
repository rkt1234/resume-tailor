from fastapi import Depends, FastAPI
from httpx import AsyncClient

from app.controllers.auth import require_api_key
from app.controllers.errors import ApiError
from tests.conftest import AUTH


def _add_protected_route(app: FastAPI) -> None:
    @app.get("/protected", dependencies=[Depends(require_api_key)])
    async def protected() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/boom")
    async def boom() -> None:
        raise ApiError(409, "conflict", "already applied")


async def test_missing_key_is_401_with_error_shape(app: FastAPI, client: AsyncClient) -> None:
    _add_protected_route(app)
    resp = await client.get("/protected")
    assert resp.status_code == 401
    assert resp.json() == {"error": {"code": "unauthorized", "message": "missing X-API-Key header"}}


async def test_wrong_key_is_401(app: FastAPI, client: AsyncClient) -> None:
    _add_protected_route(app)
    resp = await client.get("/protected", headers={"X-API-Key": "nope"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "unauthorized"


async def test_valid_key_passes(app: FastAPI, client: AsyncClient) -> None:
    _add_protected_route(app)
    resp = await client.get("/protected", headers=AUTH)
    assert resp.status_code == 200


async def test_api_error_uses_error_shape(app: FastAPI, client: AsyncClient) -> None:
    _add_protected_route(app)
    resp = await client.get("/boom")
    assert resp.status_code == 409
    assert resp.json() == {"error": {"code": "conflict", "message": "already applied"}}


async def test_unknown_route_uses_error_shape(client: AsyncClient) -> None:
    resp = await client.get("/does-not-exist")
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "not_found"


async def test_no_key_needed_when_api_keys_is_empty(monkeypatch, live_app) -> None:
    """The default (local use): API_KEYS empty means the demo page needs no key."""
    from httpx import ASGITransport, AsyncClient

    from app.config import get_settings

    monkeypatch.setenv("API_KEYS", "")
    get_settings.cache_clear()
    async with AsyncClient(transport=ASGITransport(app=live_app), base_url="http://t") as c:
        resp = await c.get("/runs/nope")
    assert resp.status_code == 404  # past auth: the run just doesn't exist
    get_settings.cache_clear()


def test_api_keys_default_to_empty(monkeypatch) -> None:
    from app.config import Settings

    monkeypatch.delenv("API_KEYS")
    assert Settings(_env_file=None).api_keys == []  # type: ignore[call-arg]
