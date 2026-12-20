"""GET /health: checks the database, Redis and the Tectonic binary. No auth."""

import asyncio
import shutil
from collections.abc import Awaitable, Callable

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

router = APIRouter(tags=["health"])

CHECK_TIMEOUT_S = 3.0


async def check_db(request: Request) -> bool:
    async with request.app.state.engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    return True


async def check_redis(request: Request) -> bool:
    return bool(await request.app.state.redis.ping())


async def check_tectonic(_: Request) -> bool:
    return shutil.which("tectonic") is not None


Check = Callable[[Request], Awaitable[bool]]


async def _run(check: Check, request: Request) -> str:
    """Run one check with a timeout; any exception counts as a failure."""
    try:
        ok = await asyncio.wait_for(check(request), CHECK_TIMEOUT_S)
        return "ok" if ok else "fail"
    except Exception:
        return "fail"


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    checks = {
        "db": await _run(check_db, request),
        "redis": await _run(check_redis, request),
        "tectonic": await _run(check_tectonic, request),
    }
    healthy = all(v == "ok" for v in checks.values())
    body = {"status": "ok" if healthy else "degraded", "checks": checks}
    return JSONResponse(body, status_code=200 if healthy else 503)
