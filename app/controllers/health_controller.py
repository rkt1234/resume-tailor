"""GET /health: is Tectonic (the LaTeX compiler) installed? No auth."""

import shutil

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> JSONResponse:
    checks = {"tectonic": "ok" if shutil.which("tectonic") else "fail"}
    healthy = all(v == "ok" for v in checks.values())
    body = {"status": "ok" if healthy else "degraded", "checks": checks}
    return JSONResponse(body, status_code=200 if healthy else 503)
