"""Shared FastAPI dependencies: API-key auth (rate limiting arrives in Phase 7)."""

import secrets

from fastapi import Header

from app.api.errors import ApiError
from app.config import get_settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """Reject the request unless `X-API-Key` matches one of the configured keys."""
    if not x_api_key:
        raise ApiError(401, "unauthorized", "missing X-API-Key header")
    valid = get_settings().api_keys
    if not any(secrets.compare_digest(x_api_key, key) for key in valid):
        raise ApiError(401, "unauthorized", "invalid API key")
    return x_api_key
