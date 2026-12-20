"""In-memory rate limit per API key (sliding 60 s window) for the endpoints that cost money:
POST /resumes (a PDF is parsed by Gemini), POST /runs and POST /runs/{id}/retry."""

import math
import time
from collections import defaultdict, deque

from fastapi import Depends, Request

from app.controllers.auth import require_api_key
from app.controllers.errors import ApiError

WINDOW_S = 60.0


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def hit(self, key: str, now: float | None = None) -> float | None:
        """Count one request. Returns None if allowed, else seconds until the next slot."""
        now = time.monotonic() if now is None else now
        hits = self._hits[key]
        while hits and now - hits[0] >= WINDOW_S:
            hits.popleft()
        if len(hits) >= self.per_minute:
            return WINDOW_S - (now - hits[0])
        hits.append(now)
        return None


async def rate_limit(request: Request, api_key: str = Depends(require_api_key)) -> None:
    limiter: RateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    retry_after = limiter.hit(api_key)
    if retry_after is not None:
        seconds = max(1, math.ceil(retry_after))
        raise ApiError(
            429,
            "rate_limited",
            f"too many requests; try again in {seconds} s",
            headers={"Retry-After": str(seconds)},
        )
