"""Retry transient failures of LLM and Tavily calls: 3 retries with backoff.

Transient = rate limited (429 / RESOURCE_EXHAUSTED), server errors (5xx / UNAVAILABLE) and
timeouts. Anything else (bad request, wrong key, invalid schema) fails at once.
When Gemini says "Please retry in 11.8s", we wait that long (capped at MAX_WAIT_S).
"""

import asyncio
import re
from collections.abc import Awaitable, Callable

import httpx

from app.log import get_logger

RETRIES = 3
BASE_WAIT_S = 1.0
MAX_WAIT_S = 30.0

_TRANSIENT_RE = re.compile(
    r"\b(429|500|502|503|504)\b|RESOURCE_EXHAUSTED|UNAVAILABLE|DEADLINE_EXCEEDED|timed? ?out",
    re.IGNORECASE,
)
_RETRY_IN_RE = re.compile(r"retry in ([\d.]+)\s*s", re.IGNORECASE)

log = get_logger("retry")
sleep = asyncio.sleep  # tests replace this so they don't wait


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TimeoutException | httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return bool(_TRANSIENT_RE.search(str(exc)))


def wait_for(exc: BaseException, attempt: int) -> float:
    """Server-suggested wait if there is one, else exponential backoff: 1 s, 2 s, 4 s."""
    match = _RETRY_IN_RE.search(str(exc))
    wait = float(match.group(1)) + 0.5 if match else BASE_WAIT_S * 2**attempt
    return min(wait, MAX_WAIT_S)


async def with_retries[T](call: Callable[[], Awaitable[T]], what: str) -> T:
    """Run `call()`; on a transient error wait and try again, up to RETRIES more times."""
    for attempt in range(RETRIES + 1):
        try:
            return await call()
        except Exception as exc:
            if attempt == RETRIES or not is_transient(exc):
                raise
            wait = wait_for(exc, attempt)
            log.warning(
                "retrying", what=what, attempt=attempt + 1, wait_s=wait, error=str(exc)[:200]
            )
            await sleep(wait)
    raise AssertionError("unreachable")
