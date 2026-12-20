"""Tavily web search with a 24 h in-memory cache keyed by the normalised query.

Results are untrusted web text: the tool wraps them in <search_results> tags, and the prompt
tells the model to treat them as data.
"""

import hashlib
import json
import time
from typing import Any, Protocol

import httpx

from app.guardrails import normalize
from app.retry import with_retries

TAVILY_URL = "https://api.tavily.com/search"
CACHE_TTL_S = 24 * 60 * 60
MAX_RESULTS = 5
SNIPPET_CHARS = 600


class Cache(Protocol):
    async def get(self, key: str) -> Any: ...

    async def set(self, key: str, value: str, ex: int | None = None) -> Any: ...


class MemoryCache:
    """A tiny TTL cache (same get/set shape as Redis, so it could be swapped later)."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[float, str]] = {}

    async def get(self, key: str) -> str | None:
        item = self._items.get(key)
        if item is None or item[0] < time.monotonic():
            self._items.pop(key, None)
            return None
        return item[1]

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        expires = time.monotonic() + (ex if ex is not None else 10**9)
        self._items[key] = (expires, value)


class WebSearchError(RuntimeError):
    pass


def cache_key(query: str) -> str:
    digest = hashlib.sha256(normalize(query, synonyms={}).encode()).hexdigest()[:32]
    return f"tavily:{digest}"


class TavilySearch:
    def __init__(self, api_key: str, cache: Cache, http: httpx.AsyncClient | None = None) -> None:
        self.api_key = api_key
        self.cache = cache
        self.http = http

    async def search(self, query: str) -> list[dict[str, str]]:
        """[{title, url, content}], from cache when possible. Raises WebSearchError."""
        key = cache_key(query)
        cached = await self.cache.get(key)
        if cached:
            results: list[dict[str, str]] = json.loads(cached)
            return results
        results = await self._call(query)
        await self.cache.set(key, json.dumps(results), ex=CACHE_TTL_S)
        return results

    async def _call(self, query: str) -> list[dict[str, str]]:
        if not self.api_key:
            raise WebSearchError("TAVILY_API_KEY is not set")
        body = {"query": query, "search_depth": "basic", "max_results": MAX_RESULTS}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        client = self.http or httpx.AsyncClient(timeout=15)

        async def post() -> dict[str, Any]:
            resp = await client.post(TAVILY_URL, json=body, headers=headers)
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
            return data

        try:
            data = await with_retries(post, "tavily")
        except (httpx.HTTPError, ValueError) as exc:
            raise WebSearchError(f"tavily search failed: {exc}") from exc
        finally:
            if self.http is None:
                await client.aclose()
        return [
            {
                "title": str(r.get("title", "")),
                "url": str(r.get("url", "")),
                "content": str(r.get("content", ""))[:SNIPPET_CHARS],
            }
            for r in data.get("results", [])
        ]


def format_results(results: list[dict[str, str]]) -> str:
    body = "\n\n".join(f"[{r['url']}] {r['title']}\n{r['content']}" for r in results)
    safe = (body or "no results").replace("</search_results>", "</search results>")
    return f"<search_results>\n{safe}\n</search_results>"
