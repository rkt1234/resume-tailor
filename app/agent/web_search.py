"""Tavily web search with a 24 h Redis cache keyed by the normalised query.

Results are untrusted web text: the tool wraps them in <search_results> tags, and the prompt
tells the model to treat them as data.
"""

import hashlib
import json
from typing import Any, Protocol

import httpx

from app.guardrails.ats import normalize

TAVILY_URL = "https://api.tavily.com/search"
CACHE_TTL_S = 24 * 60 * 60
MAX_RESULTS = 5
SNIPPET_CHARS = 600


class Cache(Protocol):
    async def get(self, key: str) -> Any: ...

    async def set(self, key: str, value: str, ex: int | None = None) -> Any: ...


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
        try:
            resp = await client.post(TAVILY_URL, json=body, headers=headers)
            resp.raise_for_status()
            data = resp.json()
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
