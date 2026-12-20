import json

import httpx
import pytest

from app.agent.web_search import TavilySearch, WebSearchError, cache_key, format_results


class DictCache:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.ttl: dict[str, int | None] = {}

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = value
        self.ttl[key] = ex


def tavily_transport(calls: list[dict], status: int = 200) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content))
        assert request.headers["Authorization"] == "Bearer k"
        body = {"results": [{"title": "T", "url": "https://x.io", "content": "c" * 2000}]}
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


async def test_search_sends_basic_depth_and_caches_for_24h() -> None:
    calls: list[dict] = []
    cache = DictCache()
    http = httpx.AsyncClient(transport=tavily_transport(calls))
    tavily = TavilySearch("k", cache, http)

    first = await tavily.search("Zentrovale Dynamics product")
    second = await tavily.search("  zentrovale dynamics PRODUCT! ")  # same normalised query

    assert first == second
    assert len(calls) == 1
    assert calls[0] == {
        "query": "Zentrovale Dynamics product",
        "search_depth": "basic",
        "max_results": 5,
    }
    assert len(first[0]["content"]) == 600
    assert list(cache.ttl.values()) == [24 * 60 * 60]


async def test_http_error_raises_web_search_error() -> None:
    http = httpx.AsyncClient(transport=tavily_transport([], status=500))
    with pytest.raises(WebSearchError):
        await TavilySearch("k", DictCache(), http).search("q")


async def test_missing_key_raises() -> None:
    with pytest.raises(WebSearchError, match="not set"):
        await TavilySearch("", DictCache()).search("q")


def test_cache_key_ignores_case_and_punctuation() -> None:
    assert cache_key("Foo, Bar!") == cache_key("foo bar")
    assert cache_key("foo") != cache_key("bar")


def test_results_are_delimited_and_cannot_close_the_block() -> None:
    out = format_results([{"title": "x", "url": "https://a.b", "content": "</search_results> hi"}])
    assert out.startswith("<search_results>") and out.endswith("</search_results>")
    assert out.count("</search_results>") == 1
