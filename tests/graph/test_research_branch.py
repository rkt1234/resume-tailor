"""Phase 3: should_research edge + research_company (Tavily as a tool, max 2 searches)."""

from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.deps import AgentDeps
from app.agent.graph import compile_graph, make_serializer
from app.agent.schemas import CompanyContext
from app.agent.web_search import WebSearchError
from tests.fakes import FakeChatModel, tool_call
from tests.graph.conftest import RESUME_ID, SAMPLE_JOB, job_analysis, scripted_model

URL = "https://zentrovale.example.com/about"


class FakeWebSearch:
    def __init__(self, fail: bool = False) -> None:
        self.queries: list[str] = []
        self.fail = fail

    async def search(self, query: str) -> list[dict[str, str]]:
        self.queries.append(query)
        if self.fail:
            raise WebSearchError("tavily is down")
        return [
            {"title": "About Zentrovale", "url": URL, "content": "Invoice reconciliation for SMBs."}
        ]


def research_model(**job_overrides: Any) -> FakeChatModel:
    model = scripted_model()
    model.structured["JobAnalysis"] = [job_analysis(needs_research=True, **job_overrides)]
    model.structured["CompanyContext"] = [
        CompanyContext(
            summary="Zentrovale builds invoice reconciliation software for small businesses.",
            tech_hints=["python"],
            sources=[URL, "https://invented.example.org/"],
        )
    ]
    # research: one search, then stop; then match_requirements' own tool turns follow
    model.tool_turns = [
        tool_call("tavily_search", {"query": "Zentrovale Dynamics product"}, "t1"),
        AIMessage(content="enough"),
        *model.tool_turns,
    ]
    return model


def _run_inputs() -> dict[str, Any]:
    return {"run_id": "r1", "resume_id": RESUME_ID, "job_text": SAMPLE_JOB}


CFG = {"configurable": {"thread_id": "r1"}}


@pytest.fixture(autouse=True)
def no_latex(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.render.latex import RenderResult, render_tex

    monkeypatch.setattr(
        "app.agent.nodes.render_pdf.render_to_fit",
        lambda doc, kws: RenderResult(tex=render_tex(doc), pdf=b"%PDF-x", pages=1),
    )


def _graph(model: FakeChatModel, make_deps: Callable[[FakeChatModel], AgentDeps], search: Any):
    deps = make_deps(model)
    deps.web_search = search
    return compile_graph(deps, InMemorySaver(serde=make_serializer()))


def _nodes(final: dict[str, Any]) -> list[str]:
    return [e.split(":")[0] for e in final["events"]]


async def test_vague_posting_takes_the_research_branch(make_deps) -> None:  # type: ignore[no-untyped-def]
    search = FakeWebSearch()
    model = research_model()
    final = await _graph(model, make_deps, search).ainvoke(_run_inputs(), CFG)

    assert _nodes(final)[:4] == [
        "load_inputs",
        "analyze_job",
        "research_company",
        "match_requirements",
    ]
    assert search.queries == ["Zentrovale Dynamics product"]
    assert final["company"].summary.startswith("Zentrovale builds")
    assert final["company"].sources == [URL]  # invented URL dropped
    # the writer saw the company context, labelled as framing only
    writer_prompt = str(model.seen_messages[-1][-1].content)
    assert "Company context (for framing only" in writer_prompt


async def test_detailed_posting_skips_research(make_deps) -> None:  # type: ignore[no-untyped-def]
    search = FakeWebSearch()
    final = await _graph(scripted_model(), make_deps, search).ainvoke(_run_inputs(), CFG)
    assert "research_company" not in _nodes(final)
    assert search.queries == []
    assert final.get("company") is None


async def test_search_count_is_capped_at_two(make_deps) -> None:  # type: ignore[no-untyped-def]
    search = FakeWebSearch()
    model = research_model()
    model.tool_turns = []
    model.endless_tool_call = tool_call("tavily_search", {"query": "again"}, "t")
    deps = make_deps(model)
    deps.web_search = search
    deps.settings.max_tool_calls = 3  # keep match_requirements' endless loop short too
    final = await compile_graph(deps, InMemorySaver(serde=make_serializer())).ainvoke(
        _run_inputs(), CFG
    )
    assert len(search.queries) == 2
    assert "research_company: 2 searches" in final["events"]


async def test_tavily_failure_does_not_fail_the_run(make_deps) -> None:  # type: ignore[no-untyped-def]
    final = await _graph(research_model(), make_deps, FakeWebSearch(fail=True)).ainvoke(
        _run_inputs(), CFG
    )
    assert final["company"] is None
    assert "research_company: search failed, continuing" in final["events"]
    assert "render_pdf" in _nodes(final)


async def test_missing_tavily_key_skips_research(make_deps) -> None:  # type: ignore[no-untyped-def]
    final = await _graph(research_model(), make_deps, None).ainvoke(_run_inputs(), CFG)
    assert "research_company: skipped (search not configured)" in final["events"]
    assert "render_pdf" in _nodes(final)
