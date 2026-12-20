import json

import pytest
from langgraph.graph.state import CompiledStateGraph

from app.graph import NodeFailure
from app.nodes import BUDGET_EXHAUSTED, clean_keywords
from tests.fakes import FakeChatModel, tool_call
from tests.graph_fixtures import RESUME_ID, SAMPLE_JOB, needs_tectonic


def config(run_id: str = "run-1") -> dict:
    return {"configurable": {"thread_id": run_id}}


def inputs(run_id: str = "run-1", **extra: object) -> dict:
    return {"run_id": run_id, "resume_id": RESUME_ID, "job_text": SAMPLE_JOB, **extra}


@needs_tectonic
async def test_sample_job_produces_a_tailored_pdf(
    graph: CompiledStateGraph, model: FakeChatModel, tmp_path
) -> None:
    final = await graph.ainvoke(inputs(), config())

    # node order, via the progress events
    nodes = [e.split(":")[0] for e in final["events"]]
    assert nodes == [
        "load_inputs",
        "analyze_job",
        "match_requirements",
        "clarify_gaps",
        "write_resume",
        "critique",
        "render_pdf",
    ]
    # outputs stored
    pdf = (tmp_path / "artifacts" / final["artifacts"]["pdf"]).read_bytes()
    assert pdf.startswith(b"%PDF")
    tex = (tmp_path / "artifacts" / final["artifacts"]["tex"]).read_text()
    assert r"\textbf{Backend \& GenAI Engineer} building Python" in tex
    report = json.loads((tmp_path / "artifacts" / final["artifacts"]["report"]).read_text())
    assert report["job_title"] == "Backend Engineer, GenAI Platform"
    assert report["warnings"] == []


async def test_keywords_are_normalised(graph: CompiledStateGraph, monkeypatch) -> None:
    monkeypatch.setattr("app.nodes.render_to_fit", _fake_render)
    final = await graph.ainvoke(inputs(), config())
    assert final["job"].keywords == ["python", "fastapi", "postgresql", "go", "langgraph"]


async def test_tools_were_called_and_evidence_is_sanitised(
    graph: CompiledStateGraph, model: FakeChatModel, monkeypatch
) -> None:
    monkeypatch.setattr("app.nodes.render_to_fit", _fake_render)
    final = await graph.ainvoke(inputs(), config())
    # the tool results were fed back to the model
    flat = [str(m.content) for msgs in model.seen_messages for m in msgs]
    assert any("[exp2-b3]" in c for c in flat)
    by_req = {m.requirement: m for m in final["matches"]}
    assert by_req["FastAPI"].evidence_ids == ["proj1-b3"]  # made-up id dropped
    assert by_req["Go"].status == "partial"


async def test_tool_budget_is_enforced_in_code(
    model: FakeChatModel, make_deps, monkeypatch
) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from app.graph import compile_graph, make_serializer

    monkeypatch.setattr("app.nodes.render_to_fit", _fake_render)
    model.endless_tool_call = tool_call("search_resume", {"query": "python"})
    deps = make_deps(model)
    deps.settings.max_tool_calls = 12
    g = compile_graph(deps, InMemorySaver(serde=make_serializer()))
    final = await g.ainvoke(inputs(), config())
    assert "12 tool calls" in final["events"][2]
    assert model.calls.count("chat") == 12


async def test_job_text_too_short_fails_in_load_inputs(graph: CompiledStateGraph) -> None:
    with pytest.raises(NodeFailure) as err:
        await graph.ainvoke(inputs(job_text="too short"), config())
    assert err.value.node == "load_inputs"
    assert "too short" in str(err.value)


async def test_unknown_resume_fails(graph: CompiledStateGraph) -> None:
    with pytest.raises(NodeFailure, match="not found"):
        await graph.ainvoke({**inputs(), "resume_id": "nope"}, config())


def test_clean_keywords_caps_at_40() -> None:
    kws = [f"k{i}" for i in range(50)] + ["K1"]
    assert len(clean_keywords(kws)) == 40


# --- helpers ----------------------------------------------------------------------------------


def _fake_render(doc, keywords):  # type: ignore[no-untyped-def]
    from app.latex import RenderResult, render_tex

    return RenderResult(tex=render_tex(doc), pdf=b"%PDF-fake", pages=1)


def test_budget_message_constant() -> None:
    assert "budget" in BUDGET_EXHAUSTED


async def test_unknown_tool_calls_count_against_the_budget(
    model: FakeChatModel, make_deps, monkeypatch
) -> None:
    """Regression: a model that keeps calling a tool we don't offer used to loop forever."""
    from langgraph.checkpoint.memory import InMemorySaver

    from app.graph import compile_graph, make_serializer

    monkeypatch.setattr("app.nodes.render_to_fit", _fake_render)
    model.endless_tool_call = tool_call("no_such_tool", {})
    deps = make_deps(model)
    deps.settings.max_tool_calls = 5
    g = compile_graph(deps, InMemorySaver(serde=make_serializer()))
    final = await g.ainvoke(inputs(), config())
    assert "5 tool calls" in final["events"][2]
    assert model.calls.count("chat") == 5


@needs_tectonic
async def test_bad_tool_arguments_go_back_to_the_model(graph, model: FakeChatModel) -> None:
    """Gemini once sent {"queries": [...]} to search_resume; the run must not fail on that."""
    model.tool_turns = [
        tool_call("search_resume", {"queries": ["Python"]}, "c1"),
        tool_call("search_resume", {"query": "Python"}, "c2"),
    ]
    final = await graph.ainvoke(inputs(), config())
    assert final["artifacts"]["pdf"]
    tool_msgs = [m for msgs in model.seen_messages for m in msgs if m.type == "tool"]
    assert any("invalid arguments for search_resume" in str(m.content) for m in tool_msgs)
