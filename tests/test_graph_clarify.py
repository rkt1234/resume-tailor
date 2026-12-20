"""Phase 4: clarify_gaps pauses with interrupt() and resumes with Command(resume=...)."""

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.graph import NodeFailure, compile_graph, make_serializer
from app.models import RequirementMatch
from app.nodes import MAX_QUESTIONS, build_questions
from tests.graph_fixtures import RESUME_ID, SAMPLE_JOB, scripted_model

CFG = {"configurable": {"thread_id": "r1"}}
INPUTS = {"run_id": "r1", "resume_id": RESUME_ID, "job_text": SAMPLE_JOB}


@pytest.fixture(autouse=True)
def no_latex(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.latex import RenderResult, render_tex

    monkeypatch.setattr(
        "app.nodes.render_to_fit",
        lambda doc, kws: RenderResult(tex=render_tex(doc), pdf=b"%PDF-x", pages=1),
    )


@pytest.fixture
def paused(make_deps):  # type: ignore[no-untyped-def]
    model = scripted_model(go="missing")
    graph = compile_graph(make_deps(model), InMemorySaver(serde=make_serializer()))
    return graph, model


async def _pause(graph: Any) -> list[dict[str, Any]]:
    await graph.ainvoke(INPUTS, CFG)
    snap = await graph.aget_state(CFG)
    assert snap.next == ("clarify_gaps",)
    return list(snap.tasks[0].interrupts[0].value["questions"])


async def test_missing_must_have_pauses_with_one_batched_question(paused) -> None:  # type: ignore[no-untyped-def]
    graph, _ = paused
    questions = await _pause(graph)
    assert [q["requirement"] for q in questions] == ["Go"]
    assert questions[0]["id"] == "q1"
    assert "Go" in questions[0]["question"]


async def test_yes_with_evidence_becomes_a_citable_confirmed_fact(paused) -> None:  # type: ignore[no-untyped-def]
    graph, model = paused
    await _pause(graph)
    answer = [{"question_id": "q1", "answer": "yes", "evidence": "Built 2 internal services in Go"}]
    final = await graph.ainvoke(Command(resume=answer), CFG)

    assert [f.id for f in final["confirmed"]] == ["uc-1"]
    assert final["confirmed"][0].text == "Built 2 internal services in Go"
    go = next(m for m in final["matches"] if m.requirement == "Go")
    assert (go.status, go.evidence_ids) == ("matched", ["uc-1"])
    # the writer was shown the fact with its id, so it can cite it
    writer_prompt = str(model.seen_messages[-1][-1].content)
    assert "[uc-1] Go: Built 2 internal services in Go" in writer_prompt
    assert "render_pdf: 1 page(s)" in final["events"]


@pytest.mark.parametrize("answer", ["no", "skip"])
async def test_no_or_skip_marks_requirement_declined(paused, answer: str) -> None:  # type: ignore[no-untyped-def]
    graph, model = paused
    await _pause(graph)
    final = await graph.ainvoke(Command(resume=[{"question_id": "q1", "answer": answer}]), CFG)
    assert final["declined"] == ["Go"]
    assert final.get("confirmed", []) == []
    assert "uc-1" not in str(model.seen_messages[-1][-1].content)


async def test_yes_without_evidence_is_rejected(paused) -> None:  # type: ignore[no-untyped-def]
    graph, _ = paused
    await _pause(graph)
    with pytest.raises(NodeFailure, match="needs one line of evidence"):
        await graph.ainvoke(Command(resume=[{"question_id": "q1", "answer": "yes"}]), CFG)


async def test_no_missing_must_haves_means_no_interrupt(make_deps) -> None:  # type: ignore[no-untyped-def]
    graph = compile_graph(make_deps(scripted_model()), InMemorySaver(serde=make_serializer()))
    final = await graph.ainvoke(INPUTS, CFG)
    assert "clarify_gaps: nothing to ask" in final["events"]
    assert (await graph.aget_state(CFG)).next == ()


def test_at_most_five_questions_in_job_order() -> None:
    matches = [
        RequirementMatch(
            requirement=f"skill {i}", priority="must", status="missing", evidence_ids=[]
        )
        for i in range(8)
    ] + [RequirementMatch(requirement="nice", priority="nice", status="missing", evidence_ids=[])]
    questions = build_questions(matches)
    assert len(questions) == MAX_QUESTIONS
    assert [q.requirement for q in questions] == [f"skill {i}" for i in range(5)]
