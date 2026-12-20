"""Phase 5: write_resume <-> critique loop, the revision cap and the LLM judge."""

import json
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from app.graph import compile_graph, make_serializer
from app.models import JudgeReport, JudgeVerdict, ResumeDraft, TailoredBullet
from tests.fakes import FakeChatModel
from tests.graph_fixtures import RESUME_ID, SAMPLE_JOB, needs_tectonic, resume_draft, scripted_model

INVENTED = "Cut infrastructure costs by 37% across all services."


def draft_with_invented_metric() -> ResumeDraft:
    d = resume_draft()
    first = d.experience[0].bullets[0]
    d.experience[0].bullets.append(TailoredBullet(text=INVENTED, source_ids=[first.source_ids[0]]))
    return d


async def run(model: FakeChatModel, make_deps, tmp_path: Path) -> tuple[dict, dict]:
    graph = compile_graph(make_deps(model), InMemorySaver(serde=make_serializer()))
    cfg = {"configurable": {"thread_id": "run-1"}}
    final = await graph.ainvoke(
        {"run_id": "run-1", "resume_id": RESUME_ID, "job_text": SAMPLE_JOB}, cfg
    )
    report = json.loads((tmp_path / "artifacts" / final["artifacts"]["report"]).read_text())
    return final, report


def nodes(final: dict) -> list[str]:
    return [e.split(":")[0] for e in final["events"]]


@needs_tectonic
async def test_a_rejected_draft_is_revised_with_feedback(make_deps, tmp_path: Path) -> None:
    model = scripted_model()
    model.structured["ResumeDraft"] = [draft_with_invented_metric(), resume_draft()]
    final, report = await run(model, make_deps, tmp_path)

    assert nodes(final)[4:] == [
        "write_resume",
        "critique",
        "write_resume",
        "critique",
        "render_pdf",
    ]
    first, second = final["critiques"]
    assert not first.passed and first.rejected_claims[0].reason == "unsupported_metric: 37%"
    assert second.passed
    assert INVENTED in model.last_prompt("ResumeDraft")  # feedback reached the writer
    assert report["revisions"] == 2 and report["warnings"] == []


@needs_tectonic
async def test_at_the_cap_the_best_draft_renders_without_rejected_bullets(
    make_deps, tmp_path: Path
) -> None:
    model = scripted_model()
    model.structured["ResumeDraft"] = [draft_with_invented_metric()]  # never fixed
    final, report = await run(model, make_deps, tmp_path)

    assert nodes(final).count("write_resume") == 3  # MAX_REVISIONS
    tex = (tmp_path / "artifacts" / final["artifacts"]["tex"]).read_text()
    assert "37" not in tex
    assert report["warnings"][0].startswith("revision cap reached after 3 drafts")
    assert any(INVENTED in w for w in report["warnings"])
    assert report["removed_claims"][0]["text"] == INVENTED


@needs_tectonic
async def test_the_judge_catches_an_exaggeration(make_deps, tmp_path: Path) -> None:
    model = scripted_model()
    flagged = JudgeReport(
        verdicts=[JudgeVerdict(index=0, verdict="unsupported", reason="claims a track record")]
    )
    model.structured["JudgeReport"] = [flagged, JudgeReport(verdicts=[])]
    final, _ = await run(model, make_deps, tmp_path)

    first, second = final["critiques"]
    assert first.rejected_claims[0].reason == "judge: claims a track record"
    assert first.rejected_claims[0].text == resume_draft().summary.text  # [0] is the summary
    assert second.passed
    assert "BULLET:" in model.last_prompt("JudgeReport")


@needs_tectonic
async def test_dropping_a_requirements_evidence_forces_a_revision(
    make_deps, tmp_path: Path
) -> None:
    """The Otavo bug: the writer cut the one bullet that proved a job requirement."""
    model = scripted_model()  # Go is 'partial' with evidence exp1-b1
    cut = resume_draft()
    cut.experience[0].bullets = cut.experience[0].bullets[1:]  # exp1-b1 dropped
    model.structured["ResumeDraft"] = [cut, resume_draft()]
    final, report = await run(model, make_deps, tmp_path)

    first, second = final["critiques"]
    assert not first.passed and first.uncovered_requirements == ["Go"]
    assert any("'Go'" in f and "exp1-b1" in f for f in first.feedback)
    assert "'Go'" in model.last_prompt("ResumeDraft")  # feedback reached the writer
    assert second.passed
    go_row = next(r for r in report["tailoring"] if r["requirement"] == "Go")
    assert go_row["covered_by"]
