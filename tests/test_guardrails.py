"""Phase 5 deterministic guardrails: numbers, grounding, ATS coverage, length, removal."""

from app.guardrails import (
    LINE_BUDGET,
    GroundingContext,
    ats_coverage,
    check_bullet,
    check_grounding,
    claimable_keywords,
    estimate_lines,
    extract_numbers,
    remove_rejected,
)
from app.models import ConfirmedFact, TailoredBullet
from tests.graph_fixtures import SAMPLE_RESUME, resume_draft

B1 = SAMPLE_RESUME.experience[0].bullets[0]
CTX = GroundingContext.build(SAMPLE_RESUME, [], ["Python", "FastAPI", "Go", "PostgreSQL"])


def bullet(text: str, *ids: str) -> TailoredBullet:
    return TailoredBullet(text=text, source_ids=list(ids))


def draft():
    return resume_draft().to_tailored(SAMPLE_RESUME)


def test_numbers_are_compared_in_canonical_form() -> None:
    assert extract_numbers("7,000 users") == extract_numbers("**7K** users") == {"7000"}
    assert extract_numbers("30 percent faster, 3x") == {"30%", "3x"}
    assert extract_numbers("v2.5 of 8.07/10") >= {"8.07", "10"}


def test_a_reworded_bullet_with_its_own_source_passes() -> None:
    assert check_bullet(bullet(B1.text.replace("Developed", "Created"), B1.id), CTX) is None


def test_unknown_or_missing_source_ids_are_rejected() -> None:
    assert "unknown_source" in check_bullet(bullet("Did things", "exp9-b9"), CTX).reason
    assert "no source ids" in check_bullet(bullet("Did things"), CTX).reason


def test_an_invented_metric_is_rejected() -> None:
    claim = check_bullet(bullet(B1.text + " Cut costs by 37%.", B1.id), CTX)
    assert claim is not None and claim.reason == "unsupported_metric: 37%"


def test_a_skill_the_source_does_not_mention_is_rejected() -> None:
    claim = check_bullet(bullet("Built the pipelines in Go", B1.id), CTX)
    assert claim is not None and claim.reason == "unsupported_skill: go"


def test_a_confirmed_fact_makes_the_skill_citable() -> None:
    fact = ConfirmedFact(id="uc-1", requirement="Go", text="Built 2 internal services in Go")
    ctx = GroundingContext.build(SAMPLE_RESUME, [fact], ["Go"])
    assert check_bullet(bullet("Built 2 internal services in **Go**", "uc-1"), ctx) is None


def test_the_summary_may_draw_on_the_whole_resume() -> None:
    d = draft()
    d.summary = bullet("Backend engineer working with Python, FastAPI and LangGraph", "summary")
    assert check_grounding(d, CTX) == []


def test_an_invented_skill_in_the_skills_section_is_rejected() -> None:
    d = draft()
    d.skills["Languages"] = ["Python", "Rust"]
    assert [r.text for r in check_grounding(d, CTX)] == ["Rust"]


def test_claimable_keywords_skip_unevidenced_and_declined() -> None:
    assert claimable_keywords(["Python", "Go", "FastAPI"], CTX, []) == ["python", "fastapi"]
    assert claimable_keywords(["Python", "FastAPI"], CTX, ["FastAPI experience"]) == ["python"]


def test_ats_coverage_counts_claimable_keywords_in_the_draft() -> None:
    d = draft()
    assert ats_coverage(d, ["python", "fastapi"]) == (1.0, [])
    assert ats_coverage(d, ["python", "zentrovale"]) == (0.5, ["zentrovale"])
    assert ats_coverage(d, []) == (1.0, [])


def test_length_estimate_fits_the_budget_for_the_sample() -> None:
    assert estimate_lines(draft(), SAMPLE_RESUME) <= LINE_BUDGET


def test_remove_rejected_drops_bullets_skills_and_empty_roles() -> None:
    d = draft()
    first_role = d.experience[0]
    rejected = [
        *[check_bullet(bullet(b.text, "exp9-b9"), CTX) for b in first_role.bullets],
        check_bullet(bullet(d.summary.text, "nope"), CTX),
    ]
    d.skills["Languages"] = ["Python", "Rust"]
    rejected += check_grounding(d, CTX)
    cleaned = remove_rejected(d, [r for r in rejected if r], SAMPLE_RESUME)
    assert first_role.company not in [e.company for e in cleaned.experience]
    assert cleaned.summary.text == SAMPLE_RESUME.summary
    assert "Rust" not in cleaned.skills["Languages"]


def test_the_writer_sees_every_citable_id_including_skills() -> None:
    """The writer once guessed `skills-genai` because skill lines were shown without ids."""
    from app.models import bullet_index
    from app.nodes import sources_block

    block = sources_block(SAMPLE_RESUME, [])
    assert all(f"[{bid}]" in block for bid in bullet_index(SAMPLE_RESUME))
