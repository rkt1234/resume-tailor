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


# --- requirement coverage (tailoring) --------------------------------------------------------


def _match(req: str, *ids: str, status: str = "matched"):
    from app.models import RequirementMatch

    return RequirementMatch(requirement=req, priority="must", status=status, evidence_ids=list(ids))


def test_a_requirement_whose_evidence_was_cut_is_uncovered() -> None:
    from app.guardrails import uncovered_requirements

    d = draft()  # cites the first 3 bullets of each role
    matches = [
        _match("Voice AI", "exp1-b3"),  # cited
        _match("High-volume backend", "exp1-b4", "exp1-b5"),  # neither bullet kept
        _match("Python", "summary", "skills-programming"),  # no bullet evidence: never uncovered
        _match("Telephony", status="missing"),
    ]
    assert [m.requirement for m in uncovered_requirements(d, matches)] == ["High-volume backend"]


def test_tailoring_map_shows_which_bullets_answer_each_requirement() -> None:
    from app.guardrails import tailoring_map

    rows = tailoring_map(draft(), [_match("Voice AI", "exp1-b3"), _match("Go", status="missing")])
    assert rows[0]["covered_by"] and ":" not in str(rows[0]["covered_by"][0])
    assert rows[1] == {
        "requirement": "Go",
        "priority": "must",
        "status": "missing",
        "covered_by": [],
    }


def test_the_writer_sees_each_requirement_with_its_proof() -> None:
    from app.nodes import job_brief
    from tests.graph_fixtures import job_analysis

    brief = job_brief(
        job_analysis(), [_match("Voice AI", "exp1-b3"), _match("Go", status="missing")]
    )
    assert "- [must] Voice AI | matched | exp1-b3" in brief
    assert "- [must] Go | missing | none: do not claim it" in brief


def test_the_judge_sees_the_whole_resume_for_the_summary() -> None:
    from app.nodes import judge_prompt

    d = draft()
    prompt = judge_prompt([d.summary, d.experience[0].bullets[0]], CTX, summary=d.summary)
    summary_part, bullet_part = prompt.split("\n\n[1]")
    assert "[exp2-b1]" in summary_part and "[exp2-b1]" not in bullet_part


def test_lead_phrases_are_framing_not_checked_for_tech_terms() -> None:
    b4 = SAMPLE_RESUME.experience[0].bullets[3]  # payments: never says "backend"
    body = b4.text.split(":", 1)[1]
    assert check_bullet(bullet(f"**High-volume payment backend**:{body}", b4.id), CTX) is None
    claim = check_bullet(bullet(f"**Payments**: built it in Go.{body}", b4.id), CTX)
    assert claim is not None and claim.reason == "unsupported_skill: go"  # body still checked


def test_pasted_job_lines_and_repeated_leads_are_flagged() -> None:
    from app.guardrails import copied_phrases

    d = draft()
    first, second = d.experience[0].bullets[0], d.experience[0].bullets[1]
    first.text = "**Strong hands-on software engineering**: " + first.text.split(":", 1)[1]
    second.text = "**Strong hands-on software engineering**: " + second.text.split(":", 1)[1]
    d.summary = bullet("Engineer with experience building high-volume backend systems.", "summary")
    problems = copied_phrases(
        d,
        ["Strong hands-on software engineering", "Experience building high-volume backend systems"],
    )
    assert "lead phrase used twice: 'Strong hands-on software engineering'" in problems
    assert any(p.startswith("lead phrase copies the job posting") for p in problems)
    assert any(p.startswith("summary pastes a job requirement") for p in problems)
    assert copied_phrases(draft(), ["Strong hands-on software engineering"]) == []
