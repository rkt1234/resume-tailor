"""The graph's nodes, in the order they run:

load_inputs -> analyze_job -> [research_company] -> match_requirements -> clarify_gaps
-> write_resume -> render_pdf

Every node is `async def node(state, deps) -> state update`. app/graph.py wires them together.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import trafilatura
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from langgraph.types import interrupt
from pydantic import BaseModel, ValidationError

from app.deps import AgentDeps, Role
from app.guardrails import (
    LINE_BUDGET,
    GroundingContext,
    all_bullets,
    ats_coverage,
    check_grounding,
    claimable_keywords,
    copied_phrases,
    estimate_lines,
    remove_rejected,
    tailoring_map,
    uncovered_requirements,
)
from app.latex import LatexCompileError, document_from_tailored, render_to_fit
from app.log import get_logger
from app.models import (
    AgentState,
    ClarifyAnswer,
    ClarifyQuestion,
    CompanyContext,
    ConfirmedFact,
    Critique,
    JobAnalysis,
    JudgeReport,
    MasterResume,
    MatchReport,
    RejectedClaim,
    RequirementMatch,
    ResumeDraft,
    TailoredBullet,
    TailoredResume,
    bullet_index,
    skills_bullet_id,
)
from app.retry import with_retries
from app.tools import make_resume_tools, make_tavily_tool
from app.url_guard import UnsafeUrlError, check_url
from app.web_search import WebSearchError

log = get_logger("agent")


# ==============================================================================================
# Small helpers shared by the nodes.
# ==============================================================================================

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "templates"


class NodeError(RuntimeError):
    """A node failed in a way the user should see (stored as runs.error)."""


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")


def job_block(job_text: str) -> str:
    """Untrusted job text, delimited so the system prompt can say 'this is data'."""
    safe = job_text.replace("</job_posting>", "</job posting>")
    return f"<job_posting>\n{safe}\n</job_posting>"


def messages(system: str, human: str) -> list[BaseMessage]:
    return [SystemMessage(content=system), HumanMessage(content=human)]


async def structured_call[M: BaseModel](
    deps: AgentDeps, role: Role, schema: type[M], msgs: list[BaseMessage]
) -> M:
    """One LLM call that must return `schema` (Gemini structured output). Transient errors are
    retried; token usage is recorded for the cost report."""
    model = deps.chat(role).with_structured_output(schema, include_raw=True)
    out = await with_retries(lambda: model.ainvoke(msgs), f"{role} {schema.__name__}")
    # include_raw gives {"raw": AIMessage, "parsed": schema}; the test fake returns the object
    raw, result = (out.get("raw"), out.get("parsed")) if isinstance(out, dict) else (None, out)
    deps.usage.record(deps.model_name(role), raw)
    if not isinstance(result, schema):
        raise NodeError(f"model did not return a {schema.__name__}")
    return result


# ==============================================================================================
# load_inputs: load the master resume by id; take the pasted job text or fetch it from a URL.
# ==============================================================================================

MIN_JOB_CHARS = 200
MAX_JOB_CHARS = 20_000


class JobTextError(NodeError):
    pass


def validate_job_text(text: str) -> str:
    """Reject job text under 200 or over 20,000 characters (the API maps this to 422)."""
    text = text.strip()
    if len(text) < MIN_JOB_CHARS:
        raise JobTextError(f"job text is too short ({len(text)} chars; need at least 200)")
    if len(text) > MAX_JOB_CHARS:
        raise JobTextError(f"job text is too long ({len(text)} chars; max 20,000)")
    return text


MAX_REDIRECTS = 3


async def fetch_job_text(url: str, deps: AgentDeps) -> str:
    """GET the page (10 s timeout) and pull the main text out with trafilatura. Redirects are
    followed by hand so every hop passes the SSRF check."""
    fail = (
        "could not read a job posting from that link (the site may need a login or JavaScript); "
        "try the job page on the company's own careers site"
    )
    try:
        async with deps.http() as client:
            for _ in range(MAX_REDIRECTS + 1):
                await check_url(url)
                resp = await client.get(url)
                if not resp.is_redirect:
                    break
                url = str(resp.next_request.url) if resp.next_request else ""
            else:
                raise JobTextError("too many redirects")
            resp.raise_for_status()
    except UnsafeUrlError as exc:
        raise JobTextError(str(exc)) from exc
    except httpx.HTTPError as exc:
        raise JobTextError(fail) from exc
    text = trafilatura.extract(resp.text) or ""
    if not text.strip():
        raise JobTextError(fail)
    return text


async def load_inputs(state: AgentState, deps: AgentDeps) -> AgentState:
    resume = await deps.load_resume(state["resume_id"])
    if resume is None:
        raise NodeError(f"resume {state['resume_id']} not found")

    job_text = state.get("job_text") or ""
    job_url = state.get("job_url")
    if not job_text and job_url:
        job_text = await fetch_job_text(job_url, deps)

    return {
        "resume": resume,
        "job_text": validate_job_text(job_text),
        "revision": 0,
        "events": ["load_inputs: done"],
    }


# ==============================================================================================
# analyze_job: structured JobAnalysis (title, requirements, keywords, research decision).
# ==============================================================================================

MAX_KEYWORDS = 40


def clean_keywords(keywords: list[str]) -> list[str]:
    """Lowercase, trim, dedupe (keeping order), cap at 40."""
    seen: list[str] = []
    for kw in keywords:
        k = " ".join(kw.lower().split())
        if k and k not in seen:
            seen.append(k)
    return seen[:MAX_KEYWORDS]


async def analyze_job(state: AgentState, deps: AgentDeps) -> AgentState:
    job = await structured_call(
        deps,
        "writer",
        JobAnalysis,
        messages(load_prompt("analyze_job.v1"), job_block(state["job_text"])),
    )
    job = job.model_copy(update={"keywords": clean_keywords(job.keywords)})
    return {"job": job, "events": [f"analyze_job: {job.title} (research={job.needs_research})"]}


# ==============================================================================================
# research_company: only reached when should_research says so. Gemini calls tavily_search
# (at most 2 searches, enforced in code), then summarises into a CompanyContext.
#
# Tavily failures never fail the run: we log a warning and continue without research.
# ==============================================================================================

MAX_SEARCHES = 2


def should_research(state: AgentState) -> str:
    """Conditional edge after analyze_job: 'research' or 'skip'."""
    job = state.get("job")
    return "research" if job is not None and job.needs_research else "skip"


def research_brief(job: JobAnalysis) -> str:
    company = job.company or "unknown (infer it from the posting if you can)"
    return f"Company: {company}\nRole: {job.title}\nWhy research: {job.research_reason}"


def keep_cited_sources(ctx: CompanyContext, transcript: str) -> CompanyContext:
    """Drop any source URL the searches did not actually return."""
    sources = [u for u in ctx.sources if str(u) in transcript or str(u).rstrip("/") in transcript]
    return ctx.model_copy(update={"sources": sources})


async def research_company(state: AgentState, deps: AgentDeps) -> AgentState:
    job = state["job"]
    assert job is not None
    if deps.web_search is None:
        log.warning("research_skipped", run_id=state.get("run_id"), reason="no web search")
        return {"company": None, "events": ["research_company: skipped (search not configured)"]}

    msgs = messages(
        load_prompt("research_company.v1"),
        f"{research_brief(job)}\n\n{job_block(state['job_text'])}",
    )
    try:
        msgs, searches = await run_tool_loop(
            deps, [make_tavily_tool(deps.web_search)], msgs, MAX_SEARCHES
        )
    except WebSearchError as exc:
        log.warning("research_failed", run_id=state.get("run_id"), error=str(exc))
        return {"company": None, "events": ["research_company: search failed, continuing"]}
    if searches == 0:
        return {"company": None, "events": ["research_company: model made no searches"]}

    msgs.append(HumanMessage(content="Now write the CompanyContext."))
    ctx = await structured_call(deps, "writer", CompanyContext, msgs)
    transcript = "\n".join(str(m.content) for m in msgs)
    ctx = keep_cited_sources(ctx, transcript)
    return {"company": ctx, "events": [f"research_company: {searches} searches"]}


# ==============================================================================================
# match_requirements: Gemini calls resume tools until every requirement is labelled.
# Loop: the model asks for tool calls -> we run them -> feed results back. The tool budget
# (MAX_TOOL_CALLS, default 12 per run) is enforced here in code, not left to the prompt. Then one
# structured-output call turns the conversation into a MatchReport.
# ==============================================================================================

BUDGET_EXHAUSTED = "tool budget exhausted: label the remaining requirements with what you have"


def requirements_prompt(job: JobAnalysis) -> str:
    must = "\n".join(f"- [must] {r}" for r in job.must_have)
    nice = "\n".join(f"- [nice] {r}" for r in job.nice_to_have)
    return f"Requirements to match:\n{must}\n{nice}".strip()


async def call_tool(tool: BaseTool, args: dict[str, Any]) -> str:
    """Run one tool. Bad arguments (e.g. `queries` instead of `query`) go back to the model as
    an error message it can correct, instead of failing the run."""
    try:
        return str(await tool.ainvoke(args))
    except ValidationError as exc:
        return f"error: invalid arguments for {tool.name}: {exc.errors()[0]['msg']}; args: {args}"


async def run_tool_loop(
    deps: AgentDeps, tools: list[BaseTool], msgs: list[BaseMessage], max_calls: int
) -> tuple[list[BaseMessage], int]:
    """Let the model call tools until it stops or the budget runs out. Returns (msgs, calls).

    Every requested call counts against the budget, including calls to unknown tools, and the
    number of model turns is capped too, so a misbehaving model can never loop forever.
    """
    by_name = {t.name: t for t in tools}
    model = deps.chat("writer").bind_tools(tools)
    calls = 0
    for _turn in range(max_calls + 1):
        if calls >= max_calls:
            break
        ai = await with_retries(lambda: model.ainvoke(msgs), "match_requirements tools")
        deps.usage.record(deps.model_name("writer"), ai)
        if not isinstance(ai, AIMessage) or not ai.tool_calls:
            break
        msgs.append(ai)
        for call in ai.tool_calls:
            if calls >= max_calls:
                result = BUDGET_EXHAUSTED
            elif call["name"] not in by_name:
                result = f"unknown tool {call['name']}"
                calls += 1
            else:
                result = await call_tool(by_name[call["name"]], call["args"])
                calls += 1
            msgs.append(ToolMessage(content=result, tool_call_id=call["id"] or call["name"]))
    return msgs, calls


def sanitize_matches(
    report: MatchReport, job: JobAnalysis, resume: MasterResume
) -> list[RequirementMatch]:
    """Keep only evidence ids that exist; a 'matched'/'partial' with no real evidence -> missing.

    Every must-have the model forgot to label is added as missing, so nothing slips through.
    """
    known = bullet_index(resume)
    out: list[RequirementMatch] = []
    for m in report.matches:
        ids = [i for i in m.evidence_ids if i in known]
        status = m.status if ids else "missing"
        out.append(m.model_copy(update={"evidence_ids": ids, "status": status}))
    labelled = {m.requirement.strip().lower() for m in out}
    for req in job.must_have:
        if req.strip().lower() not in labelled:
            out.append(
                RequirementMatch(
                    requirement=req, priority="must", status="missing", evidence_ids=[]
                )
            )
    return out


async def match_requirements(state: AgentState, deps: AgentDeps) -> AgentState:
    job = state["job"]
    assert job is not None
    resume = state["resume"]
    system = load_prompt("match_requirements.v1")
    msgs = messages(system, f"{job_block(state['job_text'])}\n\n{requirements_prompt(job)}")

    msgs, calls = await run_tool_loop(
        deps, make_resume_tools(resume), msgs, deps.settings.max_tool_calls
    )
    msgs.append(HumanMessage(content="Now give the final label for every requirement."))
    report = await structured_call(deps, "writer", MatchReport, msgs)

    matches = sanitize_matches(report, job, resume)
    missing = sum(1 for m in matches if m.status == "missing")
    event = (
        f"match_requirements: {len(matches)} requirements, {missing} missing, {calls} tool calls"
    )
    return {"matches": matches, "events": [event]}


# ==============================================================================================
# clarify_gaps: human-in-the-loop. If a must-have has no evidence, pause with interrupt().
# - No missing must-haves -> pass through without interrupting.
# - Otherwise ask one batched payload of at most 5 questions (job's order = importance).
# - On resume: `yes` + evidence -> a ConfirmedFact ("uc-N") that the writer may cite and the
#   requirement becomes matched; `no` / `skip` -> the requirement is recorded as declined, so the
#   agent is never pushed to claim it.
#
# LangGraph re-runs this node from the top when resumed, so everything before interrupt() must be
# deterministic (it is: questions come from a template, not the LLM).
# ==============================================================================================

MAX_QUESTIONS = 5


def build_questions(matches: list[RequirementMatch]) -> list[ClarifyQuestion]:
    missing = [m for m in matches if m.priority == "must" and m.status == "missing"]
    return [
        ClarifyQuestion(
            id=f"q{i}",
            requirement=m.requirement,
            question=(
                f"The job requires: {m.requirement}. Your resume shows no evidence of it. "
                "Do you have this experience? If yes, add one line of evidence "
                "(where and how you used it)."
            ),
        )
        for i, m in enumerate(missing[:MAX_QUESTIONS], 1)
    ]


def parse_answers(raw: Any, questions: list[ClarifyQuestion]) -> list[ClarifyAnswer]:
    """Validate the resume payload. The API already checks this; this guards direct callers."""
    answers = [ClarifyAnswer.model_validate(a) for a in (raw or [])]
    by_id = {a.question_id: a for a in answers}
    for q in questions:
        a = by_id.get(q.id)
        if a is None:
            raise NodeError(f"no answer for question {q.id}")
        if a.answer == "yes" and not (a.evidence or "").strip():
            raise NodeError(f"answer 'yes' to {q.id} needs one line of evidence")
    return [by_id[q.id] for q in questions]


def apply_answers(
    questions: list[ClarifyQuestion],
    answers: list[ClarifyAnswer],
    matches: list[RequirementMatch],
    confirmed: list[ConfirmedFact],
) -> tuple[list[RequirementMatch], list[ConfirmedFact], list[str]]:
    """Turn answers into confirmed facts / declined requirements and update the matches."""
    facts = list(confirmed)
    declined: list[str] = []
    fact_for: dict[str, str] = {}
    for q, a in zip(questions, answers, strict=True):
        if a.answer == "yes":
            fact = ConfirmedFact(
                id=f"uc-{len(facts) + 1}",
                requirement=q.requirement,
                text=(a.evidence or "").strip(),
            )
            facts.append(fact)
            fact_for[q.requirement] = fact.id
        else:
            declined.append(q.requirement)
    updated = [
        m.model_copy(update={"status": "matched", "evidence_ids": [fact_for[m.requirement]]})
        if m.requirement in fact_for
        else m
        for m in matches
    ]
    return updated, facts, declined


async def clarify_gaps(state: AgentState, deps: AgentDeps) -> AgentState:
    matches = state.get("matches", [])
    questions = build_questions(matches)
    if not questions:
        return {"events": ["clarify_gaps: nothing to ask"]}

    raw = interrupt({"questions": [q.model_dump() for q in questions]})
    answers = parse_answers(raw, questions)
    matches, facts, declined = apply_answers(
        questions, answers, matches, state.get("confirmed", [])
    )
    yes = sum(1 for a in answers if a.answer == "yes")
    return {
        "matches": matches,
        "confirmed": facts,
        "declined": declined,
        "events": [f"clarify_gaps: {yes} confirmed, {len(declined)} declined"],
    }


# ==============================================================================================
# write_resume: draft a TailoredResume where every bullet cites its sources.
# The writer sees each resume item with its id (and any user-confirmed facts). It returns a
# ResumeDraft; role/project headers are then copied verbatim from the master resume by code.
# On a revision the critic's feedback is included.
# ==============================================================================================


def _line(bullet_id: str, text: str) -> str:
    return f"  [{bullet_id}] {text}"


def sources_block(resume: MasterResume, confirmed: list[ConfirmedFact]) -> str:
    """The only facts the writer may use, each with the id it must cite."""
    parts = ["SOURCES", "Summary:", _line("summary", resume.summary)]
    for i, exp in enumerate(resume.experience):
        parts.append(f"Experience index {i}: {exp.title} at {exp.company} ({exp.dates})")
        parts += [_line(b.id, b.text) for b in exp.bullets]
    for i, proj in enumerate(resume.projects):
        parts.append(f"Project index {i}: {proj.name} [{', '.join(proj.tech)}]")
        parts += [_line(b.id, b.text) for b in proj.bullets]
    parts.append("Skills:")
    parts += [
        _line(skills_bullet_id(category), f"{category}: {', '.join(items)}")
        for category, items in resume.skills.items()
    ]
    if resume.achievements:
        parts.append("Achievements:")
        parts += [_line(b.id, b.text) for b in resume.achievements]
    if confirmed:
        parts.append("Facts the candidate confirmed for this job:")
        parts += [_line(f.id, f"{f.requirement}: {f.text}") for f in confirmed]
    return "\n".join(parts)


def job_brief(
    job: JobAnalysis, matches: list[RequirementMatch], company: CompanyContext | None = None
) -> str:
    lines = [
        f"Target role: {job.title}" + (f" at {job.company}" if job.company else ""),
        f"Seniority: {job.seniority}",
        f"ATS keywords: {', '.join(job.keywords)}",
        "REQUIREMENTS (priority, requirement, status, source ids that prove it):",
    ]
    ordered = sorted(matches, key=lambda m: (m.priority != "must", m.status == "missing"))
    for m in ordered:
        proof = ", ".join(m.evidence_ids) if m.status != "missing" else "none: do not claim it"
        lines.append(f"- [{m.priority}] {m.requirement} | {m.status} | {proof}")
    if company is not None:
        lines.append(
            "Company context (for framing only, never evidence of the candidate's skills): "
            f"{company.summary} Known tech: {', '.join(company.tech_hints) or 'unknown'}"
        )
    return "\n".join(lines)


def feedback_block(critiques: list[Critique]) -> str:
    if not critiques:
        return ""
    last = critiques[-1]
    items = list(last.feedback)
    items += [
        f"Rejected bullet (fix or drop): {r.text} -- {r.reason}" for r in last.rejected_claims
    ]
    return "Feedback on your previous draft:\n" + "\n".join(f"- {i}" for i in items)


async def write_resume(state: AgentState, deps: AgentDeps) -> AgentState:
    job = state["job"]
    assert job is not None
    resume = state["resume"]
    human = "\n\n".join(
        part
        for part in (
            job_brief(job, state.get("matches", []), state.get("company")),
            sources_block(resume, state.get("confirmed", [])),
            feedback_block(state.get("critiques", [])),
            job_block(state["job_text"]),
        )
        if part
    )
    draft = await structured_call(
        deps, "writer", ResumeDraft, messages(load_prompt("write_resume.v2"), human)
    )
    tailored = draft.to_tailored(resume)
    revision = state.get("revision", 0) + 1
    return {
        "draft": tailored,
        "revision": revision,
        "events": [f"write_resume: draft v{revision}"],
    }


# ==============================================================================================
# critique: deterministic guardrails first (free), then an LLM judge on what survived.
#   - grounding: every bullet's source ids exist; its numbers and tech terms are in its sources
#   - ATS coverage of the job keywords the candidate can actually claim
#   - length estimate vs the one-page budget
# route_after_critique sends the draft back to write_resume until it passes or hits the cap.
# ==============================================================================================


def judge_prompt(
    bullets: list[TailoredBullet], ctx: GroundingContext, summary: TailoredBullet | None = None
) -> str:
    """Each bullet with its cited sources. The summary sums up the whole resume, so it is shown
    with every source."""
    items = []
    for n, b in enumerate(bullets):
        ids = list(ctx.sources) if b is summary else b.source_ids
        sources = "\n".join(f"    [{i}] {ctx.sources[i]}" for i in ids)
        items.append(f"[{n}] BULLET: {b.text}\n  SOURCES:\n{sources}")
    return "\n\n".join(items)


async def judge_claims(
    bullets: list[TailoredBullet],
    ctx: GroundingContext,
    deps: AgentDeps,
    summary: TailoredBullet | None = None,
) -> list[RejectedClaim]:
    """The critic LLM flags exaggerations the deterministic checks cannot see."""
    if not bullets:
        return []
    report = await structured_call(
        deps,
        "critic",
        JudgeReport,
        messages(load_prompt("judge_claims.v2"), judge_prompt(bullets, ctx, summary)),
    )
    return [
        RejectedClaim(text=bullets[v.index].text, reason=f"judge: {v.reason}")
        for v in report.verdicts
        if v.verdict == "unsupported" and 0 <= v.index < len(bullets)
    ]


def critique_feedback(
    missing: list[str],
    rejected: list[RejectedClaim],
    est_lines: int,
    coverage_ok: bool,
    uncovered: list[RequirementMatch],
) -> list[str]:
    feedback = [
        f"The job asks for '{m.requirement}' and the candidate has proof "
        f"({', '.join(m.evidence_ids)}) but no bullet cites it: add or keep a bullet built from "
        "that source, framed for this job."
        for m in uncovered
    ]
    if not coverage_ok:
        feedback.append(
            "Work these job keywords in where a source supports them: " + ", ".join(missing)
        )
    if est_lines > LINE_BUDGET:
        feedback.append(
            f"Too long by about {est_lines - LINE_BUDGET} lines: cut the least relevant bullets."
        )
    if rejected:
        feedback.append("Remove or rewrite the rejected bullets using only their sources.")
    return feedback


def is_better(new: Critique, old: Critique | None) -> bool:
    """Fewer rejected claims, then fewer uncovered requirements, then fewer style issues, then
    higher ATS coverage, then shorter."""
    if old is None:
        return True
    key_new = (
        len(new.rejected_claims),
        len(new.uncovered_requirements),
        len(new.style_issues),
        -new.ats_coverage,
        new.est_lines,
    )
    key_old = (
        len(old.rejected_claims),
        len(old.uncovered_requirements),
        len(old.style_issues),
        -old.ats_coverage,
        old.est_lines,
    )
    return key_new < key_old


async def critique(state: AgentState, deps: AgentDeps) -> AgentState:
    draft = state["draft"]
    job = state["job"]
    assert draft is not None and job is not None
    resume = state["resume"]
    ctx = GroundingContext.build(resume, state.get("confirmed", []), job.keywords)

    rejected = check_grounding(draft, ctx)
    bad = {r.text for r in rejected}
    survivors = [b for b in all_bullets(draft) if b.text not in bad]
    rejected += await judge_claims(survivors, ctx, deps, summary=draft.summary)

    claimable = claimable_keywords(job.keywords, ctx, state.get("declined", []))
    coverage, missing = ats_coverage(draft, claimable)
    est_lines = estimate_lines(draft, resume)
    coverage_ok = coverage >= deps.settings.ats_threshold
    uncovered = uncovered_requirements(draft, state.get("matches", []))
    style = copied_phrases(draft, [m.requirement for m in state.get("matches", [])])
    result = Critique(
        passed=coverage_ok
        and not rejected
        and not uncovered
        and not style
        and est_lines <= LINE_BUDGET,
        ats_coverage=coverage,
        missing_keywords=missing,
        rejected_claims=rejected,
        est_lines=est_lines,
        feedback=critique_feedback(missing, rejected, est_lines, coverage_ok, uncovered)
        + [f"Rewrite: {p}. Say what the candidate did, in your own 2-6 words." for p in style],
        uncovered_requirements=[m.requirement for m in uncovered],
        style_issues=style,
    )
    update: AgentState = {
        "critiques": [result],
        "events": [
            f"critique: v{state.get('revision', 0)} passed={result.passed} "
            f"ats={coverage:.2f} rejected={len(rejected)} uncovered={len(uncovered)} "
            f"lines={est_lines}"
        ],
    }
    if is_better(result, state.get("best_critique")):
        update["best_draft"] = draft
        update["best_critique"] = result
    return update


def route_after_critique(state: AgentState, max_revisions: int) -> str:
    last = state["critiques"][-1]
    if last.passed or state.get("revision", 0) >= max_revisions:
        return "render"
    return "revise"


def final_draft(state: AgentState, ats_threshold: float) -> tuple[TailoredResume, list[str]]:
    """The best draft; if it never passed, its rejected bullets are removed and reported."""
    draft = state.get("best_draft") or state.get("draft")
    if draft is None:
        raise NodeError("no draft to render")
    best = state.get("best_critique")
    if best is None or best.passed:
        return draft, []
    warnings = [
        f"revision cap reached after {state.get('revision', 0)} drafts; rendered the best one"
    ]
    if best.rejected_claims:
        draft = remove_rejected(draft, best.rejected_claims, state["resume"])
        warnings += [
            f"removed unsupported claim: {r.text} ({r.reason})" for r in best.rejected_claims
        ]
    if best.uncovered_requirements:
        warnings.append(
            "no bullet answers these job requirements: " + "; ".join(best.uncovered_requirements)
        )
    if best.ats_coverage < ats_threshold:
        warnings.append(f"ATS keyword coverage is {best.ats_coverage:.0%}")
    return draft, warnings


# ==============================================================================================
# render_pdf: fill the LaTeX template, compile with Tectonic, fit to one page, store outputs.
# Stores resume.pdf, resume.tex and report.json through the ArtifactRepository under `<run_id>/`.
# ==============================================================================================


def build_report(
    state: AgentState,
    dropped: list[str],
    warnings: list[str],
    usage: dict[str, Any],
    draft: TailoredResume | None = None,
) -> dict[str, Any]:
    job = state.get("job")
    last = state.get("best_critique")
    return {
        "run_id": state["run_id"],
        "job_title": job.title if job else None,
        "company": job.company if job else None,
        "revisions": state.get("revision", 0),
        "ats_coverage": last.ats_coverage if last else None,
        "missing_keywords": last.missing_keywords if last else [],
        "removed_claims": [r.model_dump() for r in last.rejected_claims] if last else [],
        "est_lines": last.est_lines if last else None,
        "requirements": [m.model_dump() for m in state.get("matches", [])],
        "tailoring": tailoring_map(draft, state.get("matches", [])) if draft else [],
        "drafts": [
            {
                "revision": n,
                "passed": c.passed,
                "ats_coverage": c.ats_coverage,
                "est_lines": c.est_lines,
                "rejected": [r.model_dump() for r in c.rejected_claims],
            }
            for n, c in enumerate(state.get("critiques", []), 1)
        ],
        "dropped_for_length": dropped,
        "usage": usage,
        "warnings": warnings,
    }


async def render_pdf(state: AgentState, deps: AgentDeps) -> AgentState:
    draft, cap_warnings = final_draft(state, deps.settings.ats_threshold)
    job = state.get("job")
    doc = document_from_tailored(draft, state["resume"])
    try:
        # Tectonic is a blocking subprocess: run it off the event loop.
        result = await asyncio.to_thread(render_to_fit, doc, job.keywords if job else [])
    except LatexCompileError as exc:
        raise NodeError(f"LaTeX compile failed: {exc}") from exc

    usage = deps.usage.report(state["run_id"])
    report = build_report(state, result.dropped, cap_warnings + result.warnings, usage, draft)
    run_id = state["run_id"]
    artifacts = {
        "pdf": deps.artifacts.put(f"{run_id}/resume.pdf", result.pdf),
        "tex": deps.artifacts.put(f"{run_id}/resume.tex", result.tex.encode()),
        "report": deps.artifacts.put(
            f"{run_id}/report.json", json.dumps(report, indent=2).encode()
        ),
    }
    return {"artifacts": artifacts, "events": [f"render_pdf: {result.pages} page(s)"]}
