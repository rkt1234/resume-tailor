"""write_resume: draft a TailoredResume where every bullet cites its sources.

The writer sees each resume item with its id (and any user-confirmed facts). It returns a
ResumeDraft; role/project headers are then copied verbatim from the master resume by code.
On a revision (Phase 5) the critic's feedback is included.
"""

from app.agent.deps import AgentDeps
from app.agent.nodes.common import job_block, load_prompt, messages, structured_call
from app.agent.schemas import (
    AgentState,
    CompanyContext,
    ConfirmedFact,
    Critique,
    JobAnalysis,
    MasterResume,
    RequirementMatch,
    ResumeDraft,
)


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
    parts += [f"  {category}: {', '.join(items)}" for category, items in resume.skills.items()]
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
    claimable = [m.requirement for m in matches if m.status != "missing"]
    lines = [
        f"Target role: {job.title}" + (f" at {job.company}" if job.company else ""),
        f"Seniority: {job.seniority}",
        f"ATS keywords: {', '.join(job.keywords)}",
        f"Requirements the candidate has evidence for: {'; '.join(claimable) or 'none'}",
    ]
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
        deps, "writer", ResumeDraft, messages(load_prompt("write_resume.v1"), human)
    )
    tailored = draft.to_tailored(resume)
    revision = state.get("revision", 0) + 1
    return {
        "draft": tailored,
        "best_draft": tailored,
        "revision": revision,
        "events": [f"write_resume: draft v{revision}"],
    }
