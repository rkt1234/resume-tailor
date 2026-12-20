"""analyze_job: structured JobAnalysis (title, requirements, keywords, research decision)."""

from app.agent.deps import AgentDeps
from app.agent.nodes.common import job_block, load_prompt, messages, structured_call
from app.agent.schemas import AgentState, JobAnalysis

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
