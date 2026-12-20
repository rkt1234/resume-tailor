"""load_inputs: load the master resume by id; take the pasted job text or fetch it from a URL."""

import httpx
import trafilatura

from app.agent.deps import AgentDeps
from app.agent.nodes.common import NodeError
from app.agent.schemas import AgentState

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


async def fetch_job_text(url: str, deps: AgentDeps) -> str:
    """GET the page (10 s timeout) and pull the main text out with trafilatura."""
    fail = "could not fetch the job posting from that URL; paste the job text instead"
    try:
        async with deps.http() as client:
            resp = await client.get(url)
            resp.raise_for_status()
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
