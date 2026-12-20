"""research_company: only reached when should_research says so. Gemini calls tavily_search
(at most 2 searches, enforced in code), then summarises into a CompanyContext.

Tavily failures never fail the run: we log a warning and continue without research.
"""

from langchain_core.messages import HumanMessage

from app.agent.deps import AgentDeps
from app.agent.nodes.common import job_block, load_prompt, messages, structured_call
from app.agent.nodes.match_requirements import run_tool_loop
from app.agent.schemas import AgentState, CompanyContext, JobAnalysis
from app.agent.tools import make_tavily_tool
from app.agent.web_search import WebSearchError
from app.log import get_logger

MAX_SEARCHES = 2
log = get_logger("agent")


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
