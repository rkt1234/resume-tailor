"""match_requirements: Gemini calls resume tools until every requirement is labelled.

Loop: the model asks for tool calls -> we run them -> feed results back. The tool budget
(MAX_TOOL_CALLS, default 12 per run) is enforced here in code, not left to the prompt. Then one
structured-output call turns the conversation into a MatchReport.
"""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool

from app.agent.deps import AgentDeps
from app.agent.nodes.common import job_block, load_prompt, messages, structured_call
from app.agent.schemas import (
    AgentState,
    JobAnalysis,
    MasterResume,
    MatchReport,
    RequirementMatch,
    bullet_index,
)
from app.agent.tools import make_resume_tools

BUDGET_EXHAUSTED = "tool budget exhausted: label the remaining requirements with what you have"


def requirements_prompt(job: JobAnalysis) -> str:
    must = "\n".join(f"- [must] {r}" for r in job.must_have)
    nice = "\n".join(f"- [nice] {r}" for r in job.nice_to_have)
    return f"Requirements to match:\n{must}\n{nice}".strip()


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
        ai = await model.ainvoke(msgs)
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
                result = str(await by_name[call["name"]].ainvoke(call["args"]))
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
