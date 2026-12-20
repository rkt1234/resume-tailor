"""The LangGraph StateGraph.

load_inputs -> analyze_job -(should_research)-> [research_company] -> match_requirements
            -> clarify_gaps (interrupt if a must-have is missing)
            -> write_resume <-> critique (route_after_critique, at most MAX_REVISIONS drafts)
            -> render_pdf
thread_id = run_id, so the checkpointer can pause/resume and retry a run.
"""

import time
from collections.abc import Awaitable, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.deps import AgentDeps
from app.log import get_logger
from app.models import CHECKPOINT_TYPES, AgentState
from app.nodes import (
    analyze_job,
    clarify_gaps,
    critique,
    load_inputs,
    match_requirements,
    render_pdf,
    research_company,
    route_after_critique,
    should_research,
    write_resume,
)
from app.usage import CURRENT_NODE

NodeFn = Callable[[AgentState, AgentDeps], Awaitable[AgentState]]
log = get_logger("agent")


class NodeFailure(RuntimeError):
    """Raised when a node errors; carries the node name for runs.error."""

    def __init__(self, node: str, error: Exception) -> None:
        super().__init__(f"{node}: {error}")
        self.node = node
        self.error = error


def _wrap(name: str, fn: NodeFn, deps: AgentDeps) -> Callable[[AgentState], Awaitable[AgentState]]:
    async def node(state: AgentState) -> AgentState:
        started = time.perf_counter()
        run_id = state.get("run_id")
        token = CURRENT_NODE.set((run_id or "", name))  # lets LLM helpers record usage per node
        try:
            update = await fn(state, deps)
        except GraphBubbleUp:
            raise  # interrupt() and other LangGraph control flow: not a failure
        except Exception as exc:
            ms = round((time.perf_counter() - started) * 1000)
            log.error("node_failed", run_id=run_id, node=name, duration_ms=ms, error=str(exc))
            raise NodeFailure(name, exc) from exc
        finally:
            CURRENT_NODE.reset(token)
        ms = round((time.perf_counter() - started) * 1000)
        log.info("node_done", run_id=run_id, node=name, duration_ms=ms)
        return update

    return node


NODES: list[tuple[str, NodeFn]] = [
    ("load_inputs", load_inputs),
    ("analyze_job", analyze_job),
    ("research_company", research_company),
    ("match_requirements", match_requirements),
    ("clarify_gaps", clarify_gaps),
    ("write_resume", write_resume),
    ("critique", critique),
    ("render_pdf", render_pdf),
]


def build_graph(deps: AgentDeps) -> StateGraph:
    graph = StateGraph(AgentState)
    for name, fn in NODES:
        # mypy cannot infer LangGraph's generic node protocol for a TypedDict state
        graph.add_node(name, _wrap(name, fn, deps))  # type: ignore[call-overload]
    graph.add_edge(START, "load_inputs")
    graph.add_edge("load_inputs", "analyze_job")
    graph.add_conditional_edges(
        "analyze_job",
        should_research,
        {"research": "research_company", "skip": "match_requirements"},
    )
    graph.add_edge("research_company", "match_requirements")
    graph.add_edge("match_requirements", "clarify_gaps")
    graph.add_edge("clarify_gaps", "write_resume")
    graph.add_edge("write_resume", "critique")
    max_revisions = deps.settings.max_revisions
    graph.add_conditional_edges(
        "critique",
        lambda state: route_after_critique(state, max_revisions),
        {"revise": "write_resume", "render": "render_pdf"},
    )
    graph.add_edge("render_pdf", END)
    return graph


def make_serializer() -> JsonPlusSerializer:
    """Checkpoint serializer that may only revive our own schema classes."""
    return JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES)


def compile_graph(deps: AgentDeps, checkpointer: BaseCheckpointSaver) -> CompiledStateGraph:
    return build_graph(deps).compile(checkpointer=checkpointer)
