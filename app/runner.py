"""Runs the graph in background asyncio tasks and mirrors progress into the RunRepository.

start() begins a run; resume() continues one paused at clarify_gaps' interrupt() with the user's
answers. Graph state lives in the LangGraph checkpointer (in memory), keyed by thread_id = run_id.
"""

import asyncio
from collections.abc import Coroutine
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from app.graph import NodeFailure
from app.log import get_logger
from app.models import AgentState, RunStatus
from app.repositories.run_repository import RunRepository

log = get_logger("runner")


class Runner:
    def __init__(self, graph: CompiledStateGraph, runs: RunRepository) -> None:
        self.graph = graph
        self.runs = runs
        self._tasks: set[asyncio.Task[None]] = set()  # keep references so tasks aren't GC'd

    # --- public -----------------------------------------------------------------------------

    def start(self, run_id: str, inputs: AgentState) -> asyncio.Task[None]:
        return self._spawn(self._drive(run_id, inputs))

    def resume(self, run_id: str, answers: list[dict[str, Any]]) -> asyncio.Task[None]:
        """Continue a run paused at clarify_gaps' interrupt() with the user's answers."""
        return self._spawn(self._drive(run_id, Command(resume=answers)))

    async def pending_questions(self, run_id: str) -> list[dict[str, Any]]:
        """The questions of the interrupt the run is paused at (read from the checkpoint)."""
        snapshot = await self.graph.aget_state(self.config(run_id))
        for task in snapshot.tasks:
            for intr in task.interrupts:
                questions: list[dict[str, Any]] = intr.value.get("questions", [])
                return questions
        return []

    async def wait_idle(self) -> None:
        """Wait for all background runs (used by tests)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def shutdown(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # --- internals --------------------------------------------------------------------------

    def _spawn(self, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    @staticmethod
    def config(run_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": run_id}}

    async def _drive(self, run_id: str, inputs: AgentState | Command[Any]) -> None:
        await self.runs.update(run_id, status=RunStatus.running, error=None)
        try:
            stream = self.graph.astream(inputs, self.config(run_id), stream_mode="updates")
            async for update in stream:
                for node in update:
                    if not node.startswith("__"):
                        await self.runs.update(run_id, current_node=node)
            await self._finish(run_id)
        except NodeFailure as exc:
            await self.runs.update(
                run_id, status=RunStatus.failed, current_node=exc.node, error=str(exc)
            )
        except Exception as exc:  # anything else is a bug; record it rather than lose the run
            log.exception("run_crashed", run_id=run_id)
            await self.runs.update(run_id, status=RunStatus.failed, error=f"internal error: {exc}")

    async def _finish(self, run_id: str) -> None:
        snapshot = await self.graph.aget_state(self.config(run_id))
        if snapshot.next:  # paused at clarify_gaps' interrupt()
            await self.runs.update(
                run_id, status=RunStatus.awaiting_input, current_node="clarify_gaps"
            )
            log.info("run_awaiting_input", run_id=run_id)
            return
        values = cast(AgentState, snapshot.values)
        job = values.get("job")
        await self.runs.update(
            run_id,
            status=RunStatus.completed,
            job_title=job.title if job else None,
            company=job.company if job else None,
            artifacts=values.get("artifacts", {}),
        )
        log.info("run_completed", run_id=run_id)
