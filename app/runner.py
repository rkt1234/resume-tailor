"""Runs the graph in background asyncio tasks, mirrors progress into the RunRepository and
publishes SSE events (progress, critique, needs_input, completed, failed) to the EventRepository.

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
from app.repositories.event_repository import EventRepository
from app.repositories.run_repository import RunRepository

log = get_logger("runner")


class Runner:
    def __init__(
        self, graph: CompiledStateGraph, runs: RunRepository, events: EventRepository
    ) -> None:
        self.graph = graph
        self.runs = runs
        self.events = events
        self._tasks: set[asyncio.Task[None]] = set()  # keep references so tasks aren't GC'd

    # --- public -----------------------------------------------------------------------------

    def start(self, run_id: str, inputs: AgentState) -> asyncio.Task[None]:
        return self._spawn(self._drive(run_id, inputs))

    def resume(self, run_id: str, answers: list[dict[str, Any]]) -> asyncio.Task[None]:
        """Continue a run paused at clarify_gaps' interrupt() with the user's answers."""
        return self._spawn(self._drive(run_id, Command(resume=answers)))

    def retry(self, run_id: str) -> asyncio.Task[None]:
        """Re-run a failed run from its last checkpoint: input None makes LangGraph continue
        with the node that failed; finished nodes are not repeated."""
        self.events.clear(run_id)  # the old "failed" event would end new SSE streams at once
        return self._spawn(self._drive(run_id, None))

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

    async def _drive(self, run_id: str, inputs: AgentState | Command[Any] | None) -> None:
        await self.runs.update(run_id, status=RunStatus.running, error=None)
        try:
            # "tasks" mode yields one chunk when a node starts (has "input") and one when it
            # ends (has "result").
            stream = self.graph.astream(inputs, self.config(run_id), stream_mode="tasks")
            async for task in stream:
                await self._on_task(run_id, task)
            await self._finish(run_id)
        except NodeFailure as exc:
            await self._fail(run_id, str(exc), node=exc.node)
        except Exception as exc:  # anything else is a bug; record it rather than lose the run
            log.exception("run_crashed", run_id=run_id)
            await self._fail(run_id, f"internal error: {exc}")

    async def _on_task(self, run_id: str, task: dict[str, Any]) -> None:
        node: str = task["name"]
        if node.startswith("__"):
            return
        if "input" in task:
            await self.runs.update(run_id, current_node=node)
            self.events.publish(run_id, "progress", node=node, status="started")
            return
        if task.get("error") or task.get("interrupts"):
            return  # failures and interrupts are reported by _drive / _finish
        self.events.publish(run_id, "progress", node=node, status="done")
        result = task.get("result") or {}
        if node == "critique" and result.get("critiques"):
            c = result["critiques"][-1]
            self.events.publish(
                run_id,
                "critique",
                revision=1 + sum(e.type == "critique" for e in self.events.history(run_id)),
                ats_coverage=c.ats_coverage,
                passed=c.passed,
                rejected=len(c.rejected_claims),
                est_lines=c.est_lines,
            )

    async def _fail(self, run_id: str, error: str, node: str | None = None) -> None:
        fields: dict[str, Any] = {"status": RunStatus.failed, "error": error}
        if node:
            fields["current_node"] = node
        await self.runs.update(run_id, **fields)
        self.events.publish(run_id, "failed", error=error)

    async def _finish(self, run_id: str) -> None:
        snapshot = await self.graph.aget_state(self.config(run_id))
        if snapshot.next:  # paused at clarify_gaps' interrupt()
            await self.runs.update(
                run_id, status=RunStatus.awaiting_input, current_node="clarify_gaps"
            )
            questions = await self.pending_questions(run_id)
            self.events.publish(run_id, "needs_input", questions=questions)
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
        self.events.publish(
            run_id, "completed", pdf_url=f"/runs/{run_id}/pdf", tex_url=f"/runs/{run_id}/tex"
        )
        log.info("run_completed", run_id=run_id)
