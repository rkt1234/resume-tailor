"""Runs the graph in background asyncio tasks and mirrors progress into the `runs` table.

A separate worker queue is out of scope for v1: the Postgres checkpointer already makes runs
resumable. (Phase 4 adds resume-after-interrupt, Phase 6 Redis progress events, Phase 7 retry.)
"""

import asyncio
import uuid
from collections.abc import Coroutine
from typing import Any, cast

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agent.graph import NodeFailure
from app.agent.schemas import AgentState
from app.db.models import ArtifactKind, RunArtifactRow, RunRow, RunStatus
from app.log import get_logger
from app.storage import Storage

log = get_logger("runner")


class Runner:
    def __init__(
        self,
        graph: CompiledStateGraph,
        sessions: async_sessionmaker[AsyncSession],
        storage: Storage,
    ) -> None:
        self.graph = graph
        self.sessions = sessions
        self.storage = storage
        self._tasks: set[asyncio.Task[None]] = set()  # keep references so tasks aren't GC'd

    # --- public -----------------------------------------------------------------------------

    def start(self, run_id: str, inputs: AgentState) -> asyncio.Task[None]:
        return self._spawn(self._drive(run_id, inputs))

    async def wait_idle(self) -> None:
        """Wait for all background runs (used by tests and on shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def shutdown(self) -> None:
        """Cancel in-flight runs. Their last checkpoint is kept, so they can be retried."""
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

    async def _set(self, run_id: str, **values: Any) -> None:
        async with self.sessions() as session:
            await session.execute(
                update(RunRow).where(RunRow.id == uuid.UUID(run_id)).values(**values)
            )
            await session.commit()

    async def _drive(self, run_id: str, inputs: AgentState | None) -> None:
        cfg = self.config(run_id)
        await self._set(run_id, status=RunStatus.running, error=None)
        try:
            async for update_ in self.graph.astream(inputs, cfg, stream_mode="updates"):
                for node in update_:
                    if not node.startswith("__"):
                        await self._set(run_id, current_node=node)
            await self._finish(run_id)
        except NodeFailure as exc:
            await self._set(run_id, status=RunStatus.failed, current_node=exc.node, error=str(exc))
        except Exception as exc:  # anything else is a bug; record it rather than lose the run
            log.exception("run_crashed", run_id=run_id)
            await self._set(run_id, status=RunStatus.failed, error=f"internal error: {exc}")

    async def _finish(self, run_id: str) -> None:
        snapshot = await self.graph.aget_state(self.config(run_id))
        if snapshot.next:  # paused at an interrupt (Phase 4)
            await self._set(run_id, status=RunStatus.awaiting_input)
            return
        values = cast(AgentState, snapshot.values)
        job = values.get("job")
        await self._save_artifacts(run_id, values.get("artifacts", {}))
        await self._set(
            run_id,
            status=RunStatus.completed,
            job_title=job.title if job else None,
            company=job.company if job else None,
        )
        log.info("run_completed", run_id=run_id)

    async def _save_artifacts(self, run_id: str, artifacts: dict[str, str]) -> None:
        async with self.sessions() as session:
            for kind, key in artifacts.items():
                data = self.storage.get(key)
                stmt = insert(RunArtifactRow).values(
                    run_id=uuid.UUID(run_id),
                    kind=ArtifactKind(kind),
                    storage_key=key,
                    bytes=len(data or b""),
                )
                stmt = stmt.on_conflict_do_update(
                    index_elements=["run_id", "kind"],
                    set_={"storage_key": stmt.excluded.storage_key, "bytes": stmt.excluded.bytes},
                )
                await session.execute(stmt)
            await session.commit()
