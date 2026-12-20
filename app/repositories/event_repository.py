"""Progress events per run, in memory (the PRD used Redis pub/sub; this replaces it).

Each run keeps its full event history, so an SSE client that connects late (or reconnects)
first replays what it missed, then receives live events through its own asyncio.Queue.
"""

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

TERMINAL = {"completed", "failed"}


@dataclass
class Event:
    type: str  # progress | critique | needs_input | completed | failed
    data: dict[str, Any]


@dataclass
class _Channel:
    history: list[Event] = field(default_factory=list)
    subscribers: set[asyncio.Queue[Event]] = field(default_factory=set)


class EventRepository:
    def __init__(self) -> None:
        self._channels: dict[str, _Channel] = defaultdict(_Channel)

    def publish(self, run_id: str, type: str, **data: Any) -> None:
        event = Event(type, {**data, "ts": datetime.now(UTC).isoformat()})
        channel = self._channels[run_id]
        channel.history.append(event)
        for queue in channel.subscribers:
            queue.put_nowait(event)

    def clear(self, run_id: str) -> None:
        """Forget a run's history (before a retry). Live subscribers stay subscribed."""
        self._channels[run_id].history.clear()

    def history(self, run_id: str) -> list[Event]:
        return list(self._channels[run_id].history)

    async def subscribe(self, run_id: str) -> AsyncIterator[Event]:
        """Replay the history, then yield live events. Stops after completed / failed."""
        channel = self._channels[run_id]
        queue: asyncio.Queue[Event] = asyncio.Queue()
        # No await between these two lines: every event is either in the snapshot or queued.
        channel.subscribers.add(queue)
        replay = list(channel.history)
        try:
            for event in replay:
                yield event
                if event.type in TERMINAL:
                    return
            while True:
                event = await queue.get()
                yield event
                if event.type in TERMINAL:
                    return
        finally:
            channel.subscribers.discard(queue)
