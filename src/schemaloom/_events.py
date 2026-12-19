"""Shared, framework-agnostic progress plumbing: a progress event and an event bus.

:class:`ProgressEvent` is the additive signal a worker emits (pipeline and schema_init
both do, without importing each other). :class:`EventBus` fans those events out to one
queue per subscriber, for the run managers (runs, init_runs). Nothing here knows about
HTTP or SSE — the interface layer decides how to serialise.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar


@dataclass(frozen=True)
class ProgressEvent:
    """A framework-agnostic progress signal emitted by a long-running worker.

    Attributes:
        event_type: The worker's own event-type string (plain string, not an enum, so a
            worker never imports the run-lifecycle layer to emit progress).
        payload: JSON-serialisable details (see each emit site for the keys per type).
    """

    event_type: str
    payload: dict[str, Any]


# The default emitter discards events, so the CLI/library paths are unaffected.
ProgressEmitter = Callable[[ProgressEvent], None]


def noop_emitter(event: ProgressEvent) -> None:
    """Default progress emitter: discards every event."""


EventT = TypeVar("EventT")


class EventBus(Generic[EventT]):
    """Fans one job's events out to an independent queue per subscriber, without cross-talk.

    The bus never inspects an event, so any manager can reuse it. All queue mutation runs
    on the owning loop; :meth:`publish_threadsafe` bridges from a worker thread.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the bus to the event loop its queues live on."""
        self._loop = loop
        self._subscribers: set[asyncio.Queue[EventT]] = set()

    def subscribe(self) -> asyncio.Queue[EventT]:
        """Register and return a fresh per-subscriber queue."""
        queue: asyncio.Queue[EventT] = asyncio.Queue()
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[EventT]) -> None:
        """Drop a subscriber's queue (idempotent)."""
        self._subscribers.discard(queue)

    def publish(self, event: EventT) -> None:
        """Deliver ``event`` to every current subscriber. Must run on the owning loop."""
        for queue in list(self._subscribers):
            queue.put_nowait(event)

    def publish_threadsafe(self, event: EventT) -> None:
        """Deliver ``event`` from any thread by scheduling it onto the owning loop."""
        self._loop.call_soon_threadsafe(self.publish, event)
