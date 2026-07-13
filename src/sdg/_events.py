"""Shared, framework-agnostic progress plumbing: progress events and an event bus.

Two things live here because more than one long-running job needs them and neither may
depend on the other:

- :class:`ProgressEvent` (plus :data:`ProgressEmitter` and :func:`noop_emitter`) — the
  additive progress signal a *worker* emits. :mod:`sdg.pipeline` (dataset generation) and
  :mod:`sdg.schema_init` (schema drafting) both emit these; neither imports the other.
- :class:`EventBus` — the fan-out a *run manager* wraps around those events, one
  independent queue per subscriber. :mod:`sdg.runs` and :mod:`sdg.init_runs` share it.

Nothing here knows about HTTP, SSE, or any web framework: the bus carries whatever event
object a manager gives it, and the interface layer decides how to serialise it.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar


@dataclass(frozen=True)
class ProgressEvent:
    """A single, framework-agnostic progress signal emitted by a long-running worker.

    Workers report progress additively through an emitter callback *and* their existing
    module logging — neither replaces the other. Consumers (the run-lifecycle layer, and
    through it the API/UI) translate these into their own typed event vocabulary.

    Attributes:
        event_type: The worker's own event-type string (a plain string, not an enum, so a
            worker module never has to import the run-lifecycle layer to emit progress).
        payload: JSON-serialisable details for the event (see each emit site for the exact
            keys per type).
    """

    event_type: str
    payload: dict[str, Any]


# An emitter consumes progress events; the default discards them so the CLI/library paths
# are completely unaffected by a feature only the API/UI uses.
ProgressEmitter = Callable[[ProgressEvent], None]


def noop_emitter(event: ProgressEvent) -> None:
    """Default progress emitter: discards every event."""


EventT = TypeVar("EventT")


class EventBus(Generic[EventT]):
    """Fans one job's events out to every subscriber, without cross-talk.

    A single bus per job feeds an independent :class:`asyncio.Queue` per subscriber, so
    concurrent subscribers each receive the full stream. The bus is agnostic about the
    event type it carries — it never inspects an event — so any manager can reuse it.

    All queue mutation happens on the owning event loop; :meth:`publish_threadsafe` bridges
    from a worker thread (the generation pipeline runs in one; the schema-init loop does
    not, and publishes directly).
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
