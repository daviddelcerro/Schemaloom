"""Init-run lifecycle: async schema-drafting jobs, state, progress events.

The sibling of :mod:`schemaloom.runs` for the other long-running job — drafting a schema from a
description (:func:`schemaloom.schema_init.draft_schema`). Deliberately not the same manager: a
:class:`~schemaloom.runs.Run` carries output files and row counts that mean nothing for a draft.

- :class:`InitRunManager` holds init runs in memory, per process (same persistence non-goal).
- The drafting loop is already a coroutine, so it runs directly on the event loop with no
  worker thread.
- Progress fans out through the shared :class:`~schemaloom._events.EventBus`, one queue per
  subscriber, ending with the terminal :data:`InitEventType.INIT_COMPLETED`.
- Every event is also retained and replayed to each new subscriber, since the loop starts
  the instant the run is created and the event count is small and bounded
  (``2 * max_attempts + 1``) — unlike a generation run's unbounded row events.
- Exhausting the attempt budget is not a failure: the run is ``completed`` with
  ``valid: false`` and the last draft plus errors. ``failed`` is reserved for a crash.

Secrets: nothing here accepts, stores, logs, or echoes a provider API key.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, Optional

from ._events import EventBus, ProgressEvent
from .schema_init import SchemaDraftResult, SchemaInitConfig, draft_schema

# The drafting function's shape, so tests can inject a stub.
SchemaDrafter = Callable[..., Awaitable[SchemaDraftResult]]


def _now() -> datetime:
    """Return the current UTC time (timezone-aware, for stable serialisation)."""
    return datetime.now(timezone.utc)


class InitRunStatus(str, Enum):
    """Lifecycle state of an init run.

    ``pending`` -> ``running`` -> one of ``completed`` / ``failed`` / ``cancelled``.
    ``completed`` includes "no valid schema within the budget" (``valid: false``); ``failed``
    means the loop itself crashed.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        """Whether no further transition is possible from this state."""
        return self in {InitRunStatus.COMPLETED, InitRunStatus.FAILED, InitRunStatus.CANCELLED}


class InitEventType(str, Enum):
    """The kinds of event an init run publishes.

    ``ATTEMPT_STARTED``/``ATTEMPT_RESULT`` originate in the drafting loop and map through
    unchanged; ``INIT_COMPLETED`` is owned by :class:`InitRunManager` and is always final.
    """

    ATTEMPT_STARTED = "attempt_started"
    ATTEMPT_RESULT = "attempt_result"
    INIT_COMPLETED = "init_completed"


@dataclass(frozen=True)
class InitEvent:
    """One progress or lifecycle event for an init run (mirrors :class:`schemaloom.runs.RunEvent`).

    Attributes:
        event_type: The event kind.
        timestamp: When the event was produced (UTC).
        payload: JSON-serialisable event details.
    """

    event_type: InitEventType
    timestamp: datetime
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (used by the SSE endpoint)."""
        return {
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat(),
            "payload": self.payload,
        }


@dataclass
class InitRun:
    """The state of one schema-drafting run.

    Attributes:
        id: Opaque run identifier (a UUID hex string).
        status: Current lifecycle state.
        description: The natural-language description being drafted from.
        config: The drafting configuration (provider, model, attempt budget).
        created_at: When the run was registered.
        started_at: When execution began (``None`` until running).
        finished_at: When execution ended (``None`` until terminal).
        result: The loop's :class:`~schemaloom.schema_init.SchemaDraftResult`; present on every
            ``completed`` run, including one that never reached a valid schema.
        error: The crash message when ``status`` is ``failed``; otherwise ``None``.
    """

    id: str
    status: InitRunStatus
    description: str
    config: SchemaInitConfig
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    result: Optional[SchemaDraftResult] = None
    error: Optional[str] = None


class InitRunManager:
    """In-memory registry and scheduler for schema-drafting runs (persistence is a non-goal).

    The drafting function is injected (defaulting to the real one) so tests can drive the
    full lifecycle with a stub.
    """

    def __init__(self, *, drafter: SchemaDrafter = draft_schema) -> None:
        """Create an empty manager.

        Args:
            drafter: The coroutine each run awaits. Defaults to
                :func:`schemaloom.schema_init.draft_schema`; tests inject a stub.
        """
        self._drafter = drafter
        self._runs: dict[str, InitRun] = {}
        self._buses: dict[str, EventBus[InitEvent]] = {}
        # Every event published, in order, replayed to each new subscriber (budget-bounded).
        self._history: dict[str, list[InitEvent]] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    # -- registry ---------------------------------------------------------

    def get(self, init_id: str) -> Optional[InitRun]:
        """Return the init run with ``init_id``, or ``None`` if unknown."""
        return self._runs.get(init_id)

    def list(self) -> list[InitRun]:
        """Return every init run, oldest first (insertion order)."""
        return list(self._runs.values())

    # -- lifecycle --------------------------------------------------------

    def start(self, description: str, config: SchemaInitConfig) -> InitRun:
        """Register a pending init run and schedule it, returning immediately.

        Must be called from within a running event loop.

        Args:
            description: The natural-language description to draft a schema from.
            config: The drafting configuration.

        Returns:
            The freshly created :class:`InitRun`.
        """
        loop = asyncio.get_running_loop()
        init_id = uuid.uuid4().hex
        run = InitRun(
            id=init_id,
            status=InitRunStatus.PENDING,
            description=description,
            config=config,
            created_at=_now(),
        )
        self._runs[init_id] = run
        self._buses[init_id] = EventBus(loop)
        self._history[init_id] = []
        self._tasks[init_id] = loop.create_task(self._execute(run))
        return run

    def _publish(self, run_id: str, event: InitEvent) -> None:
        """Retain an event for replay and deliver it to every current subscriber."""
        self._history[run_id].append(event)
        self._buses[run_id].publish(event)

    async def subscribe(self, init_id: str) -> AsyncIterator[InitEvent]:
        """Yield an init run's complete event stream, from its first event.

        Unlike :meth:`schemaloom.runs.RunManager.subscribe`, this replays already-published events
        before following live, since the loop starts before a subscriber can arrive. Each
        call gets its own queue; the stream always ends after the terminal
        :data:`InitEventType.INIT_COMPLETED`, even for an already-finished run.

        Args:
            init_id: The init run to observe.

        Yields:
            :class:`InitEvent` objects in order, oldest first.
        """
        run = self._runs.get(init_id)
        if run is None:
            return
        bus = self._buses.get(init_id)
        if bus is None:
            yield self._completed_event(run)
            return

        queue = bus.subscribe()
        try:
            # Register the queue before snapshotting history: an event landing in between
            # appears in both and is de-duplicated by identity below (reverse order loses it).
            replayed: set[int] = set()
            for event in list(self._history[init_id]):
                replayed.add(id(event))
                yield event
                if event.event_type is InitEventType.INIT_COMPLETED:
                    return
            while True:
                event = await queue.get()
                if id(event) in replayed:
                    continue  # already delivered from the history snapshot
                yield event
                if event.event_type is InitEventType.INIT_COMPLETED:
                    break
        finally:
            bus.unsubscribe(queue)

    # -- execution --------------------------------------------------------

    async def _execute(self, run: InitRun) -> None:
        """Await the drafting loop, publishing its progress and the terminal event."""
        run.status = InitRunStatus.RUNNING
        run.started_at = _now()

        def emit(event: ProgressEvent) -> None:
            # The loop runs on this event loop, so a direct publish is correct (no thread hop).
            self._publish(run.id, InitEvent(InitEventType(event.event_type), _now(), event.payload))

        try:
            run.result = await self._drafter(run.description, run.config, progress=emit)
            # An exhausted budget is still a completed loop (valid=False); only a crash fails.
            run.status = InitRunStatus.COMPLETED
        except asyncio.CancelledError:
            run.status = InitRunStatus.CANCELLED
            run.finished_at = _now()
            self._publish(run.id, self._completed_event(run))
            raise
        except Exception as exc:  # noqa: BLE001 - lifecycle boundary: record, never crash
            run.status = InitRunStatus.FAILED
            run.error = str(exc)
        finally:
            if run.finished_at is None:
                run.finished_at = _now()
                self._publish(run.id, self._completed_event(run))

    # -- event construction ----------------------------------------------

    def _completed_event(self, run: InitRun) -> InitEvent:
        """Build the terminal ``init_completed`` event carrying the final outcome."""
        result = run.result
        return InitEvent(
            InitEventType.INIT_COMPLETED,
            _now(),
            {
                "status": run.status.value,
                "valid": result.valid if result else False,
                "attempts_used": result.attempts_used if result else 0,
                "schema": result.schema if result else None,
                "errors": result.errors if result else [],
                "error": run.error,
            },
        )


def draft_result_to_dict(result: Optional[SchemaDraftResult]) -> Optional[dict[str, Any]]:
    """Return a JSON-serialisable view of a :class:`SchemaDraftResult`, or ``None``.

    Args:
        result: The drafting result, or ``None`` when the run has not finished.

    Returns:
        A plain dict mirroring the result, or ``None``.
    """
    if result is None:
        return None
    return {
        "valid": result.valid,
        "schema": result.schema,
        "attempts_used": result.attempts_used,
        "errors": result.errors,
    }


def init_run_to_dict(run: InitRun) -> dict[str, Any]:
    """Return a JSON-serialisable view of an :class:`InitRun` for the API layer.

    Args:
        run: The init run to serialise.

    Returns:
        A plain dict describing the run, its config, and (when present) its draft result.
    """
    return {
        "id": run.id,
        "status": run.status.value,
        "description": run.description,
        "config": {
            "provider": run.config.provider,
            "model": run.config.model,
            "api_base": run.config.api_base,
            "temperature": run.config.temperature,
            "max_attempts": run.config.max_attempts,
        },
        "created_at": run.created_at.isoformat(),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "result": draft_result_to_dict(run.result),
        "error": run.error,
    }
