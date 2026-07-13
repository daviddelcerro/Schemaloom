"""Init-run lifecycle: async schema-drafting jobs, state, progress events.

The sibling of :mod:`sdg.runs`, for the other long-running job in this project: drafting a
schema from a natural-language description (:func:`sdg.schema_init.draft_schema`). Same
shape, same guarantees, deliberately *not* the same manager — a :class:`~sdg.runs.Run`
carries an output directory, exported files, and per-entity row counts, none of which mean
anything for a schema draft. Forcing both into one type would make every field optional and
every consumer defensive.

Design in brief:

- :class:`InitRunManager` holds init runs **in memory, per process**, exactly as
  :class:`~sdg.runs.RunManager` holds generation runs. Persistence across restarts is the
  same explicit non-goal.
- An init run executes as an :mod:`asyncio` task. Unlike the generation pipeline (which is
  synchronous and needs a worker thread), the drafting loop is already a coroutine whose
  only blocking work is the provider call, so it runs directly on the event loop and
  publishes its events without a thread hop.
- Progress is fanned out through the shared :class:`~sdg._events.EventBus`: one queue per
  subscriber, so concurrent subscribers never steal each other's events. The stream always
  ends with the terminal :data:`InitEventType.INIT_COMPLETED` event.
- Every event is also **retained and replayed** to each new subscriber, so a client that
  subscribes after ``POST /schema/init`` has returned still sees attempt 1 from its start.
  This differs from :class:`~sdg.runs.RunManager` on purpose: a generation run emits an
  unbounded number of row events (retaining them all would be a memory leak), while an init
  run emits at most ``2 * max_attempts + 1`` — small, bounded, and useless if the first one
  is missed, since the loop starts drafting the instant the run is created.
- Exhausting the attempt budget without a valid schema is **not** a failure: the run is
  ``completed`` with ``valid: false`` and carries the last draft plus its errors — mirroring
  how a cancelled generation run still returns its partial summary. ``failed`` is reserved
  for an actual crash (typically the provider raising).

Secrets: nothing here accepts, stores, logs, or echoes a provider API key. The provider is a
plain name; ``litellm`` reads credentials from its standard environment variables downstream.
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

# The drafting function's shape, so tests (and any alternative driver) can inject a stub
# without importing FastAPI or hitting a real provider.
SchemaDrafter = Callable[..., Awaitable[SchemaDraftResult]]


def _now() -> datetime:
    """Return the current UTC time (timezone-aware, for stable serialisation)."""
    return datetime.now(timezone.utc)


class InitRunStatus(str, Enum):
    """Lifecycle state of an init run.

    ``pending`` -> ``running`` -> one of ``completed`` / ``failed`` / ``cancelled``.

    ``completed`` means the loop ran to a conclusion — *including* the conclusion "no valid
    schema within the attempt budget", which is reported as ``valid: false``, not as a
    failure. ``failed`` means the loop itself crashed (e.g. the provider raised).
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

    ``ATTEMPT_STARTED`` and ``ATTEMPT_RESULT`` originate in the drafting loop (see
    :mod:`sdg.schema_init`) and are mapped through unchanged. ``INIT_COMPLETED`` is owned by
    :class:`InitRunManager` and is always the final event, so a subscriber knows to stop
    listening.
    """

    ATTEMPT_STARTED = "attempt_started"
    ATTEMPT_RESULT = "attempt_result"
    INIT_COMPLETED = "init_completed"


@dataclass(frozen=True)
class InitEvent:
    """One progress or lifecycle event for an init run.

    Mirrors :class:`sdg.runs.RunEvent` exactly, so the SSE endpoint frames both streams the
    same way.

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
        result: The loop's own :class:`~sdg.schema_init.SchemaDraftResult`, reused verbatim.
            Present on every ``completed`` run — including one that never reached a valid
            schema, which carries its last draft and that draft's errors.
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
    """In-memory registry and scheduler for schema-drafting runs.

    Cross-restart persistence is an **explicit non-goal**, as it is for
    :class:`~sdg.runs.RunManager`: init runs live only in this process's memory.

    The drafting function is injected (defaulting to the real one) so tests can drive the
    full lifecycle with a stub — no network, no provider, no FastAPI.
    """

    def __init__(self, *, drafter: SchemaDrafter = draft_schema) -> None:
        """Create an empty manager.

        Args:
            drafter: The coroutine each run awaits. Defaults to
                :func:`sdg.schema_init.draft_schema`; tests inject a stub of the same shape.
        """
        self._drafter = drafter
        self._runs: dict[str, InitRun] = {}
        self._buses: dict[str, EventBus[InitEvent]] = {}
        # Every event this run has published, in order, replayed to each new subscriber.
        # Bounded by the attempt budget (see the module docstring).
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

        Must be called from within a running event loop (the async interfaces satisfy
        this). The returned run is ``pending``; it transitions to ``running`` as soon as its
        task starts.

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
        """Yield an init run's **complete** event stream, from its first event.

        Unlike :meth:`sdg.runs.RunManager.subscribe`, this replays what the run has already
        published before following it live: the drafting loop starts the moment the run is
        created, so a subscriber that arrives one HTTP round-trip later would otherwise miss
        the first attempt entirely. Each call gets its own queue, so concurrent subscribers
        receive the full stream independently. The stream always ends after the terminal
        :data:`InitEventType.INIT_COMPLETED` event — including for a run that finished before
        anyone subscribed, which therefore learns the outcome instead of hanging.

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
            # Register the queue *before* snapshotting the history: an event published in
            # between lands in both, and is de-duplicated by identity below. The reverse
            # order would let such an event fall through the gap and be lost.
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
            # The loop runs on this event loop (no worker thread), so a direct publish is
            # correct here — unlike the generation pipeline, which must bridge from a thread.
            self._publish(run.id, InitEvent(InitEventType(event.event_type), _now(), event.payload))

        try:
            run.result = await self._drafter(run.description, run.config, progress=emit)
            # An exhausted budget is still a completed loop: the result carries valid=False
            # plus the last draft and its errors. Only a crash is a failure.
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
            "temperature": run.config.temperature,
            "max_attempts": run.config.max_attempts,
        },
        "created_at": run.created_at.isoformat(),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "result": draft_result_to_dict(run.result),
        "error": run.error,
    }
