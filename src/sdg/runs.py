"""Run lifecycle: async jobs, run state, progress events, graceful cancellation.

This module is the single, framework-agnostic home for *running* a generation and
observing it while it runs. It deliberately imports **no web framework** — the FastAPI
layer (:mod:`sdg.interfaces.api`) is a thin adapter over what lives here, and the CLI /
library drive the very same :func:`sdg.pipeline.generate_dataset` synchronously. There is
one execution path; the interfaces differ only in ergonomics.

Design in brief:

- :class:`RunManager` holds runs **in memory, per process**. Persistence across restarts
  is an explicit non-goal (see ``docs/decisions.md``); adding it would be a logged design
  decision, not an ad-hoc change here.
- A run executes as an :mod:`asyncio` task. The pipeline itself is synchronous (it drives
  the async semantic layer with its own :func:`asyncio.run`), so it runs in a worker
  thread via :func:`asyncio.to_thread`; the managing coroutine owns all lifecycle state
  transitions on the event loop.
- Progress is fanned out through a single per-run :class:`_EventBus` that feeds one
  :class:`asyncio.Queue` **per subscriber**. Subscribers never steal each other's events;
  each :meth:`RunManager.subscribe` call gets the full stream from its point of
  subscription, terminated by a final :data:`RunEventType.RUN_COMPLETED` event.
- Cancellation is graceful: it sets a flag the pipeline polls between batches, so the
  in-flight batch finishes and its incremental exports are kept. The run's summary then
  reflects the *partial* (delivered-so-far) counts, not the originally requested totals.

Secrets: nothing here accepts, stores, logs, or echoes a provider API key. The provider
is a plain name (see :class:`RunConfig`); ``litellm`` reads credentials from its standard
environment variables downstream, exactly as for the CLI.
"""

from __future__ import annotations

import asyncio
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Union

from .generators.llm import LLMGenerationConfig
from .pipeline import GenerationSummary, ProgressEvent, generate_dataset

# The pipeline function's shape, so tests (and any alternative driver) can inject a stub
# without importing FastAPI or hitting a real provider.
PipelineRunner = Callable[..., GenerationSummary]


def _now() -> datetime:
    """Return the current UTC time (timezone-aware, for stable serialisation)."""
    return datetime.now(timezone.utc)


class RunStatus(str, Enum):
    """Lifecycle state of a run.

    ``pending`` -> ``running`` -> one of ``completed`` / ``failed`` / ``cancelled``.
    """

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        """Whether no further transition is possible from this state."""
        return self in {RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED}

    @property
    def is_cancellable(self) -> bool:
        """Whether a cancellation request is meaningful in this state."""
        return self in {RunStatus.PENDING, RunStatus.RUNNING}


class RunEventType(str, Enum):
    """The kinds of event a run publishes.

    ``STATUS_CHANGED`` and ``RUN_COMPLETED`` are lifecycle events owned by
    :class:`RunManager`; ``BATCH_PROGRESS``, ``ROW_GENERATED`` and ``ROW_CURATED`` originate
    in the pipeline (see :class:`sdg.pipeline.ProgressEvent`) and are mapped through unchanged.
    ``RUN_COMPLETED`` is always the final event, so a subscriber knows to stop listening.
    """

    STATUS_CHANGED = "status_changed"
    BATCH_PROGRESS = "batch_progress"
    ROW_GENERATED = "row_generated"
    ROW_CURATED = "row_curated"
    RUN_COMPLETED = "run_completed"


@dataclass(frozen=True)
class RunEvent:
    """One progress or lifecycle event for a run.

    Attributes:
        event_type: The event kind.
        timestamp: When the event was produced (UTC).
        payload: JSON-serialisable event details.
    """

    event_type: RunEventType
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
class RunConfig:
    """The knobs a single run maps onto :func:`sdg.pipeline.generate_dataset`.

    This is the shared config surface for the run-lifecycle layer: the API request body
    and any programmatic caller populate the same fields, so behaviour cannot diverge
    between interfaces. It carries **no API key** — provider credentials come from the
    server environment only.

    Attributes:
        seed: Structural-generation seed override; ``None`` keeps the schema's seed.
        row_overrides: Per-entity row-count overrides, applied to the loaded schema.
        provider: LLM provider name passed to ``litellm`` (e.g. ``"ollama"``).
        model: Model name within that provider.
        output_format: Export format identifier (only ``"jsonl"`` today).
        batch_size: Rows per generation/curation/export batch.
    """

    seed: Optional[int] = None
    row_overrides: dict[str, int] = field(default_factory=dict)
    provider: str = "ollama"
    model: str = "llama3"
    output_format: str = "jsonl"
    batch_size: int = 50


@dataclass
class Run:
    """The state of one generation run.

    Attributes:
        id: Opaque run identifier (a UUID hex string).
        status: Current lifecycle state.
        schema_path: Path the run generates from (an inline schema is materialised to a
            temp file by the API before the run is started).
        config: The run's configuration.
        created_at: When the run was registered.
        started_at: When execution began (``None`` until running).
        finished_at: When execution ended (``None`` until terminal).
        output_dir: Directory the run's exports are written to (``None`` until running).
        summary: The pipeline's own :class:`~sdg.pipeline.GenerationSummary`, reused
            verbatim — never a reinvented report. On cancellation it holds the partial
            (delivered-so-far) counts.
        error: The failure message when ``status`` is ``failed``; otherwise ``None``.
    """

    id: str
    status: RunStatus
    schema_path: str
    config: RunConfig
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    output_dir: Optional[Path] = None
    summary: Optional[GenerationSummary] = None
    error: Optional[str] = None


class _EventBus:
    """Fans one run's events out to every subscriber, without cross-talk.

    A single bus per run feeds an independent :class:`asyncio.Queue` per subscriber, so
    concurrent subscribers each receive the full stream. All queue mutation happens on the
    owning event loop; :meth:`publish_threadsafe` bridges from the pipeline worker thread.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the bus to the event loop its queues live on."""
        self._loop = loop
        self._subscribers: set[asyncio.Queue[RunEvent]] = set()

    def subscribe(self) -> asyncio.Queue[RunEvent]:
        """Register and return a fresh per-subscriber queue."""
        queue: asyncio.Queue[RunEvent] = asyncio.Queue()
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[RunEvent]) -> None:
        """Drop a subscriber's queue (idempotent)."""
        self._subscribers.discard(queue)

    def publish(self, event: RunEvent) -> None:
        """Deliver ``event`` to every current subscriber. Must run on the owning loop."""
        for queue in list(self._subscribers):
            queue.put_nowait(event)

    def publish_threadsafe(self, event: RunEvent) -> None:
        """Deliver ``event`` from any thread by scheduling it onto the owning loop."""
        self._loop.call_soon_threadsafe(self.publish, event)


class RunManager:
    """In-memory registry and scheduler for runs.

    Cross-restart persistence is an **explicit non-goal**: runs live only in this
    process's memory. If durable runs are ever needed that is a logged design decision, not
    an ad-hoc addition here.

    The pipeline function is injected (defaulting to the real one) so tests can drive the
    full lifecycle with a stub — no network, no provider, no FastAPI.
    """

    def __init__(
        self,
        *,
        pipeline_runner: PipelineRunner = generate_dataset,
        output_root: Union[str, Path, None] = None,
    ) -> None:
        """Create an empty manager.

        Args:
            pipeline_runner: The callable each run executes. Defaults to
                :func:`sdg.pipeline.generate_dataset`; tests inject a stub of the same
                shape.
            output_root: Base directory under which each run gets its own ``<run_id>``
                output subdirectory. Defaults to a ``sdg-runs`` folder in the system temp
                directory.
        """
        self._pipeline_runner = pipeline_runner
        self._output_root = (
            Path(output_root)
            if output_root is not None
            else Path(tempfile.gettempdir()) / "sdg-runs"
        )
        self._runs: dict[str, Run] = {}
        self._buses: dict[str, _EventBus] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}

    # -- registry ---------------------------------------------------------

    def get(self, run_id: str) -> Optional[Run]:
        """Return the run with ``run_id``, or ``None`` if unknown."""
        return self._runs.get(run_id)

    def list(self) -> list[Run]:
        """Return every run, oldest first (insertion order)."""
        return list(self._runs.values())

    # -- lifecycle --------------------------------------------------------

    def start(self, schema_path: Union[str, Path], config: RunConfig) -> Run:
        """Register a pending run and schedule its execution, returning immediately.

        Must be called from within a running event loop (the async interfaces satisfy
        this). The returned run is ``pending``; it transitions to ``running`` as soon as
        its task starts.

        Args:
            schema_path: Path to the schema file the run generates from.
            config: The run configuration.

        Returns:
            The freshly created :class:`Run`.
        """
        loop = asyncio.get_running_loop()
        run_id = uuid.uuid4().hex
        run = Run(
            id=run_id,
            status=RunStatus.PENDING,
            schema_path=str(schema_path),
            config=config,
            created_at=_now(),
        )
        self._runs[run_id] = run
        self._buses[run_id] = _EventBus(loop)
        self._cancels[run_id] = threading.Event()
        self._tasks[run_id] = loop.create_task(self._execute(run))
        return run

    def cancel(self, run_id: str) -> bool:
        """Request graceful cancellation of a run.

        Sets a flag the pipeline polls between batches; the in-flight batch finishes and
        already-written exports are kept, after which the run settles to ``cancelled`` with
        a partial summary. Returns ``False`` (with no side effect) if the run is unknown or
        no longer in a cancellable state.

        Args:
            run_id: The run to cancel.

        Returns:
            ``True`` if cancellation was accepted, ``False`` otherwise.
        """
        run = self._runs.get(run_id)
        if run is None or not run.status.is_cancellable:
            return False
        self._cancels[run_id].set()
        return True

    async def subscribe(self, run_id: str) -> AsyncIterator[RunEvent]:
        """Yield a run's events from the point of subscription until it terminates.

        Each call gets its own queue, so multiple concurrent subscribers receive the full
        stream independently. The stream ends after the terminal
        :data:`RunEventType.RUN_COMPLETED` event. A run that is already terminal (or whose
        bus is gone) yields a single synthetic ``RUN_COMPLETED`` event so a late subscriber
        still learns the outcome instead of hanging.

        Args:
            run_id: The run to observe.

        Yields:
            :class:`RunEvent` objects in order.
        """
        run = self._runs.get(run_id)
        if run is None:
            return
        bus = self._buses.get(run_id)
        if bus is None:
            yield self._completed_event(run)
            return

        queue = bus.subscribe()
        try:
            # Register the queue first, then check terminality: this closes the race where
            # the run finishes between the check and the registration. If it is already
            # terminal we may have missed the real terminal event, so emit a synthetic one.
            if run.status.is_terminal:
                yield self._completed_event(run)
                return
            while True:
                event = await queue.get()
                yield event
                if event.event_type is RunEventType.RUN_COMPLETED:
                    break
        finally:
            bus.unsubscribe(queue)

    # -- execution --------------------------------------------------------

    async def _execute(self, run: Run) -> None:
        """Run the pipeline in a worker thread, publishing lifecycle + progress events."""
        bus = self._buses[run.id]
        cancel_event = self._cancels[run.id]
        run.output_dir = self._output_root / run.id
        run.status = RunStatus.RUNNING
        run.started_at = _now()
        bus.publish(self._status_event(run))

        def emit(event: ProgressEvent) -> None:
            # Called from the pipeline's worker thread; bridge onto the loop the queues
            # live on. Timestamped here so the event carries its emission time.
            bus.publish_threadsafe(
                RunEvent(RunEventType(event.event_type), _now(), event.payload)
            )

        try:
            summary = await asyncio.to_thread(
                self._pipeline_runner,
                run.schema_path,
                run.output_dir,
                seed=run.config.seed,
                row_overrides=run.config.row_overrides,
                provider_config=LLMGenerationConfig(
                    provider=run.config.provider, model=run.config.model
                ),
                batch_size=run.config.batch_size,
                output_format=run.config.output_format,
                progress=emit,
                cancel_check=cancel_event.is_set,
            )
            run.summary = summary
            run.status = (
                RunStatus.CANCELLED if cancel_event.is_set() else RunStatus.COMPLETED
            )
        except Exception as exc:  # noqa: BLE001 - lifecycle boundary: record, never crash
            run.status = RunStatus.FAILED
            run.error = str(exc)
        finally:
            run.finished_at = _now()
            bus.publish(self._status_event(run))
            bus.publish(self._completed_event(run))

    # -- event construction ----------------------------------------------

    def _status_event(self, run: Run) -> RunEvent:
        """Build a ``status_changed`` event for a run's current status."""
        return RunEvent(
            RunEventType.STATUS_CHANGED,
            _now(),
            {"run_id": run.id, "status": run.status.value},
        )

    def _completed_event(self, run: Run) -> RunEvent:
        """Build the terminal ``run_completed`` event carrying the final outcome."""
        return RunEvent(
            RunEventType.RUN_COMPLETED,
            _now(),
            {
                "run_id": run.id,
                "status": run.status.value,
                "summary": summary_to_dict(run.summary),
                "error": run.error,
            },
        )


def summary_to_dict(summary: Optional[GenerationSummary]) -> Optional[dict[str, Any]]:
    """Return a JSON-serialisable view of a :class:`GenerationSummary`.

    Reuses the summary's own fields and computed properties rather than recomputing any
    metric. Returns ``None`` when there is no summary yet (run not finished).

    Args:
        summary: The run summary, or ``None``.

    Returns:
        A plain dict mirroring the summary, or ``None``.
    """
    if summary is None:
        return None
    return {
        "output_dir": str(summary.output_dir),
        "rows_requested": summary.rows_requested,
        "rows_delivered": summary.rows_per_entity,
        "total_rows": summary.total_rows,
        "total_requested": summary.total_requested,
        "failure_count": summary.failure_count,
        "discard_count": summary.discard_count,
        "discards_by_check": summary.discards_by_check(),
        "diversity": [
            {
                "entity": metric.entity,
                "field": metric.field,
                "mean_similarity": metric.mean_similarity,
                "median_similarity": metric.median_similarity,
                "count": metric.count,
                "low_diversity": metric.low_diversity,
            }
            for metric in summary.diversity
        ],
        "consistency_first_attempt_failure_rate": (
            summary.consistency_first_attempt_failure_rate
        ),
    }


def run_to_dict(run: Run) -> dict[str, Any]:
    """Return a JSON-serialisable view of a :class:`Run` for the API layer.

    Args:
        run: The run to serialise.

    Returns:
        A plain dict describing the run, its config, and (when present) its summary.
    """
    return {
        "id": run.id,
        "status": run.status.value,
        "schema_path": run.schema_path,
        "config": {
            "seed": run.config.seed,
            "rows": run.config.row_overrides,
            "provider": run.config.provider,
            "model": run.config.model,
            "output_format": run.config.output_format,
            "batch_size": run.config.batch_size,
        },
        "created_at": run.created_at.isoformat(),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "output_dir": str(run.output_dir) if run.output_dir else None,
        "summary": summary_to_dict(run.summary),
        "error": run.error,
    }
