"""Run lifecycle: async jobs, run state, progress events, graceful cancellation.

The single framework-agnostic home for running and observing a generation; the FastAPI
layer is a thin adapter over it, and the CLI/library drive the same
:func:`schemaloom.pipeline.generate_dataset` synchronously.

- :class:`RunManager` holds runs in memory, per process (cross-restart persistence is an
  explicit non-goal; see ``docs/decisions.md``).
- A run executes as an :mod:`asyncio` task; the synchronous pipeline runs in a worker thread
  via :func:`asyncio.to_thread` while the coroutine owns lifecycle transitions.
- Progress fans out through a per-run :class:`~schemaloom._events.EventBus`, one queue per
  subscriber, each stream terminated by a final :data:`RunEventType.RUN_COMPLETED`.
- Cancellation is graceful: a flag the pipeline polls between batches; the summary then
  reflects partial (delivered-so-far) counts.

Secrets: nothing here accepts, stores, logs, or echoes a provider API key.
"""

from __future__ import annotations

import asyncio
import tempfile
import threading
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Union

from ._events import EventBus
from .config import RunConfig
from .pipeline import GenerationSummary, ProgressEvent, generate_dataset

__all__ = [
    "Run",
    "RunConfig",
    "RunEvent",
    "RunEventType",
    "RunManager",
    "RunStatus",
    "run_to_dict",
    "summary_to_dict",
]

# The pipeline function's shape, so tests can inject a stub.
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

    ``STATUS_CHANGED``/``RUN_COMPLETED`` are lifecycle events owned by :class:`RunManager`;
    the rest originate in the pipeline and are mapped through unchanged. ``RUN_COMPLETED`` is
    always the final event.
    """

    STATUS_CHANGED = "status_changed"
    BATCH_PROGRESS = "batch_progress"
    ROW_GENERATED = "row_generated"
    ROW_CURATED = "row_curated"
    CURATION_DEGRADED = "curation_degraded"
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
class Run:
    """The state of one generation run.

    Attributes:
        id: Opaque run identifier (a UUID hex string).
        status: Current lifecycle state.
        schema_path: Path the run generates from (an inline schema is materialised to a
            temp file by the API first).
        config: The run's configuration.
        created_at: When the run was registered.
        started_at: When execution began (``None`` until running).
        finished_at: When execution ended (``None`` until terminal).
        output_dir: Directory the run's exports are written to (``None`` until running).
        summary: The pipeline's :class:`~schemaloom.pipeline.GenerationSummary`; on cancellation it
            holds the partial counts.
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


class RunManager:
    """In-memory registry and scheduler for runs (cross-restart persistence is a non-goal).

    The pipeline function is injected (defaulting to the real one) so tests can drive the
    full lifecycle with a stub.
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
                :func:`schemaloom.pipeline.generate_dataset`; tests inject a stub.
            output_root: Base directory for each run's ``<run_id>`` output subdirectory.
                Defaults to ``schemaloom-runs`` in the system temp directory.
        """
        self._pipeline_runner = pipeline_runner
        self._output_root = (
            Path(output_root)
            if output_root is not None
            else Path(tempfile.gettempdir()) / "schemaloom-runs"
        )
        self._runs: dict[str, Run] = {}
        self._buses: dict[str, EventBus[RunEvent]] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        # Published once, at the very start of a run, so replayed to whoever subscribes later.
        self._notices: dict[str, list[RunEvent]] = {}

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

        Must be called from within a running event loop.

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
        self._buses[run_id] = EventBus(loop)
        self._cancels[run_id] = threading.Event()
        self._notices[run_id] = []
        self._tasks[run_id] = loop.create_task(self._execute(run))
        return run

    def cancel(self, run_id: str) -> bool:
        """Request graceful cancellation of a run.

        Sets a flag the pipeline polls between batches; the run then settles to
        ``cancelled`` with a partial summary. Returns ``False`` if the run is unknown or no
        longer cancellable.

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

        Each call gets its own queue, so concurrent subscribers receive the full stream
        independently. Ends after the terminal :data:`RunEventType.RUN_COMPLETED`; an
        already-terminal run yields a single synthetic one so a late subscriber still learns
        the outcome. The one exception to "from the point of subscription" is a
        :data:`RunEventType.CURATION_DEGRADED` notice, replayed first if already published.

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
        # Copied with no await since subscribing, so a notice is replayed or queued, never both.
        notices = list(self._notices[run_id])
        try:
            # Register the queue before checking terminality, closing the finish-between race;
            # if already terminal we may have missed the real event, so emit a synthetic one.
            if run.status.is_terminal:
                yield self._completed_event(run)
                return
            for notice in notices:
                yield notice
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
        loop = asyncio.get_running_loop()
        run.output_dir = self._output_root / run.id
        run.status = RunStatus.RUNNING
        run.started_at = _now()
        bus.publish(self._status_event(run))

        def emit(event: ProgressEvent) -> None:
            # Called from the pipeline's worker thread; bridge onto the queues' loop.
            run_event = RunEvent(RunEventType(event.event_type), _now(), event.payload)
            if run_event.event_type is RunEventType.CURATION_DEGRADED:
                loop.call_soon_threadsafe(self._publish_notice, run.id, run_event)
            else:
                bus.publish_threadsafe(run_event)

        try:
            summary = await asyncio.to_thread(
                self._pipeline_runner,
                run.schema_path,
                run.output_dir,
                **run.config.to_pipeline_kwargs(),
                progress=emit,
                cancel_check=cancel_event.is_set,
            )
            run.summary = summary
            run.status = RunStatus.CANCELLED if cancel_event.is_set() else RunStatus.COMPLETED
        except Exception as exc:  # noqa: BLE001 - lifecycle boundary: record, never crash
            run.status = RunStatus.FAILED
            run.error = str(exc)
        finally:
            run.finished_at = _now()
            bus.publish(self._status_event(run))
            bus.publish(self._completed_event(run))

    def _publish_notice(self, run_id: str, event: RunEvent) -> None:
        """Retain a notice for replay and deliver it to every current subscriber."""
        self._notices[run_id].append(event)
        self._buses[run_id].publish(event)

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
    """Return a JSON-serialisable view of a :class:`GenerationSummary`, or ``None``.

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
        "skipped_by_condition": summary.skipped_by_condition,
        "similarity_method": summary.similarity_method,
        "plausibility": [
            {
                "entity": finding.entity,
                "rows": list(finding.rows),
                "columns": list(finding.columns),
                "reason": finding.reason,
            }
            for finding in summary.plausibility
        ],
        "diversity": [
            {
                "entity": metric.entity,
                "field": metric.field,
                "mean_similarity": metric.mean_similarity,
                "median_similarity": metric.median_similarity,
                "count": metric.count,
                "low_diversity": metric.low_diversity,
                "repeated_phrases": [
                    {"phrase": phrase.phrase, "values": phrase.values}
                    for phrase in metric.repeated_phrases
                ],
                "recurring_names": [
                    {"name": recurring.name, "values": recurring.values}
                    for recurring in metric.recurring_names
                ],
            }
            for metric in summary.diversity
        ],
        "consistency_first_attempt_failure_rate": (summary.consistency_first_attempt_failure_rate),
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
            "api_base": run.config.api_base,
            "reasoning": run.config.reasoning,
            "output_format": run.config.output_format,
            "output_target": run.config.output_target,
            "batch_size": run.config.batch_size,
            "check_plausibility": run.config.check_plausibility,
        },
        "created_at": run.created_at.isoformat(),
        "started_at": run.started_at.isoformat() if run.started_at else None,
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
        "output_dir": str(run.output_dir) if run.output_dir else None,
        "summary": summary_to_dict(run.summary),
        "error": run.error,
    }
