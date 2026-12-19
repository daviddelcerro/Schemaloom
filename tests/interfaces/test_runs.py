"""Tests for the framework-agnostic run lifecycle (:mod:`schemaloom.runs`).

The pipeline is replaced by an in-process :class:`_FakePipeline` that emits real progress
events, honours ``cancel_check``, and returns a genuine summary.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, Callable

from schemaloom.pipeline import (
    EVENT_BATCH_PROGRESS,
    EVENT_CURATION_DEGRADED,
    EVENT_ROW_CURATED,
    GenerationSummary,
    ProgressEvent,
)
from schemaloom.runs import RunConfig, RunEventType, RunManager, RunStatus


def _summary(output_dir: Path, requested: int, delivered: int) -> GenerationSummary:
    """Build a minimal, genuine summary for the fake pipeline to return."""
    return GenerationSummary(
        output_dir=output_dir,
        rows_requested={"e": requested},
        rows_per_entity={"e": delivered},
    )


class _FakePipeline:
    """A stand-in for ``generate_dataset`` with controllable timing and cancellation.

    Processes ``batches`` batches of 3 rows, emitting a row and batch-progress event each
    (sleeping ``per_batch_sleep``). If ``block`` is given, the final return waits on it so a
    test can observe the ``running`` state.
    """

    def __init__(
        self,
        *,
        batches: int = 3,
        per_batch_sleep: float = 0.01,
        block: threading.Event | None = None,
    ) -> None:
        self.batches = batches
        self.per_batch_sleep = per_batch_sleep
        self.block = block
        self.started = threading.Event()
        self.delivered = 0

    def __call__(
        self,
        schema_path: Any,
        output_dir: Any,
        *,
        progress: Callable[[ProgressEvent], None],
        cancel_check: Callable[[], bool],
        **kwargs: Any,
    ) -> GenerationSummary:
        self.started.set()
        requested = 3 * self.batches
        for i in range(self.batches):
            if cancel_check():
                break
            time.sleep(self.per_batch_sleep)
            self.delivered += 3
            progress(
                ProgressEvent(
                    EVENT_ROW_CURATED,
                    {"entity": "e", "row_id": i, "accepted": True, "row": {"i": i}},
                )
            )
            progress(
                ProgressEvent(
                    EVENT_BATCH_PROGRESS,
                    {
                        "entity": "e",
                        "rows_processed": self.delivered,
                        "rows_requested": requested,
                        "accepted": 3,
                        "discarded": 0,
                    },
                )
            )
        if self.block is not None:
            while not self.block.is_set():
                if cancel_check():
                    break
                time.sleep(0.005)
        return _summary(Path(output_dir), requested, self.delivered)


async def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    """Poll ``predicate`` on the event loop until true or ``timeout`` seconds elapse."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition not met within timeout")


# ---------------------------------------------------------------------------
# start / status transitions
# ---------------------------------------------------------------------------


def test_start_transitions_pending_running_completed(tmp_path: Path) -> None:
    release = threading.Event()
    fake = _FakePipeline(batches=1, block=release)

    async def scenario() -> RunStatus:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())
        # Scheduled but not yet executed: still pending.
        assert run.status is RunStatus.PENDING

        await _wait_until(lambda: run.status is RunStatus.RUNNING)
        assert run.status is RunStatus.RUNNING
        assert run.started_at is not None

        release.set()  # let the fake finish
        await _wait_until(lambda: run.status.is_terminal)
        return run.status

    status = asyncio.run(scenario())
    assert status is RunStatus.COMPLETED


def test_completed_run_has_summary_and_finished_at(tmp_path: Path) -> None:
    fake = _FakePipeline(batches=2)

    async def scenario() -> Any:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())
        await _wait_until(lambda: run.status.is_terminal)
        return run

    run = asyncio.run(scenario())
    assert run.status is RunStatus.COMPLETED
    assert run.finished_at is not None
    assert run.summary is not None
    # Full delivery: 2 batches * 3 rows.
    assert run.summary.rows_per_entity == {"e": 6}


# ---------------------------------------------------------------------------
# subscribe: independent, per-subscriber streams
# ---------------------------------------------------------------------------


def test_multiple_subscribers_each_get_full_stream(tmp_path: Path) -> None:
    fake = _FakePipeline(batches=3, per_batch_sleep=0.02)

    async def scenario() -> tuple[list[Any], list[Any]]:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())

        async def collect() -> list[Any]:
            events = []
            async for event in manager.subscribe(run.id):
                events.append(event)
            return events

        return await asyncio.gather(collect(), collect())

    first, second = asyncio.run(scenario())

    # Neither subscriber stole the other's events: both saw the same, full stream.
    assert len(first) == len(second)
    for stream in (first, second):
        assert stream, "subscriber received no events"
        assert stream[-1].event_type is RunEventType.RUN_COMPLETED
        assert any(e.event_type is RunEventType.BATCH_PROGRESS for e in stream)
        assert any(e.event_type is RunEventType.ROW_CURATED for e in stream)


def test_subscribe_to_finished_run_yields_terminal_event(tmp_path: Path) -> None:
    fake = _FakePipeline(batches=1)

    async def scenario() -> list[Any]:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())
        await _wait_until(lambda: run.status.is_terminal)
        # Subscribing after completion must not hang; it yields a synthetic terminal.
        events = []
        async for event in manager.subscribe(run.id):
            events.append(event)
        return events

    events = asyncio.run(scenario())
    assert len(events) == 1
    assert events[0].event_type is RunEventType.RUN_COMPLETED
    assert events[0].payload["status"] == RunStatus.COMPLETED.value


# ---------------------------------------------------------------------------
# cancellation
# ---------------------------------------------------------------------------


def test_cancel_running_run_stops_with_partial_results(tmp_path: Path) -> None:
    # Many slow batches so cancellation lands mid-run, before all are processed.
    fake = _FakePipeline(batches=20, per_batch_sleep=0.02)

    async def scenario() -> Any:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())

        # Wait until some (but not all) batches are done, then cancel.
        await _wait_until(lambda: fake.delivered >= 3)
        assert manager.cancel(run.id) is True

        await _wait_until(lambda: run.status.is_terminal)
        return run

    run = asyncio.run(scenario())
    assert run.status is RunStatus.CANCELLED
    assert run.summary is not None
    delivered = run.summary.rows_per_entity["e"]
    requested = run.summary.rows_requested["e"]
    # Partial results are preserved and are below the requested total.
    assert 0 < delivered < requested


def test_cancel_finished_run_returns_false(tmp_path: Path) -> None:
    fake = _FakePipeline(batches=1)

    async def scenario() -> bool:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())
        await _wait_until(lambda: run.status.is_terminal)
        # No error, just a False: the run is no longer cancellable.
        return manager.cancel(run.id)

    assert asyncio.run(scenario()) is False


def test_cancel_unknown_run_returns_false(tmp_path: Path) -> None:
    async def scenario() -> bool:
        manager = RunManager(pipeline_runner=_FakePipeline(), output_root=tmp_path)
        return manager.cancel("does-not-exist")

    assert asyncio.run(scenario()) is False


# ---------------------------------------------------------------------------
# failure handling
# ---------------------------------------------------------------------------


def test_pipeline_exception_marks_run_failed(tmp_path: Path) -> None:
    def _boom(*args: Any, **kwargs: Any) -> GenerationSummary:
        raise RuntimeError("pipeline exploded")

    async def scenario() -> Any:
        manager = RunManager(pipeline_runner=_boom, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())
        await _wait_until(lambda: run.status.is_terminal)
        return run

    run = asyncio.run(scenario())
    assert run.status is RunStatus.FAILED
    assert run.error is not None
    assert "pipeline exploded" in run.error


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def test_list_and_get_track_runs(tmp_path: Path) -> None:
    fake = _FakePipeline(batches=1)

    async def scenario() -> Any:
        manager = RunManager(pipeline_runner=fake, output_root=tmp_path)
        run_a = manager.start("a.yaml", RunConfig())
        run_b = manager.start("b.yaml", RunConfig())
        await _wait_until(lambda: run_a.status.is_terminal and run_b.status.is_terminal)
        return manager, run_a, run_b

    manager, run_a, run_b = asyncio.run(scenario())
    ids = {r.id for r in manager.list()}
    assert ids == {run_a.id, run_b.id}
    assert manager.get(run_a.id) is run_a
    assert manager.get("missing") is None


# ---------------------------------------------------------------------------
# degraded-curation notice
# ---------------------------------------------------------------------------


def test_a_late_subscriber_still_learns_the_run_is_degraded(tmp_path: Path) -> None:
    """The notice is emitted before any client can subscribe, so it has to be replayed."""
    release = threading.Event()
    fake = _FakePipeline(batches=1, block=release)

    def degraded_pipeline(*args: Any, progress: Any, **kwargs: Any) -> GenerationSummary:
        progress(ProgressEvent(EVENT_CURATION_DEGRADED, {"similarity_method": "lexical"}))
        summary = fake(*args, progress=progress, **kwargs)
        summary.similarity_method = "lexical"
        return summary

    async def scenario() -> list[Any]:
        manager = RunManager(pipeline_runner=degraded_pipeline, output_root=tmp_path)
        run = manager.start("schema.yaml", RunConfig())
        await _wait_until(lambda: fake.delivered > 0)
        await asyncio.sleep(0.05)  # let the already published events reach the (empty) bus
        events = []
        async for event in manager.subscribe(run.id):
            events.append(event)
            release.set()
        return events

    events = asyncio.run(scenario())

    kinds = [event.event_type for event in events]
    assert kinds[0] is RunEventType.CURATION_DEGRADED
    assert kinds.count(RunEventType.CURATION_DEGRADED) == 1
    assert events[-1].payload["summary"]["similarity_method"] == "lexical"
