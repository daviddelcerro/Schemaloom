"""Tests for the JSON Lines exporter.

These cover the two guarantees the pipeline relies on: rows round-trip through the
file unchanged, and successive writes for an entity accumulate instead of
overwriting (incremental, streaming-friendly export).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from sdg.exporters.jsonl import JsonlExporter


def _read(path: Path) -> list[dict]:
    """Return the parsed JSON objects, one per line, of a ``.jsonl`` file."""
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def test_writes_rows_and_reads_back_identically(tmp_path: Path) -> None:
    rows = [
        {"id": 1, "name": "Ana", "tags": ["a", "b"]},
        {"id": 2, "name": "Beñat", "tags": []},
    ]

    with JsonlExporter(tmp_path) as exporter:
        exporter.write("person", rows)

    assert _read(tmp_path / "person.jsonl") == rows


def test_creates_output_dir_if_missing(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "does_not_exist_yet"
    assert not target.exists()

    with JsonlExporter(target) as exporter:
        exporter.write("thing", [{"x": 1}])

    assert (target / "thing.jsonl").exists()


def test_incremental_writes_accumulate_and_do_not_overwrite(tmp_path: Path) -> None:
    with JsonlExporter(tmp_path) as exporter:
        exporter.write("event", [{"i": 1}])
        # A second batch for the same entity must append, keeping the first batch.
        exporter.write("event", [{"i": 2}, {"i": 3}])

    assert _read(tmp_path / "event.jsonl") == [{"i": 1}, {"i": 2}, {"i": 3}]


def test_each_entity_gets_its_own_file(tmp_path: Path) -> None:
    with JsonlExporter(tmp_path) as exporter:
        exporter.write("person", [{"id": 1}])
        exporter.write("message", [{"id": 9}])

    assert _read(tmp_path / "person.jsonl") == [{"id": 1}]
    assert _read(tmp_path / "message.jsonl") == [{"id": 9}]


def test_serialises_datetimes_as_isoformat(tmp_path: Path) -> None:
    with JsonlExporter(tmp_path) as exporter:
        exporter.write("event", [{"when": datetime(2024, 1, 2, 9, 30, 0)}])

    assert _read(tmp_path / "event.jsonl") == [{"when": "2024-01-02T09:30:00"}]


def test_empty_batch_writes_nothing(tmp_path: Path) -> None:
    with JsonlExporter(tmp_path) as exporter:
        exporter.write("person", [])

    # An empty batch must not even create the file.
    assert not (tmp_path / "person.jsonl").exists()


def test_close_is_idempotent(tmp_path: Path) -> None:
    exporter = JsonlExporter(tmp_path)
    exporter.write("person", [{"id": 1}])
    exporter.close()
    exporter.close()  # must not raise

    assert _read(tmp_path / "person.jsonl") == [{"id": 1}]
