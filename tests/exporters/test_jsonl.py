"""Tests for the JSON Lines exporter: rows round-trip and successive writes accumulate."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from schemaloom.exporters.jsonl import JsonlExporter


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


def test_empty_batch_still_creates_the_file(tmp_path: Path) -> None:
    """An entity whose every row was discarded must not vanish from the output.

    With no file, a consumer cannot tell "this entity produced nothing" from "this
    schema never had that entity", so the run's failure disappears from its own result.
    """
    with JsonlExporter(tmp_path) as exporter:
        exporter.write("person", [])

    assert (tmp_path / "person.jsonl").exists()
    assert (tmp_path / "person.jsonl").read_text(encoding="utf-8") == ""


def test_close_is_idempotent(tmp_path: Path) -> None:
    exporter = JsonlExporter(tmp_path)
    exporter.write("person", [{"id": 1}])
    exporter.close()
    exporter.close()  # must not raise

    assert _read(tmp_path / "person.jsonl") == [{"id": 1}]
