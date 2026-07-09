"""Tests for the JSON-array exporter.

Cover the guarantees the pipeline relies on: the file is one valid JSON array built
incrementally across batches, datetimes serialise as ISO strings, nested values survive,
close is idempotent, and an opened-but-empty entity still closes into valid JSON.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from sdg.exporters.json_array import JsonArrayExporter


def _read(path: Path) -> list[dict]:
    """Return the parsed JSON array of a ``.json`` file."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_incremental_writes_form_one_valid_array(tmp_path: Path) -> None:
    with JsonArrayExporter(tmp_path) as exporter:
        exporter.write("event", [{"i": 1}])
        # Separate batches must comma-join into a single array, not two arrays.
        exporter.write("event", [{"i": 2}, {"i": 3}])

    assert _read(tmp_path / "event.json") == [{"i": 1}, {"i": 2}, {"i": 3}]


def test_datetimes_become_isoformat(tmp_path: Path) -> None:
    with JsonArrayExporter(tmp_path) as exporter:
        exporter.write("event", [{"when": datetime(2024, 1, 2, 9, 30, 0)}])

    assert _read(tmp_path / "event.json") == [{"when": "2024-01-02T09:30:00"}]


def test_nested_values_survive(tmp_path: Path) -> None:
    rows = [{"tags": ["a", "b"], "meta": {"k": 1}}]
    with JsonArrayExporter(tmp_path) as exporter:
        exporter.write("thing", rows)

    assert _read(tmp_path / "thing.json") == rows


def test_each_entity_gets_its_own_file(tmp_path: Path) -> None:
    with JsonArrayExporter(tmp_path) as exporter:
        exporter.write("person", [{"id": 1}])
        exporter.write("message", [{"id": 9}])

    assert _read(tmp_path / "person.json") == [{"id": 1}]
    assert _read(tmp_path / "message.json") == [{"id": 9}]


def test_empty_batch_writes_nothing(tmp_path: Path) -> None:
    with JsonArrayExporter(tmp_path) as exporter:
        exporter.write("person", [])

    assert not (tmp_path / "person.json").exists()


def test_opened_but_empty_closes_to_valid_empty_array(tmp_path: Path) -> None:
    # Defensive: force a handle open with no rows, then close.
    exporter = JsonArrayExporter(tmp_path)
    exporter._handle_for("person")  # noqa: SLF001 - exercise the defensive close path
    exporter.close()

    assert _read(tmp_path / "person.json") == []


def test_close_is_idempotent(tmp_path: Path) -> None:
    exporter = JsonArrayExporter(tmp_path)
    exporter.write("person", [{"id": 1}])
    exporter.close()
    exporter.close()  # must not raise

    assert _read(tmp_path / "person.json") == [{"id": 1}]
