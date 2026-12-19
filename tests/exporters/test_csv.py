"""Tests for the CSV exporter: header once, batches accumulate, datetimes/nested values encode."""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path

from schemaloom.exporters.csv import CsvExporter


def _read(path: Path) -> tuple[list[str], list[dict]]:
    """Return the header and the parsed rows of a ``.csv`` file."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return reader.fieldnames or [], rows


def test_header_from_first_row_and_incremental_writes(tmp_path: Path) -> None:
    with CsvExporter(tmp_path) as exporter:
        exporter.write("person", [{"id": "1", "name": "Ana"}])
        # A second batch appends and must not re-emit the header.
        exporter.write("person", [{"id": "2", "name": "Beñat"}])

    header, rows = _read(tmp_path / "person.csv")
    assert header == ["id", "name"]
    assert rows == [{"id": "1", "name": "Ana"}, {"id": "2", "name": "Beñat"}]
    # Exactly one header line in the raw file.
    assert (tmp_path / "person.csv").read_text(encoding="utf-8").count("id,name") == 1


def test_datetimes_become_isoformat(tmp_path: Path) -> None:
    with CsvExporter(tmp_path) as exporter:
        exporter.write("event", [{"when": datetime(2024, 1, 2, 9, 30), "day": date(2024, 1, 2)}])

    _, rows = _read(tmp_path / "event.csv")
    assert rows == [{"when": "2024-01-02T09:30:00", "day": "2024-01-02"}]


def test_nested_values_become_json_strings(tmp_path: Path) -> None:
    with CsvExporter(tmp_path) as exporter:
        exporter.write("thing", [{"tags": ["a", "b"], "meta": {"k": 1}}])

    _, rows = _read(tmp_path / "thing.csv")
    assert rows == [{"tags": '["a", "b"]', "meta": '{"k": 1}'}]


def test_each_entity_gets_its_own_file(tmp_path: Path) -> None:
    with CsvExporter(tmp_path) as exporter:
        exporter.write("person", [{"id": "1"}])
        exporter.write("message", [{"id": "9"}])

    assert (tmp_path / "person.csv").exists()
    assert (tmp_path / "message.csv").exists()


def test_empty_batch_still_creates_the_file(tmp_path: Path) -> None:
    """An entity whose every row was discarded must not vanish from the output."""
    with CsvExporter(tmp_path) as exporter:
        exporter.write("person", [])

    assert (tmp_path / "person.csv").exists()
    assert (tmp_path / "person.csv").read_text(encoding="utf-8") == ""


def test_empty_batch_does_not_truncate_rows_already_written(tmp_path: Path) -> None:
    """A later empty batch must not reopen and blank a file that already has rows."""
    with CsvExporter(tmp_path) as exporter:
        exporter.write("person", [{"person_id": "1", "name": "Ada"}])
        exporter.write("person", [])

    assert "Ada" in (tmp_path / "person.csv").read_text(encoding="utf-8")


def test_close_is_idempotent(tmp_path: Path) -> None:
    exporter = CsvExporter(tmp_path)
    exporter.write("person", [{"id": "1"}])
    exporter.close()
    exporter.close()  # must not raise

    _, rows = _read(tmp_path / "person.csv")
    assert rows == [{"id": "1"}]
