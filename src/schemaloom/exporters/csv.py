"""CSV exporter: one ``.csv`` file per entity, via :class:`csv.DictWriter`.

Handles open lazily on first write and stay open across batches. The header is written
once from the first row's keys (the schema fixes each entity's fields); a later row with
an unknown key raises, which is the correct loud failure for a schema violation.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import IO, Any, Union

from ._serialization import json_default
from .base import Exporter


def _to_cell(value: Any) -> Any:
    """Return a CSV-safe cell: dates as ISO strings, dict/list as JSON, else as-is."""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=json_default)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


class CsvExporter(Exporter):
    """Writes each entity's rows to its own ``.csv`` file, batch by batch.

    Attributes:
        output_dir: Directory the per-entity files are written into. Created on first
            write if it does not exist.
    """

    def __init__(self, output_dir: Union[str, Path]) -> None:
        """Create an exporter targeting ``output_dir`` (no filesystem side effects yet)."""
        self.output_dir = Path(output_dir)
        self._handles: dict[str, IO[str]] = {}
        self._writers: dict[str, "csv.DictWriter"] = {}

    def path_for(self, entity: str) -> Path:
        """Return the output file path for ``entity`` (whether or not it exists)."""
        return self.output_dir / f"{entity}.csv"

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s file, writing the header on first use.

        An empty batch still creates the file, headerless: an entity whose every row was
        discarded otherwise leaves no file, which a consumer cannot tell apart from an
        entity the schema never declared. The header needs a row to name the columns, so
        an all-empty entity yields an empty file rather than a header-only one.
        """
        if not rows:
            self._touch(entity)
            return
        writer = self._writer_for(entity, rows[0])
        for row in rows:
            writer.writerow({key: _to_cell(value) for key, value in row.items()})
        self._handles[entity].flush()

    def _touch(self, entity: str) -> None:
        """Create the entity's file if nothing has opened it yet, leaving it empty."""
        if entity in self._writers:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path_for(entity).touch()

    def _writer_for(self, entity: str, first_row: dict[str, Any]) -> "csv.DictWriter":
        """Return the entity's writer, opening the file and writing the header once."""
        writer = self._writers.get(entity)
        if writer is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            # newline="" is required by the csv module so it, not the text layer,
            # controls line endings.
            handle = self.path_for(entity).open("w", encoding="utf-8", newline="")
            writer = csv.DictWriter(handle, fieldnames=list(first_row.keys()))
            writer.writeheader()
            self._handles[entity] = handle
            self._writers[entity] = writer
        return writer

    def close(self) -> None:
        """Close every open file handle. Safe to call more than once."""
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
        self._writers.clear()
