"""CSV exporter: one ``.csv`` file per entity, written incrementally.

Each entity is streamed to ``<output_dir>/<entity>.csv`` through a
:class:`csv.DictWriter`. File handles are opened lazily on the first
:meth:`CsvExporter.write` for an entity and stay open across batches, so a batch is
appended without rereading or rewriting earlier batches — nothing is buffered beyond
the batch being written.

Header assumption: the header is written once, from the keys of the first row of the
first non-empty batch for an entity. Every row of a given entity is expected to share
the same key set (the schema fixes each entity's fields), so that first row's keys
define the columns for the whole file. A later row carrying an unknown key would raise,
which is the correct loud failure for a schema violation rather than silent data loss.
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
    """Return a CSV-safe cell value.

    Datetimes/dates become ISO 8601 strings (matching the JSON exporters). CSV has no
    representation for nested structures, so ``dict``/``list`` values are serialised to
    a compact JSON string; every other value is written by ``csv`` as-is.
    """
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
        """Create an exporter targeting ``output_dir``.

        The directory is not created until the first row is written, so constructing an
        exporter has no filesystem side effects.

        Args:
            output_dir: Destination directory for the per-entity ``.csv`` files.
        """
        self.output_dir = Path(output_dir)
        self._handles: dict[str, IO[str]] = {}
        self._writers: dict[str, "csv.DictWriter"] = {}

    def path_for(self, entity: str) -> Path:
        """Return the output file path for ``entity`` (whether or not it exists)."""
        return self.output_dir / f"{entity}.csv"

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s file, writing the header on first use."""
        if not rows:
            return
        writer = self._writer_for(entity, rows[0])
        for row in rows:
            writer.writerow({key: _to_cell(value) for key, value in row.items()})
        self._handles[entity].flush()

    def _writer_for(self, entity: str, first_row: dict[str, Any]) -> "csv.DictWriter":
        """Return the entity's writer, opening the file and writing the header once.

        The header columns are taken from ``first_row``'s keys on first use (see the
        module docstring's header assumption) and reused for every later batch.
        """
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
