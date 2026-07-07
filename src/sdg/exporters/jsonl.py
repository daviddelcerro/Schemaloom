"""JSON Lines exporter: one ``.jsonl`` file per entity, written incrementally.

Each entity is streamed to ``<output_dir>/<entity>.jsonl`` as one JSON object per
line. File handles are opened lazily on the first :meth:`JsonlExporter.write` for an
entity and stay open across batches, so appending a batch never rereads or rewrites
what earlier batches produced — nothing is buffered beyond the batch being written.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import IO, Any, Union

from .base import Exporter


def _json_default(value: Any) -> str:
    """Serialise values ``json`` cannot handle natively.

    Datetimes and dates (produced by ``datetime_distribution`` rules) become ISO
    8601 strings; anything else falls back to its ``str`` form so a batch is never
    dropped over an unexpected type.
    """
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


class JsonlExporter(Exporter):
    """Writes each entity's rows to its own ``.jsonl`` file, batch by batch.

    Attributes:
        output_dir: Directory the per-entity files are written into. Created on
            first write if it does not exist.
    """

    def __init__(self, output_dir: Union[str, Path]) -> None:
        """Create an exporter targeting ``output_dir``.

        The directory is not created until the first row is written, so
        constructing an exporter has no filesystem side effects.

        Args:
            output_dir: Destination directory for the per-entity ``.jsonl`` files.
        """
        self.output_dir = Path(output_dir)
        self._handles: dict[str, IO[str]] = {}

    def path_for(self, entity: str) -> Path:
        """Return the output file path for ``entity`` (whether or not it exists)."""
        return self.output_dir / f"{entity}.jsonl"

    def _handle_for(self, entity: str) -> IO[str]:
        """Return the open write handle for ``entity``, opening it on first use.

        The file is opened once in truncating mode; every batch for that entity then
        appends through the same handle, so batches accumulate within a single run.
        """
        handle = self._handles.get(entity)
        if handle is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            handle = self.path_for(entity).open("w", encoding="utf-8")
            self._handles[entity] = handle
        return handle

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s file, one JSON object per line."""
        if not rows:
            return
        handle = self._handle_for(entity)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=_json_default))
            handle.write("\n")
        handle.flush()

    def close(self) -> None:
        """Close every open file handle. Safe to call more than once."""
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
