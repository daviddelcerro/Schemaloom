"""JSON exporter: one ``.json`` file per entity, each a single JSON array.

Unlike :class:`~sdg.exporters.jsonl.JsonlExporter` (one object per line), this writes a
single valid JSON array per entity at ``<output_dir>/<entity>.json``. The
:class:`~sdg.exporters.base.Exporter` contract forbids holding the whole dataset in
memory, so the array is emitted incrementally: ``[`` is written when the file opens,
each row is preceded by a ``,`` separator except the first, and the closing ``]`` is
written in :meth:`~JsonArrayExporter.close`. A per-entity "wrote a row yet" flag drives
the separator placement.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Union

from ._serialization import json_default
from .base import Exporter


class JsonArrayExporter(Exporter):
    """Writes each entity's rows to its own ``.json`` file as one JSON array.

    Attributes:
        output_dir: Directory the per-entity files are written into. Created on first
            write if it does not exist.
    """

    def __init__(self, output_dir: Union[str, Path]) -> None:
        """Create an exporter targeting ``output_dir``.

        The directory is not created until the first row is written, so constructing an
        exporter has no filesystem side effects.

        Args:
            output_dir: Destination directory for the per-entity ``.json`` files.
        """
        self.output_dir = Path(output_dir)
        self._handles: dict[str, IO[str]] = {}
        # Whether at least one row has been written to each open entity file, so the
        # comma separator is placed before every row except the first.
        self._has_rows: dict[str, bool] = {}

    def path_for(self, entity: str) -> Path:
        """Return the output file path for ``entity`` (whether or not it exists)."""
        return self.output_dir / f"{entity}.json"

    def _handle_for(self, entity: str) -> IO[str]:
        """Return the open write handle for ``entity``, opening it and writing ``[``."""
        handle = self._handles.get(entity)
        if handle is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            handle = self.path_for(entity).open("w", encoding="utf-8")
            handle.write("[\n")
            self._handles[entity] = handle
            self._has_rows[entity] = False
        return handle

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s array, one JSON object each."""
        if not rows:
            return
        handle = self._handle_for(entity)
        for row in rows:
            if self._has_rows[entity]:
                handle.write(",\n")
            handle.write(json.dumps(row, ensure_ascii=False, default=json_default))
            self._has_rows[entity] = True
        handle.flush()

    def close(self) -> None:
        """Close the array on every open file and release the handles.

        An entity file that was opened but never received a row (defensive: lazy-open
        means this should not happen) is still closed into a valid empty array.
        """
        for entity, handle in self._handles.items():
            handle.write("\n]\n")
            handle.close()
        self._handles.clear()
        self._has_rows.clear()
