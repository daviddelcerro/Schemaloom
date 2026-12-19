"""JSON Lines exporter: one ``.jsonl`` file per entity (one JSON object per line).

Handles open lazily on first write and stay open across batches; nothing beyond the
current batch is buffered.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Union

from ._serialization import json_default
from .base import Exporter


class JsonlExporter(Exporter):
    """Writes each entity's rows to its own ``.jsonl`` file, batch by batch.

    Attributes:
        output_dir: Directory the per-entity files are written into. Created on
            first write if it does not exist.
    """

    def __init__(self, output_dir: Union[str, Path]) -> None:
        """Create an exporter targeting ``output_dir`` (no filesystem side effects yet)."""
        self.output_dir = Path(output_dir)
        self._handles: dict[str, IO[str]] = {}

    def path_for(self, entity: str) -> Path:
        """Return the output file path for ``entity`` (whether or not it exists)."""
        return self.output_dir / f"{entity}.jsonl"

    def _handle_for(self, entity: str) -> IO[str]:
        """Return the open write handle for ``entity``, opening it on first use."""
        handle = self._handles.get(entity)
        if handle is None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            handle = self.path_for(entity).open("w", encoding="utf-8")
            self._handles[entity] = handle
        return handle

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s file, one JSON object per line.

        An empty batch still opens the file. An entity whose every row was discarded
        otherwise leaves no file at all, which reads to a consumer exactly like an entity
        the schema never declared — the run's own failure disappears from its output.
        """
        handle = self._handle_for(entity)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, default=json_default))
            handle.write("\n")
        handle.flush()

    def close(self) -> None:
        """Close every open file handle. Safe to call more than once."""
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()
