"""Parquet exporter: one ``.parquet`` file per entity, a row group per batch.

The Arrow schema comes from the schema-derived :class:`~schemaloom.schema.types.ColumnType` map,
not inferred from data: a ``ParquetWriter`` fixes its schema up front and every row group
must conform. Each entity's writer opens lazily on first write; each ``write`` appends one
row group, so nothing beyond the current batch is held in memory.

``pyarrow`` is the optional ``parquet`` extra, imported here so it is only required when
this exporter is selected.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Union

import pyarrow as pa
import pyarrow.parquet as pq

from ..schema.types import ColumnType, LogicalType
from .base import Exporter

# Logical type -> Arrow type. DATETIME is a naive microsecond timestamp (the DSL produces
# no tz-aware values). ``enum_classes`` is ignored: a categorical is written as its scalar.
_ARROW_TYPES = {
    LogicalType.STRING: pa.string(),
    LogicalType.INT: pa.int64(),
    LogicalType.FLOAT: pa.float64(),
    LogicalType.BOOL: pa.bool_(),
    LogicalType.DATETIME: pa.timestamp("us"),
}


def _arrow_schema(columns: dict[str, ColumnType]) -> pa.Schema:
    """Build an Arrow schema from a column-type map (fields nullable, to tolerate a None)."""
    return pa.schema(
        [pa.field(name, _ARROW_TYPES[col.logical], nullable=True) for name, col in columns.items()]
    )


class ParquetExporter(Exporter):
    """Writes each entity's rows to its own ``.parquet`` file, a row group per batch.

    Attributes:
        output_dir: Directory the per-entity ``.parquet`` files are written into. Created
            on first write if it does not exist.
    """

    def __init__(
        self, output_dir: Union[str, Path], types: dict[str, dict[str, ColumnType]]
    ) -> None:
        """Create an exporter targeting ``output_dir`` (no filesystem side effects yet).

        Args:
            output_dir: Destination directory for the per-entity ``.parquet`` files.
            types: Schema-derived ``{entity: {column: ColumnType}}`` map; column order
                fixes each Arrow schema and must match the row keys.
        """
        self.output_dir = Path(output_dir)
        self._schemas = {entity: _arrow_schema(cols) for entity, cols in types.items()}
        self._writers: dict[str, pq.ParquetWriter] = {}

    def path_for(self, entity: str) -> Path:
        """Return the output file path for ``entity`` (whether or not it exists)."""
        return self.output_dir / f"{entity}.parquet"

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s file as one row group."""
        if not rows:
            return
        writer = self._writer_for(entity)
        writer.write_table(self._to_table(entity, rows))

    def _writer_for(self, entity: str) -> pq.ParquetWriter:
        """Return the entity's writer, opening the file on first use."""
        writer = self._writers.get(entity)
        if writer is None:
            if entity not in self._schemas:
                raise KeyError(f"no column types were derived for entity {entity!r}")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(self.path_for(entity), self._schemas[entity])
            self._writers[entity] = writer
        return writer

    def _to_table(self, entity: str, rows: Sequence[dict[str, Any]]) -> pa.Table:
        """Build one Arrow table from a batch, column order following the schema.

        Raises:
            ValueError: If a value does not fit its column's type.
        """
        schema = self._schemas[entity]
        arrays = []
        for name, field in zip(schema.names, schema):
            try:
                arrays.append(pa.array([row.get(name) for row in rows], type=field.type))
            except (pa.ArrowTypeError, pa.ArrowInvalid) as exc:
                # Arrow's own message names neither the column nor the remedy.
                raise ValueError(
                    f"entity {entity!r}, column {name!r}: a value does not fit the exported "
                    f"type {field.type} ({exc}). If this is a derived field, declare its "
                    f"dtype in the schema"
                ) from exc
        return pa.Table.from_arrays(arrays, schema=schema)

    def close(self) -> None:
        """Close every open writer (writing each file's footer). Safe to call twice."""
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
