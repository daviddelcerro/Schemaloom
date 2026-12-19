"""SQL exporter: one table per entity in any SQLAlchemy-supported database.

Column types come from the schema-derived :class:`~schemaloom.schema.types.ColumnType` map, not
inferred per batch, so a run's tables have the schema's shape. Each batch is one committed
multi-row ``INSERT``; nothing beyond the current batch is held in memory.

Committed batches survive a failed run, exactly like the rows a file exporter has already
flushed — the run summary is what says whether the dataset is complete.

``sqlalchemy`` is imported at module level, and this module is imported lazily by the
pipeline, so nothing pays for it unless this format is selected.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional, Union

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    MetaData,
    Table,
    Text,
    create_engine,
    insert,
)

from ..schema.types import ColumnType, LogicalType
from .base import Exporter

# Logical type -> SQLAlchemy type. STRING is TEXT, not VARCHAR: an unbounded VARCHAR is
# invalid on MySQL, and generated free text has no length the schema can promise.
_SQL_TYPES = {
    LogicalType.STRING: Text,
    LogicalType.INT: BigInteger,
    LogicalType.FLOAT: Float,
    LogicalType.BOOL: Boolean,
    LogicalType.DATETIME: DateTime,
}

_DEFAULT_DB_FILENAME = "dataset.db"


class SQLExporter(Exporter):
    """Writes each entity's rows to its own table, a committed INSERT per batch.

    Attributes:
        output_dir: Directory holding the default SQLite file (created on first write).
        url: The SQLAlchemy URL rows are written to.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        types: dict[str, dict[str, ColumnType]],
        *,
        url: Optional[str] = None,
    ) -> None:
        """Create an exporter (no database connection until the first write).

        Args:
            output_dir: Directory for the default SQLite database file.
            types: Schema-derived ``{entity: {column: ColumnType}}`` map; fixes each
                table's columns and must match the row keys.
            url: SQLAlchemy URL to write to (e.g. ``postgresql+psycopg://...``). Defaults
                to a ``dataset.db`` SQLite file inside ``output_dir``.
        """
        self.output_dir = Path(output_dir)
        self.url = url or self._default_url()
        self._types = types
        self._metadata = MetaData()
        self._engine: Optional[Engine] = None
        self._tables: dict[str, Table] = {}

    def _default_url(self) -> str:
        """Return the SQLite URL for the default database file inside ``output_dir``."""
        return f"sqlite:///{(self.output_dir / _DEFAULT_DB_FILENAME).as_posix()}"

    def table_for(self, entity: str) -> str:
        """Return the table name ``entity`` is written to (whether or not it exists)."""
        return entity

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s table, creating the table on first use."""
        if not rows:
            return
        table = self._ensure_table(entity)
        with self._get_engine().begin() as connection:
            connection.execute(insert(table), [dict(row) for row in rows])

    def close(self) -> None:
        """Release the connection pool. Safe to call more than once."""
        if self._engine is not None:
            self._engine.dispose()
            self._engine = None

    def _get_engine(self) -> Engine:
        """Return the engine, creating it (and the output directory) on first use."""
        if self._engine is None:
            # SQLite does not create missing parent directories for its file.
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self._engine = create_engine(self.url)
        return self._engine

    def _ensure_table(self, entity: str) -> Table:
        """Return the entity's table, issuing ``CREATE TABLE IF NOT EXISTS`` once."""
        table = self._tables.get(entity)
        if table is None:
            columns = self._types.get(entity)
            if columns is None:
                raise ValueError(f"no column types for entity {entity!r}")
            table = Table(
                self.table_for(entity),
                self._metadata,
                *(
                    Column(name, _SQL_TYPES[col.logical], nullable=True)
                    for name, col in columns.items()
                ),
            )
            table.create(self._get_engine(), checkfirst=True)
            self._tables[entity] = table
        return table
