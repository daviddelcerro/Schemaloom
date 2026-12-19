"""SQL exporter: one table per entity in any SQLAlchemy-supported database.

Plain SQLite files do not come here: :mod:`schemaloom.exporters.sqlite` writes them without
SQLAlchemy.

Column types come from the schema-derived :class:`~schemaloom.schema.types.ColumnType` map, not
inferred per batch, so a run's tables have the schema's shape. Each batch is one committed
multi-row ``INSERT``; nothing beyond the current batch is held in memory.

Committed batches survive a failed run, exactly like the rows a file exporter has already
flushed — the run summary is what says whether the dataset is complete.

``sqlalchemy`` is imported at module level, and this module is imported lazily by the
pipeline, so nothing needs it unless the target is an external database.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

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
from sqlalchemy.exc import SQLAlchemyError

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


class SQLExporter(Exporter):
    """Writes each entity's rows to its own table, a committed INSERT per batch."""

    def __init__(self, types: dict[str, dict[str, ColumnType]], *, url: str) -> None:
        """Create an exporter (no database connection until the first write).

        Args:
            types: Schema-derived ``{entity: {column: ColumnType}}`` map; fixes each
                table's columns and must match the row keys.
            url: SQLAlchemy URL to write to (e.g. ``postgresql+psycopg://...``).

        Raises:
            ValueError: If the URL is not usable or its database driver is not installed.
                The message never repeats the URL, which may carry a password.
        """
        self._types = types
        self._metadata = MetaData()
        self._tables: dict[str, Table] = {}
        try:
            self._engine: Engine = create_engine(url)
        except ModuleNotFoundError as exc:
            raise ValueError(f"the database driver {exc.name!r} is not installed") from None
        except (SQLAlchemyError, ValueError):
            raise ValueError(
                "the database URL is not valid; use a SQLAlchemy URL such as "
                "postgresql+psycopg://user@host/db or sqlite:///dataset.db"
            ) from None

    def table_for(self, entity: str) -> str:
        """Return the table name ``entity`` is written to (whether or not it exists)."""
        return entity

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s table, creating the table on first use."""
        if not rows:
            return
        table = self._ensure_table(entity)
        with self._engine.begin() as connection:
            connection.execute(insert(table), [dict(row) for row in rows])

    def close(self) -> None:
        """Release the connection pool. Safe to call more than once."""
        self._engine.dispose()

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
            table.create(self._engine, checkfirst=True)
            self._tables[entity] = table
        return table
