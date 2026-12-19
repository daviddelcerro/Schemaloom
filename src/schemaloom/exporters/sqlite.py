"""SQLite exporter: one table per entity in a database file, with the standard library only.

It handles ``--format sql`` unless the target is another database, which
:mod:`schemaloom.exporters.sql` serves. Both declare the same column types, derived from the
schema, and dates are stored the way SQLAlchemy reads them back.

Each batch is one committed ``INSERT``, so committed batches survive a failed run; the run
summary is what says whether the dataset is complete.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import unquote

from ..schema.types import ColumnType, LogicalType
from .base import Exporter

_SQLITE_TYPES = {
    LogicalType.STRING: "TEXT",
    LogicalType.INT: "BIGINT",
    LogicalType.FLOAT: "FLOAT",
    LogicalType.BOOL: "BOOLEAN",
    LogicalType.DATETIME: "DATETIME",
}

_DEFAULT_DB_FILENAME = "dataset.db"
_URL_PREFIX = "sqlite:///"


def sqlite_path(url: str) -> Optional[Path]:
    """Return the file a plain ``sqlite:///`` URL names, or ``None`` for any other URL.

    A URL with driver options (``?mode=ro``) is not plain: only SQLAlchemy understands them.
    """
    name = url.removeprefix(_URL_PREFIX)
    if name == url or not name or name == ":memory:" or "?" in name:
        return None
    return Path(unquote(name))


class SQLiteExporter(Exporter):
    """Writes each entity's rows to its own table in one SQLite file.

    Attributes:
        path: The database file, created on the first write.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        types: dict[str, dict[str, ColumnType]],
        *,
        path: Optional[Path] = None,
    ) -> None:
        """Create an exporter (no file is touched until the first write).

        Args:
            output_dir: Directory for the default database file.
            types: Schema-derived ``{entity: {column: ColumnType}}`` map; fixes each
                table's columns and must match the row keys.
            path: Database file to write to; defaults to ``dataset.db`` in ``output_dir``.
        """
        self.path = path if path is not None else Path(output_dir) / _DEFAULT_DB_FILENAME
        self._types = types
        self._connection: Optional[sqlite3.Connection] = None
        self._inserts: dict[str, str] = {}

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s table, creating the table on first use."""
        if not rows:
            return
        if self._connection is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(self.path)
        if entity not in self._inserts:
            self._create_table(self._connection, entity)
        columns = self._types[entity]
        with self._connection:  # commits, or rolls the batch back on an error
            self._connection.executemany(
                self._inserts[entity],
                [tuple(_to_sqlite(row[name]) for name in columns) for row in rows],
            )

    def close(self) -> None:
        """Close the database file. Safe to call more than once."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _create_table(self, connection: sqlite3.Connection, entity: str) -> None:
        """Create the entity's table if needed and prepare its ``INSERT``."""
        columns = self._types.get(entity)
        if columns is None:
            raise ValueError(f"no column types for entity {entity!r}")
        table = _quote(entity)
        declared = ", ".join(
            f"{_quote(name)} {_SQLITE_TYPES[column.logical]}" for name, column in columns.items()
        )
        connection.execute(f"CREATE TABLE IF NOT EXISTS {table} ({declared})")
        names = ", ".join(_quote(name) for name in columns)
        marks = ", ".join("?" for _ in columns)
        self._inserts[entity] = f"INSERT INTO {table} ({names}) VALUES ({marks})"


def _quote(identifier: str) -> str:
    """Quote a table or column name, which comes from the schema and may hold anything."""
    return '"' + identifier.replace('"', '""') + '"'


def _to_sqlite(value: Any) -> Any:
    """Return ``value`` as something SQLite stores: dates as text, other objects via ``str``."""
    if value is None or isinstance(value, (str, int, float, bytes)):
        return value
    if isinstance(value, datetime):
        # Microseconds are always written: it is the only form SQLAlchemy parses back.
        return value.replace(tzinfo=None).isoformat(sep=" ", timespec="microseconds")
    if isinstance(value, date):
        return value.isoformat()
    return str(value)
