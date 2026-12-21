"""SQLite exporter: one table per entity in a database file, with the standard library only.

It handles ``--format sql`` unless the target is another database, which
:mod:`schemaloom.exporters.sql` serves. Both create the same tables, with their keys and
``NOT NULL`` columns, and dates are stored the way SQLAlchemy reads them back.

Each batch is one committed ``INSERT``, so committed batches survive a failed run; the run
summary is what says whether the dataset is complete.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Union
from urllib.parse import unquote

from ..schema.tables import TableSpec
from ..schema.types import LogicalType
from ._integrity import IntegrityChecker, existing_tables_error
from ._serialization import to_text
from .base import Exporter
from .ddl import quote_identifier, sqlite_create_table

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
        tables: Sequence[TableSpec],
        *,
        path: Optional[Path] = None,
    ) -> None:
        """Create an exporter (no file is touched until the first write).

        Args:
            output_dir: Directory for the default database file.
            tables: The schema's tables, each after the ones it points at.
            path: Database file to write to, which may hold other tables but none of these.
                Defaults to ``dataset.db`` in ``output_dir``, which is the run's own output and
                is replaced if it exists, like the files of the other formats.
        """
        self.path = path if path is not None else Path(output_dir) / _DEFAULT_DB_FILENAME
        self._replace = path is None
        self._tables = {table.name: table for table in tables}
        self._checker = IntegrityChecker(self._tables)
        self._connection: Optional[sqlite3.Connection] = None

    def __enter__(self) -> "SQLiteExporter":
        """Check a database the user named before the run spends anything on it.

        Raises:
            ValueError: If it already has one of the tables.
        """
        if not self._replace and self.path.exists():
            with closing(sqlite3.connect(self.path)) as connection:
                present = {
                    name.lower() for (name,) in connection.execute("SELECT name FROM sqlite_master")
                }
            existing = [name for name in self._tables if name.lower() in present]
            if existing:
                raise existing_tables_error(existing)
        return self

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s table, creating every table on the first write.

        Raises:
            IntegrityViolationError: If a row breaks a constraint; none of the batch is written.
        """
        if not rows:
            return
        self._checker.check(entity, rows)
        if self._connection is None:
            self._connection = self._create_database()
        columns = self._tables[entity].columns
        names = ", ".join(quote_identifier(column.name) for column in columns)
        marks = ", ".join("?" for _ in columns)
        try:
            with self._connection:  # commits, or rolls the batch back on an error
                self._connection.executemany(
                    f"INSERT INTO {quote_identifier(entity)} ({names}) VALUES ({marks})",
                    [tuple(_to_sqlite(row[c.name], c.logical) for c in columns) for row in rows],
                )
        except sqlite3.IntegrityError as exc:
            raise self._checker.rejected_by_database(entity, rows, exc) from exc
        self._checker.accept(entity, rows)

    def close(self) -> None:
        """Close the database file. Safe to call more than once."""
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _create_database(self) -> sqlite3.Connection:
        """Open the file and create every table, or leave the file without any of them."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._replace:
            self.path.unlink(missing_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            # Off by default on every new connection, and ignored inside a transaction.
            connection.execute("PRAGMA foreign_keys=ON")
            with connection:
                connection.execute("BEGIN")
                for table in self._tables.values():
                    connection.execute(sqlite_create_table(table))
        except BaseException:
            connection.close()
            raise
        return connection


def _to_sqlite(value: Any, logical: LogicalType) -> Any:
    """Return ``value`` as something SQLite stores in a column of type ``logical``."""
    if logical is LogicalType.STRING:
        return to_text(value)
    if isinstance(value, datetime):
        # Microseconds are always written: it is the only form SQLAlchemy parses back.
        return value.replace(tzinfo=None).isoformat(sep=" ", timespec="microseconds")
    return value
