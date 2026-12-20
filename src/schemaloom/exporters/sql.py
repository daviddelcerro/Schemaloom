"""SQL exporter: one table per entity in any SQLAlchemy-supported database.

Plain SQLite files do not come here: :mod:`schemaloom.exporters.sqlite` writes them without
SQLAlchemy.

The tables come from the schema (:mod:`schemaloom.schema.tables`), with their keys and
``NOT NULL`` columns, and are created together on the first write. The database must not have
any of them: that is checked on entering the context, before anything is generated. Each batch
is one committed multi-row ``INSERT``; nothing beyond the current batch is held in memory but the
primary keys.

Committed batches survive a failed run, exactly like the rows a file exporter has already
flushed. The run summary is what says whether the dataset is complete.

``sqlalchemy`` is imported at module level, and this module is imported lazily by the
pipeline, so nothing needs it unless the target is an external database.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import Engine, create_engine, event, insert, inspect
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from ..schema.tables import TableSpec
from ..schema.types import LogicalType
from ._integrity import IntegrityChecker, existing_tables_error
from ._serialization import to_text
from ._sqlalchemy_tables import build_metadata
from .base import Exporter


class SQLExporter(Exporter):
    """Writes each entity's rows to its own table, a committed INSERT per batch."""

    def __init__(self, tables: Sequence[TableSpec], *, url: str) -> None:
        """Create an exporter (no database connection yet).

        Args:
            tables: The schema's tables, each after the ones it points at.
            url: SQLAlchemy URL to write to (e.g. ``postgresql+psycopg://...``).

        Raises:
            ValueError: If the URL is not usable or its database driver is not installed.
                The message never repeats the URL, which may carry a password.
        """
        self._tables = {table.name: table for table in tables}
        self._checker = IntegrityChecker(self._tables)
        self._metadata = build_metadata(tables)
        self._ready = False
        try:
            # hide_parameters: an error would otherwise print the whole batch.
            self._engine: Engine = create_engine(url, hide_parameters=True)
        except ModuleNotFoundError as exc:
            raise ValueError(f"the database driver {exc.name!r} is not installed") from None
        except (SQLAlchemyError, ValueError):
            raise ValueError(
                "the database URL is not valid; use a SQLAlchemy URL such as "
                "postgresql+psycopg://user@host/db or sqlite:///dataset.db"
            ) from None
        if self._engine.dialect.name == "sqlite":
            event.listen(self._engine, "connect", _enforce_foreign_keys)

    def __enter__(self) -> "SQLExporter":
        """Check the target before the run spends anything on it.

        Raises:
            ValueError: If the database already has one of the tables.
        """
        try:
            inspector = inspect(self._engine)
            existing = [name for name in self._tables if inspector.has_table(name)]
        except BaseException:
            self.close()  # ``__exit__`` does not run when this method raises
            raise
        if existing:
            self.close()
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
        if not self._ready:
            with self._engine.begin() as connection:
                # Not "if not exists": a table that appeared meanwhile is not ours.
                self._metadata.create_all(connection, checkfirst=False)
            self._ready = True
        text_columns = {
            column.name
            for column in self._tables[entity].columns
            if column.logical is LogicalType.STRING
        }
        values = [
            {name: to_text(value) if name in text_columns else value for name, value in row.items()}
            for row in rows
        ]
        try:
            with self._engine.begin() as connection:
                connection.execute(insert(self._metadata.tables[entity]), values)
        except IntegrityError as exc:
            raise self._checker.rejected_by_database(entity, rows, exc.orig) from exc
        self._checker.accept(entity, rows)

    def close(self) -> None:
        """Release the connection pool. Safe to call more than once."""
        self._engine.dispose()


def _enforce_foreign_keys(connection: Any, _record: Any) -> None:
    """Turn on SQLite's foreign keys, which are off by default on every new connection."""
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()
