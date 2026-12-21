"""Checks rows against a schema's keys and ``NOT NULL`` columns before they are inserted.

A database says that a constraint failed, but not always which one (SQLite) nor in which row of
a batch. Checking here first names the table, column, row and value; the constraints of the
database stay as the second barrier.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..schema.tables import TableSpec

_MAX_SHOWN = 80


class IntegrityViolationError(ValueError):
    """Raised when a row breaks a constraint of its table: a defect in how it was generated."""


class IntegrityChecker:
    """Knows the primary keys written so far, per table.

    :meth:`check` a batch before inserting it and :meth:`accept` it once it is committed.
    """

    def __init__(self, tables: Mapping[str, TableSpec]) -> None:
        """Create a checker for ``tables``, none of which has any row yet."""
        self._tables = tables
        self._keys: dict[str, set[Any]] = {name: set() for name in tables}

    def check(self, table: str, rows: Sequence[Mapping[str, Any]]) -> None:
        """Raise on the first row that breaks a constraint of ``table``.

        Raises:
            IntegrityViolationError: Naming the table, column, row and value.
        """
        spec = self._tables[table]
        required = [column.name for column in spec.columns if not column.nullable]
        written = self._keys[table]
        batch: set[Any] = set()
        for number, row in enumerate(rows, start=len(written) + 1):
            key = row[spec.primary_key]
            where = f"table {table!r}, row {number} ({spec.primary_key}={_shown(key)})"
            for name in required:
                if row[name] is None:
                    raise IntegrityViolationError(
                        f"{where}: column {name!r} is NOT NULL, but its value is None"
                    )
            if key in written or key in batch:
                raise IntegrityViolationError(
                    f"{where}: primary key {spec.primary_key!r} repeats the value {_shown(key)}"
                )
            batch.add(key)
            for foreign in spec.foreign_keys:
                value = row[foreign.column]
                if value not in self._keys[foreign.target_table]:
                    raise IntegrityViolationError(
                        f"{where}: foreign key {foreign.column!r} has the value {_shown(value)}, "
                        f"which no written row of {foreign.target_table!r} has in "
                        f"{foreign.target_column!r}"
                    )

    def accept(self, table: str, rows: Sequence[Mapping[str, Any]]) -> None:
        """Record the primary keys of committed ``rows``."""
        key = self._tables[table].primary_key
        self._keys[table].update(row[key] for row in rows)

    def rejected_by_database(
        self, table: str, rows: Sequence[Mapping[str, Any]], cause: object
    ) -> IntegrityViolationError:
        """Return the error for a batch that passed :meth:`check` but not the database."""
        first = len(self._keys[table]) + 1
        return IntegrityViolationError(
            f"table {table!r}, rows {first} to {first + len(rows) - 1}: the database rejected "
            f"the batch: {cause}"
        )


def existing_tables_error(names: Sequence[str]) -> ValueError:
    """Return the error for a database that already has some of the run's tables."""
    return ValueError(
        f"the target database already has: {', '.join(map(repr, names))}. Nothing was generated. "
        "Drop them, or write to another database"
    )


def _shown(value: Any) -> str:
    """Return ``value`` for a message, cut short if it is a long text."""
    text = repr(value)
    return text if len(text) <= _MAX_SHOWN else f"{text[:_MAX_SHOWN]}..."
