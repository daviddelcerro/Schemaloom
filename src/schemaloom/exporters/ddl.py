"""``CREATE TABLE`` statements for a schema, in the dialects the SQL exporters write to.

SQLite is written here by hand, so that neither its DDL nor its exporter needs SQLAlchemy.
Every other dialect is compiled by SQLAlchemy, from the ``sql`` extra. The tests load both
versions of the SQLite tables and compare the structure that results.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..schema.tables import TableSpec
from ..schema.types import LogicalType

DIALECTS = ("sqlite", "postgresql")
"""The dialects :func:`create_table_statements` knows."""

_SQLITE_TYPES = {
    LogicalType.STRING: "TEXT",
    LogicalType.INT: "BIGINT",
    LogicalType.FLOAT: "FLOAT",
    LogicalType.BOOL: "BOOLEAN",
    LogicalType.DATETIME: "DATETIME",
}


def quote_identifier(name: str) -> str:
    """Quote a table or column name, which comes from the schema and may hold anything."""
    return '"' + name.replace('"', '""') + '"'


def sqlite_create_table(table: TableSpec) -> str:
    """Return the SQLite ``CREATE TABLE`` statement of ``table``, without a semicolon."""
    parts = [
        f"{quote_identifier(column.name)} {_SQLITE_TYPES[column.logical]}"
        + ("" if column.nullable else " NOT NULL")
        for column in table.columns
    ]
    parts.append(f"PRIMARY KEY ({quote_identifier(table.primary_key)})")
    parts.extend(
        f"FOREIGN KEY ({quote_identifier(key.column)}) REFERENCES "
        f"{quote_identifier(key.target_table)} ({quote_identifier(key.target_column)})"
        for key in table.foreign_keys
    )
    body = ",\n    ".join(parts)
    return f"CREATE TABLE {quote_identifier(table.name)} (\n    {body}\n)"


def create_table_statements(tables: Sequence[TableSpec], dialect: str) -> list[str]:
    """Return one ``CREATE TABLE`` statement per table, in the order given.

    Args:
        tables: The tables, each after the ones it points at.
        dialect: One of :data:`DIALECTS`.

    Raises:
        ValueError: If the dialect is unknown, or needs the ``sql`` extra and it is missing.
    """
    if dialect not in DIALECTS:
        raise ValueError(f"unknown SQL dialect {dialect!r}; known dialects: {', '.join(DIALECTS)}")
    if dialect == "sqlite":
        return [sqlite_create_table(table) for table in tables]
    try:
        from ._sqlalchemy_tables import compile_create_tables
    except ImportError as exc:  # sqlalchemy not installed
        raise ValueError(
            f"the {dialect} dialect needs the 'sql' extra; install it with "
            '`pip install "schemaloom[sql]"`'
        ) from exc
    return compile_create_tables(tables, dialect)
