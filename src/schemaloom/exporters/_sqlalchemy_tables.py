"""A schema's tables as SQLAlchemy objects. Importing this module needs the ``sql`` extra."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKeyConstraint,
    MetaData,
    PrimaryKeyConstraint,
    Table,
    Text,
)
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.schema import CreateTable

from ..schema.tables import TableSpec
from ..schema.types import LogicalType

# STRING is TEXT, not VARCHAR: generated free text has no length the schema can promise.
_SQL_TYPES = {
    LogicalType.STRING: Text,
    LogicalType.INT: BigInteger,
    LogicalType.FLOAT: Float,
    LogicalType.BOOL: Boolean,
    LogicalType.DATETIME: DateTime,
}

_DIALECTS = {"sqlite": sqlite.dialect, "postgresql": postgresql.dialect}


def build_metadata(tables: Sequence[TableSpec]) -> MetaData:
    """Return the tables, with their keys and ``NOT NULL`` columns, in one ``MetaData``."""
    metadata = MetaData()
    for table in tables:
        Table(
            table.name,
            metadata,
            *(
                # Without autoincrement=False a whole-number key would become a sequence.
                Column(
                    column.name,
                    _SQL_TYPES[column.logical],
                    nullable=column.nullable,
                    autoincrement=False,
                )
                for column in table.columns
            ),
            PrimaryKeyConstraint(table.primary_key),
            *(
                # Column objects, not "table.column" text: a name may hold a dot.
                ForeignKeyConstraint(
                    [key.column], [metadata.tables[key.target_table].c[key.target_column]]
                )
                for key in table.foreign_keys
            ),
        )
    return metadata


def compile_create_tables(tables: Sequence[TableSpec], dialect: str) -> list[str]:
    """Return the ``CREATE TABLE`` statement of each table, in the order given."""
    metadata = build_metadata(tables)
    # The default parameter style of PostgreSQL would double every "%" in a name.
    target = _DIALECTS[dialect](paramstyle="named")
    return [
        str(CreateTable(metadata.tables[table.name]).compile(dialect=target)).strip()
        for table in tables
    ]
