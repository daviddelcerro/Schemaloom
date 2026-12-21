"""Tests for the DDL: the exact statements, and that both writers describe the same tables."""

from __future__ import annotations

import sqlite3
import sys

import pytest
import yaml

from schemaloom.exporters._sqlalchemy_tables import compile_create_tables
from schemaloom.exporters.ddl import create_table_statements
from schemaloom.schema import list_templates, load_schema_from_dict
from schemaloom.schema.tables import ColumnSpec, ForeignKeySpec, TableSpec, build_tables
from schemaloom.schema.types import LogicalType

_UUID = {"generation_type": "faker", "provider": "uuid4"}

_SHOP = {
    "name": "shop",
    "entities": {
        # Declared before the entity it points at, to show that the order is resolved.
        "order": {
            "count": 2,
            "relations": {"buyer": {"entity": "customer"}},
            "fields": {
                "order_id": _UUID,
                "units": {
                    "generation_type": "rule",
                    "rule": "uniform",
                    "low": 1,
                    "high": 5,
                    "dtype": "int",
                },
                "price": {"generation_type": "rule", "rule": "uniform", "low": 1, "high": 5},
                "gift": {
                    "generation_type": "rule",
                    "rule": "categorical",
                    "choices": [True, False],
                    "weights": [0.5, 0.5],
                },
                "placed_at": {
                    "generation_type": "rule",
                    "rule": "datetime_distribution",
                    "start": "2024-01-01T00:00:00",
                    "end": "2024-02-01T00:00:00",
                },
                "note": {
                    "generation_type": "llm",
                    "prompt": "{units}",
                    "context": ["units"],
                    "when": {"field": "gift", "in": [True]},
                },
            },
        },
        "customer": {"count": 2, "fields": {"customer_id": _UUID}},
    },
}

_SQLITE = [
    """CREATE TABLE "customer" (
    "customer_id" TEXT NOT NULL,
    PRIMARY KEY ("customer_id")
)""",
    """CREATE TABLE "order" (
    "buyer" TEXT NOT NULL,
    "order_id" TEXT NOT NULL,
    "units" BIGINT NOT NULL,
    "price" FLOAT NOT NULL,
    "gift" BOOLEAN NOT NULL,
    "placed_at" DATETIME NOT NULL,
    "note" TEXT,
    PRIMARY KEY ("order_id"),
    FOREIGN KEY ("buyer") REFERENCES "customer" ("customer_id")
)""",
]

_POSTGRESQL = [
    """CREATE TABLE customer (
 customer_id TEXT NOT NULL,
 PRIMARY KEY (customer_id)
)""",
    """CREATE TABLE "order" (
 buyer TEXT NOT NULL,
 order_id TEXT NOT NULL,
 units BIGINT NOT NULL,
 price FLOAT NOT NULL,
 gift BOOLEAN NOT NULL,
 placed_at TIMESTAMP WITHOUT TIME ZONE NOT NULL,
 note TEXT,
 PRIMARY KEY (order_id),
 FOREIGN KEY(buyer) REFERENCES customer (customer_id)
)""",
]


def _shop() -> list[TableSpec]:
    return build_tables(load_schema_from_dict(_SHOP))


def _structure(statements: list[str]) -> dict[str, tuple[list, list]]:
    """Run the statements in SQLite and return what it understood of each table."""
    connection = sqlite3.connect(":memory:")
    try:
        for statement in statements:
            connection.execute(statement)
        names = [n for (n,) in connection.execute("SELECT name FROM sqlite_master WHERE sql <> ''")]
        return {
            name: (
                connection.execute("SELECT * FROM pragma_table_info(?)", (name,)).fetchall(),
                # Without the id and sequence numbers, which follow the order of declaration.
                sorted(
                    row[2:]
                    for row in connection.execute(
                        "SELECT * FROM pragma_foreign_key_list(?)", (name,)
                    )
                ),
            )
            for name in names
        }
    finally:
        connection.close()


def test_sqlite_statements() -> None:
    assert create_table_statements(_shop(), "sqlite") == _SQLITE


def test_postgresql_statements() -> None:
    """SQLAlchemy indents with tabs and ends lines with a space, which is not the point here."""
    statements = create_table_statements(_shop(), "postgresql")
    assert [s.replace("\t", " ").replace(", \n", ",\n") for s in statements] == _POSTGRESQL


# Every name is hostile on purpose: quotes, a dot, a percent sign, a keyword, a non-ASCII letter.
_AWKWARD = [
    TableSpec(
        name='a "b".c',
        columns=(
            ColumnSpec("x.y", LogicalType.INT, nullable=False),
            ColumnSpec("100%", LogicalType.FLOAT, nullable=True),
        ),
        primary_key="x.y",
    ),
    TableSpec(
        name="select",
        columns=(
            ColumnSpec('"; DROP TABLE t; --', LogicalType.INT, nullable=False),
            ColumnSpec("año", LogicalType.STRING, nullable=False),
        ),
        primary_key="año",
        foreign_keys=(ForeignKeySpec('"; DROP TABLE t; --', 'a "b".c', "x.y"),),
    ),
]


@pytest.mark.parametrize("tables", [_shop(), _AWKWARD], ids=["shop", "awkward names"])
def test_both_writers_describe_the_same_tables(tables: list[TableSpec]) -> None:
    ours = _structure(create_table_statements(tables, "sqlite"))

    assert list(ours) == [table.name for table in tables]
    assert ours == _structure(compile_create_tables(tables, "sqlite"))


def test_names_reach_postgresql_as_written() -> None:
    first, second = create_table_statements(_AWKWARD, "postgresql")
    assert 'CREATE TABLE "a ""b"".c"' in first
    assert '"100%" FLOAT' in first
    assert 'REFERENCES "a ""b"".c" ("x.y")' in second


@pytest.mark.parametrize("template", list_templates(), ids=lambda template: template["name"])
def test_every_template_is_valid_in_sqlite_and_agrees_with_sqlalchemy(template: dict) -> None:
    schema = load_schema_from_dict(yaml.safe_load(template["content"]))
    tables = build_tables(schema)
    structure = _structure(create_table_statements(tables, "sqlite"))

    assert list(structure) == schema.entity_order()
    assert structure == _structure(compile_create_tables(tables, "sqlite"))
    assert create_table_statements(tables, "postgresql")


def test_only_postgresql_needs_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    monkeypatch.delitem(sys.modules, "schemaloom.exporters._sqlalchemy_tables")

    assert create_table_statements(_shop(), "sqlite") == _SQLITE
    with pytest.raises(ValueError, match=r'pip install "schemaloom\[sql\]"'):
        create_table_statements(_shop(), "postgresql")


def test_an_unknown_dialect_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="'oracle'.*sqlite, postgresql"):
        create_table_statements(_shop(), "oracle")
