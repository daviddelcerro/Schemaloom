"""Tests for the SQL exporters: derived (not inferred) column types, append, targets.

The SQLite file is written with the standard library and the rest through SQLAlchemy; the
shared tests run on both, so a database does not depend on which one wrote it.
"""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Callable
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import MetaData, Table, create_engine, inspect, select, text

from schemaloom.exporters.base import Exporter
from schemaloom.exporters.sql import SQLExporter
from schemaloom.exporters.sqlite import SQLiteExporter, sqlite_path
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.pipeline import _sql_exporter_factory
from schemaloom.schema import load_schema_from_dict
from schemaloom.schema.types import ColumnType, LogicalType, derive_types

_SCHEMA = {
    "name": "s",
    "seed": 3,
    "entities": {
        "person": {
            "count": 5,
            "fields": {
                "pid": {"generation_type": "faker", "provider": "uuid4"},
                "age": {
                    "generation_type": "rule",
                    "rule": "normal",
                    "mean": 40,
                    "std": 5,
                    "dtype": "int",
                },
                "score": {"generation_type": "rule", "rule": "uniform", "low": 0, "high": 1},
                "dept": {
                    "generation_type": "rule",
                    "rule": "categorical",
                    "choices": ["a", "b"],
                    "weights": [0.5, 0.5],
                },
                "joined": {
                    "generation_type": "rule",
                    "rule": "datetime_distribution",
                    "start": "2024-01-01T00:00:00",
                    "end": "2024-12-31T00:00:00",
                },
            },
        }
    },
}


def _types() -> dict:
    return derive_types(load_schema_from_dict(_SCHEMA))


def _rows() -> list[dict]:
    return StructuralGenerator(load_schema_from_dict(_SCHEMA), seed=3).generate_all()["person"]


Make = Callable[[Path], Exporter]


def _with_sqlalchemy(directory: Path) -> Exporter:
    return SQLExporter(_types(), url=f"sqlite:///{(directory / 'dataset.db').as_posix()}")


@pytest.fixture(params=["sqlite3", "sqlalchemy"])
def make(request: pytest.FixtureRequest) -> Make:
    if request.param == "sqlalchemy":
        return _with_sqlalchemy
    return lambda directory: SQLiteExporter(directory, _types())


def test_columns_come_from_the_schema_not_the_data(tmp_path: Path, make: Make) -> None:
    with make(tmp_path) as exporter:
        exporter.write("person", _rows())

    engine = create_engine(f"sqlite:///{(tmp_path / 'dataset.db').as_posix()}")
    columns = {c["name"]: str(c["type"]) for c in inspect(engine).get_columns("person")}
    engine.dispose()

    assert list(columns) == ["pid", "age", "score", "dept", "joined"]
    assert columns["pid"] == "TEXT"
    assert columns["age"] == "BIGINT"
    assert columns["score"] == "FLOAT"
    assert columns["joined"] == "DATETIME"


def test_rows_round_trip_with_their_python_types(tmp_path: Path, make: Make) -> None:
    rows = _rows()
    with make(tmp_path) as exporter:
        exporter.write("person", rows)

    # Read back through the reflected table, so the declared column types (not raw SQLite
    # storage) drive the conversion — that is what a consumer of this database gets.
    engine = create_engine(f"sqlite:///{(tmp_path / 'dataset.db').as_posix()}")
    person = Table("person", MetaData(), autoload_with=engine)
    with engine.connect() as connection:
        stored = connection.execute(select(person)).mappings().all()
    engine.dispose()

    assert len(stored) == len(rows)
    first = dict(stored[0])
    assert first["pid"] == rows[0]["pid"]
    assert first["age"] == rows[0]["age"]
    assert isinstance(first["joined"], datetime)


def test_batches_append_rather_than_replace(tmp_path: Path, make: Make) -> None:
    rows = _rows()
    with make(tmp_path) as exporter:
        exporter.write("person", rows[:2])
        exporter.write("person", rows[2:])

    engine = create_engine(f"sqlite:///{(tmp_path / 'dataset.db').as_posix()}")
    with engine.connect() as connection:
        count = connection.execute(text("SELECT COUNT(*) FROM person")).scalar_one()
    engine.dispose()

    assert count == len(rows)


def test_both_exporters_write_the_same_database(tmp_path: Path) -> None:
    dumps = []
    for name, exporter in (
        ("a", SQLiteExporter(tmp_path / "a", _types())),
        ("b", _with_sqlalchemy(tmp_path / "b")),
    ):
        (tmp_path / name).mkdir()
        with exporter:
            exporter.write("person", _rows())
        connection = sqlite3.connect(tmp_path / name / "dataset.db")
        dumps.append(connection.execute("SELECT * FROM person").fetchall())
        connection.close()

    assert dumps[0] == dumps[1]


def test_empty_batch_writes_nothing(tmp_path: Path) -> None:
    with SQLiteExporter(tmp_path, _types()) as exporter:
        exporter.write("person", [])

    assert not (tmp_path / "dataset.db").exists()


def test_awkward_names_and_values_are_stored(tmp_path: Path) -> None:
    text_column = ColumnType(LogicalType.STRING)
    columns = {'say "hi"': text_column, "order": text_column, "when": text_column}
    row = {'say "hi"': "x'); DROP TABLE t; --", "order": Decimal("1.50"), "when": date(2024, 1, 2)}
    with SQLiteExporter(tmp_path, {"select": columns}) as exporter:
        exporter.write("select", [row, dict.fromkeys(columns)])

    connection = sqlite3.connect(tmp_path / "dataset.db")
    stored = connection.execute('SELECT * FROM "select"').fetchall()
    connection.close()
    assert stored == [("x'); DROP TABLE t; --", "1.50", "2024-01-02"), (None, None, None)]


def test_a_failed_batch_leaves_the_earlier_ones(tmp_path: Path) -> None:
    rows = _rows()
    with SQLiteExporter(tmp_path, _types()) as exporter:
        exporter.write("person", rows[:2])
        with pytest.raises(OverflowError):
            exporter.write("person", [rows[2], {**rows[3], "age": 2**70}])

    connection = sqlite3.connect(tmp_path / "dataset.db")
    assert connection.execute("SELECT COUNT(*) FROM person").fetchone() == (2,)
    connection.close()


# ---------------------------------------------------------------------------
# Which exporter serves which target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("sqlite:///dataset.db", "dataset.db"),
        ("sqlite:///C:/my data/d.db", "C:/my data/d.db"),
        ("sqlite:///a%20b.db", "a b.db"),
        ("sqlite:////abs/d.db", "/abs/d.db"),
        ("sqlite://", None),
        ("sqlite:///", None),
        ("sqlite:///:memory:", None),
        ("sqlite:///d.db?timeout=5", None),
        ("sqlite+pysqlite:///d.db", None),
        ("postgresql://host/db", None),
    ],
)
def test_sqlite_path(url: str, expected: str | None) -> None:
    assert sqlite_path(url) == (Path(expected) if expected else None)


def test_a_sqlite_target_needs_no_sqlalchemy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    monkeypatch.delitem(sys.modules, "schemaloom.exporters.sql")
    target = tmp_path / "new folder" / "custom.sqlite"

    with _sql_exporter_factory(tmp_path, _types(), f"sqlite:///{target.as_posix()}")() as exporter:
        exporter.write("person", _rows())

    assert target.exists()
    assert not (tmp_path / "dataset.db").exists()


def test_another_database_without_the_extra_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    monkeypatch.delitem(sys.modules, "schemaloom.exporters.sql")

    with pytest.raises(ValueError, match=r"schemaloom\[sql\]") as excinfo:
        _sql_exporter_factory(tmp_path, _types(), "postgresql://u:hunter2@host/db")
    assert "hunter2" not in str(excinfo.value)


def test_plain_postgres_urls_use_the_driver_in_the_extra() -> None:
    assert SQLExporter(_types(), url="postgresql://host/db")._engine.driver == "psycopg"


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("mysql://u:hunter2@host/db", "driver 'MySQLdb' is not installed"),
        ("nonsense://u:hunter2@host/db", "not valid"),
        ("hunter2", "not valid"),
        ("postgresql://u:hunter2@host:port/db", "not valid"),
    ],
)
def test_a_bad_url_fails_early_without_being_quoted(url: str, message: str) -> None:
    with pytest.raises(ValueError, match=message) as excinfo:
        SQLExporter(_types(), url=url)
    assert "hunter2" not in str(excinfo.value)
