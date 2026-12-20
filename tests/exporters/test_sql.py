"""Tests for the SQL exporters: derived (not inferred) column types, append, targets.

The SQLite file is written with the standard library and the rest through SQLAlchemy; the
shared tests run on both, so a database does not depend on which one wrote it.
"""

from __future__ import annotations

import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import closing
from datetime import date, datetime, time
from decimal import Decimal
from pathlib import Path

import pytest
from sqlalchemy import MetaData, Table, create_engine, inspect, select, text

from schemaloom.exporters._integrity import IntegrityChecker, IntegrityViolationError
from schemaloom.exporters.base import Exporter
from schemaloom.exporters.sql import SQLExporter
from schemaloom.exporters.sqlite import SQLiteExporter, sqlite_path
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.pipeline import _sql_exporter_factory
from schemaloom.schema import load_schema_from_dict
from schemaloom.schema.tables import ColumnSpec, ForeignKeySpec, TableSpec, build_tables
from schemaloom.schema.types import LogicalType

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


def _tables() -> list[TableSpec]:
    return build_tables(load_schema_from_dict(_SCHEMA))


def _rows() -> list[dict]:
    return StructuralGenerator(load_schema_from_dict(_SCHEMA), seed=3).generate_all()["person"]


Make = Callable[[Path], Exporter]


def _with_sqlalchemy(directory: Path) -> Exporter:
    return SQLExporter(_tables(), url=f"sqlite:///{(directory / 'dataset.db').as_posix()}")


@pytest.fixture(params=["sqlite3", "sqlalchemy"])
def make(request: pytest.FixtureRequest) -> Make:
    if request.param == "sqlalchemy":
        return _with_sqlalchemy
    return lambda directory: SQLiteExporter(directory, _tables())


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
        ("a", SQLiteExporter(tmp_path / "a", _tables())),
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
    with SQLiteExporter(tmp_path, _tables()) as exporter:
        exporter.write("person", [])

    assert not (tmp_path / "dataset.db").exists()


def test_awkward_names_and_values_are_stored(tmp_path: Path) -> None:
    names = ['say "hi"', "order", "when"]
    columns = tuple(ColumnSpec(n, LogicalType.STRING, nullable=n != "order") for n in names)
    table = TableSpec("select", columns, primary_key="order")
    row = {'say "hi"': "x'); DROP TABLE t; --", "order": Decimal("1.50"), "when": date(2024, 1, 2)}
    with SQLiteExporter(tmp_path, [table]) as exporter:
        exporter.write("select", [row, {**dict.fromkeys(names), "order": "2"}])

    connection = sqlite3.connect(tmp_path / "dataset.db")
    stored = connection.execute('SELECT * FROM "select"').fetchall()
    connection.close()
    assert stored == [("x'); DROP TABLE t; --", "1.50", "2024-01-02"), (None, "2", None)]


def test_a_failed_batch_leaves_the_earlier_ones(tmp_path: Path) -> None:
    rows = _rows()
    with SQLiteExporter(tmp_path, _tables()) as exporter:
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

    with _sql_exporter_factory(tmp_path, _tables(), f"sqlite:///{target.as_posix()}")() as exporter:
        exporter.write("person", _rows())

    assert target.exists()
    assert not (tmp_path / "dataset.db").exists()


def test_another_database_without_the_extra_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    monkeypatch.delitem(sys.modules, "schemaloom.exporters.sql")

    with pytest.raises(ValueError, match=r"schemaloom\[sql\]") as excinfo:
        _sql_exporter_factory(tmp_path, _tables(), "postgresql://u:hunter2@host/db")
    assert "hunter2" not in str(excinfo.value)


def test_plain_postgres_urls_use_the_driver_in_the_extra() -> None:
    assert SQLExporter(_tables(), url="postgresql://host/db")._engine.driver == "psycopg"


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
        SQLExporter(_tables(), url=url)
    assert "hunter2" not in str(excinfo.value)


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def _column(name: str, nullable: bool = False) -> ColumnSpec:
    return ColumnSpec(name, LogicalType.STRING, nullable)


_FAMILY = [
    TableSpec("parent", (_column("pid"),), "pid"),
    TableSpec(
        "child",
        (_column("owner"), _column("cid"), _column("note", nullable=True)),
        "cid",
        (ForeignKeySpec("owner", "parent", "pid"),),
    ),
]


@pytest.fixture(params=["sqlite3", "sqlalchemy"])
def family(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Exporter]:
    exporter: Exporter = (
        SQLExporter(_FAMILY, url=f"sqlite:///{(tmp_path / 'dataset.db').as_posix()}")
        if request.param == "sqlalchemy"
        else SQLiteExporter(tmp_path, _FAMILY)
    )
    with exporter:
        exporter.write("parent", [{"pid": "p1"}, {"pid": "p2"}])
        yield exporter


def _child(cid: str, owner: str | None = "p1") -> dict:
    return {"owner": owner, "cid": cid, "note": None}


def _count(directory: Path, table: str) -> int:
    with closing(sqlite3.connect(directory / "dataset.db")) as connection:
        return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        pytest.param(
            _child("c3", owner="ghost"),
            "table 'child', row 3 (cid='c3'): foreign key 'owner' has the value 'ghost', which no "
            "written row of 'parent' has in 'pid'",
            id="foreign key",
        ),
        pytest.param(
            _child("c3", owner=None),
            "table 'child', row 3 (cid='c3'): column 'owner' is NOT NULL, but its value is None",
            id="not null",
        ),
        pytest.param(
            _child("c1"),
            "table 'child', row 3 (cid='c1'): primary key 'cid' repeats the value 'c1'",
            id="key of an earlier batch",
        ),
        pytest.param(
            _child("c2"),
            "table 'child', row 3 (cid='c2'): primary key 'cid' repeats the value 'c2'",
            id="key of the same batch",
        ),
    ],
)
def test_a_row_that_breaks_a_constraint_is_named_and_its_batch_not_written(
    family: Exporter, tmp_path: Path, bad: dict, message: str
) -> None:
    family.write("child", [_child("c1")])
    with pytest.raises(IntegrityViolationError) as excinfo:
        family.write("child", [_child("c2"), bad])

    assert str(excinfo.value) == message
    assert _count(tmp_path, "child") == 1


def test_the_database_is_a_second_barrier(
    family: Exporter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also proves that foreign keys are switched on: SQLite ignores them by default."""
    monkeypatch.setattr(IntegrityChecker, "check", lambda *args: None)
    with pytest.raises(
        IntegrityViolationError, match=r"'child', rows 1 to 2: the database.*FOREIGN KEY"
    ):
        family.write("child", [_child("c1"), _child("c2", owner="ghost")])
    assert _count(tmp_path, "child") == 0


def test_a_rejected_batch_may_be_written_again_once_corrected(family: Exporter) -> None:
    with pytest.raises(IntegrityViolationError):
        family.write("child", [_child("c1"), _child("c2", owner="ghost")])
    family.write("child", [_child("c1"), _child("c2")])


def test_every_table_exists_even_if_the_run_stops_before_filling_it(
    family: Exporter, tmp_path: Path
) -> None:
    assert _count(tmp_path, "child") == 0


def test_a_long_value_is_cut_short_in_the_error(family: Exporter) -> None:
    with pytest.raises(IntegrityViolationError) as excinfo:
        family.write("child", [_child("c1", owner="x" * 5000)])
    assert len(str(excinfo.value)) < 300


@pytest.mark.parametrize("value", [Decimal("1.5"), date(2024, 1, 2), time(3, 4), True, 7])
def test_values_without_a_type_are_stored_as_text_by_both(tmp_path: Path, value: object) -> None:
    tables = [TableSpec("t", (_column("id"), _column("v")), "id")]
    stored = []
    for exporter in (
        SQLiteExporter(tmp_path / "a", tables),
        SQLExporter(tables, url=f"sqlite:///{(tmp_path / 'b.db').as_posix()}"),
    ):
        with exporter:
            exporter.write("t", [{"id": "1", "v": value}])
    for path in (tmp_path / "a" / "dataset.db", tmp_path / "b.db"):
        with closing(sqlite3.connect(path)) as connection:
            stored.append(connection.execute("SELECT v FROM t").fetchone()[0])
    assert stored == [str(value), str(value)]


# ---------------------------------------------------------------------------
# Tables that already exist
# ---------------------------------------------------------------------------


def test_the_default_file_is_replaced_like_the_other_formats(tmp_path: Path) -> None:
    for _ in range(2):
        with SQLiteExporter(tmp_path, _tables()) as exporter:
            exporter.write("person", _rows())
    assert _count(tmp_path, "person") == len(_rows())


def test_the_default_file_survives_until_there_is_something_to_write(tmp_path: Path) -> None:
    with SQLiteExporter(tmp_path, _tables()) as exporter:
        exporter.write("person", _rows())
    with SQLiteExporter(tmp_path, _tables()):
        pass
    assert _count(tmp_path, "person") == len(_rows())


@pytest.mark.parametrize("options", ["", "?timeout=5"], ids=["sqlite3", "sqlalchemy"])
def test_a_named_database_with_one_of_the_tables_is_left_alone(
    tmp_path: Path, options: str
) -> None:
    path = tmp_path / "mine.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE PERSON (other TEXT)")
    exporter = _sql_exporter_factory(tmp_path, _tables(), f"sqlite:///{path.as_posix()}{options}")()

    with pytest.raises(ValueError, match="already has: 'person'. Nothing was generated"):
        with exporter:
            raise AssertionError("the run must not start")

    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT sql FROM sqlite_master").fetchall() == [
            ("CREATE TABLE PERSON (other TEXT)",)
        ]


@pytest.mark.parametrize("options", ["", "?timeout=5"], ids=["sqlite3", "sqlalchemy"])
def test_a_named_database_keeps_its_other_tables(tmp_path: Path, options: str) -> None:
    path = tmp_path / "mine.db"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE notes (body TEXT)")
        connection.execute("INSERT INTO notes VALUES ('keep me')")
    url = f"sqlite:///{path.as_posix()}{options}"
    with _sql_exporter_factory(tmp_path, _tables(), url)() as exporter:
        exporter.write("person", _rows())

    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT body FROM notes").fetchall() == [("keep me",)]
        assert connection.execute("SELECT COUNT(*) FROM person").fetchone() == (len(_rows()),)
