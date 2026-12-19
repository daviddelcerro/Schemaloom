"""Tests for the SQL exporter: derived (not inferred) column types, append, custom URL."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from sqlalchemy import MetaData, Table, create_engine, inspect, select, text

from schemaloom.exporters.sql import SQLExporter
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema_from_dict
from schemaloom.schema.types import derive_types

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


def test_columns_come_from_the_schema_not_the_data(tmp_path: Path) -> None:
    with SQLExporter(tmp_path, _types()) as exporter:
        exporter.write("person", _rows())

    engine = create_engine(f"sqlite:///{(tmp_path / 'dataset.db').as_posix()}")
    columns = {c["name"]: str(c["type"]) for c in inspect(engine).get_columns("person")}
    engine.dispose()

    assert list(columns) == ["pid", "age", "score", "dept", "joined"]
    assert columns["pid"] == "TEXT"
    assert columns["age"] == "BIGINT"
    assert columns["score"] == "FLOAT"
    assert columns["joined"] == "DATETIME"


def test_rows_round_trip_with_their_python_types(tmp_path: Path) -> None:
    rows = _rows()
    with SQLExporter(tmp_path, _types()) as exporter:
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


def test_batches_append_rather_than_replace(tmp_path: Path) -> None:
    rows = _rows()
    with SQLExporter(tmp_path, _types()) as exporter:
        exporter.write("person", rows[:2])
        exporter.write("person", rows[2:])

    engine = create_engine(f"sqlite:///{(tmp_path / 'dataset.db').as_posix()}")
    with engine.connect() as connection:
        count = connection.execute(text("SELECT COUNT(*) FROM person")).scalar_one()
    engine.dispose()

    assert count == len(rows)


def test_custom_url_is_used_instead_of_the_default_file(tmp_path: Path) -> None:
    target = tmp_path / "custom.sqlite"
    with SQLExporter(tmp_path, _types(), url=f"sqlite:///{target.as_posix()}") as exporter:
        exporter.write("person", _rows())

    assert target.exists()
    assert not (tmp_path / "dataset.db").exists()


def test_empty_batch_writes_nothing(tmp_path: Path) -> None:
    with SQLExporter(tmp_path, _types()) as exporter:
        exporter.write("person", [])

    assert not (tmp_path / "dataset.db").exists()
