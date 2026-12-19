"""Tests for the Parquet exporter: derived (not inferred) schema, round-trip, row groups."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from schemaloom.exporters.parquet import ParquetExporter
from schemaloom.generators.structural import StructuralGenerator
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


def test_schema_is_derived_not_inferred(tmp_path: Path) -> None:
    rows = StructuralGenerator(load_schema_from_dict(_SCHEMA), seed=3).generate_all()["person"]
    with ParquetExporter(tmp_path, _types()) as exporter:
        exporter.write("person", rows)

    schema = pq.read_schema(tmp_path / "person.parquet")
    assert schema.names == ["pid", "age", "score", "dept", "joined"]
    dtypes = {name: str(schema.field(name).type) for name in schema.names}
    assert dtypes == {
        "pid": "string",
        "age": "int64",
        "score": "double",
        "dept": "string",
        "joined": "timestamp[us]",
    }


def test_round_trip_preserves_types_and_values(tmp_path: Path) -> None:
    rows = StructuralGenerator(load_schema_from_dict(_SCHEMA), seed=3).generate_all()["person"]
    with ParquetExporter(tmp_path, _types()) as exporter:
        exporter.write("person", rows)

    read_back = pq.read_table(tmp_path / "person.parquet").to_pylist()
    assert read_back == rows  # values survive, including naive datetimes
    assert all(isinstance(r["age"], int) for r in read_back)
    assert all(isinstance(r["score"], float) for r in read_back)
    assert all(isinstance(r["joined"], datetime) for r in read_back)


def test_batches_accumulate_as_row_groups(tmp_path: Path) -> None:
    rows = StructuralGenerator(load_schema_from_dict(_SCHEMA), seed=3).generate_all()["person"]
    with ParquetExporter(tmp_path, _types()) as exporter:
        exporter.write("person", rows[:2])
        exporter.write("person", rows[2:])

    parquet_file = pq.ParquetFile(tmp_path / "person.parquet")
    assert parquet_file.metadata.num_rows == 5
    assert parquet_file.metadata.num_row_groups == 2  # one per write


def test_empty_batch_writes_nothing(tmp_path: Path) -> None:
    with ParquetExporter(tmp_path, _types()) as exporter:
        exporter.write("person", [])
    assert not (tmp_path / "person.parquet").exists()


def test_close_is_idempotent(tmp_path: Path) -> None:
    rows = StructuralGenerator(load_schema_from_dict(_SCHEMA), seed=3).generate_all()["person"]
    exporter = ParquetExporter(tmp_path, _types())
    exporter.write("person", rows)
    exporter.close()
    exporter.close()  # must not raise
    assert pq.read_table(tmp_path / "person.parquet").num_rows == 5


def test_unknown_entity_fails_loudly(tmp_path: Path) -> None:
    with ParquetExporter(tmp_path, _types()) as exporter:
        try:
            exporter.write("ghost", [{"x": 1}])
        except KeyError as exc:
            assert "ghost" in str(exc)
        else:  # pragma: no cover - the write must raise
            raise AssertionError("expected a KeyError for an entity with no derived types")


def test_a_value_that_does_not_fit_names_the_column(tmp_path: Path) -> None:
    types = {"item": {"total": ColumnType(LogicalType.STRING)}}
    with ParquetExporter(tmp_path, types) as exporter:
        with pytest.raises(ValueError, match="entity 'item', column 'total'.*dtype"):
            exporter.write("item", [{"total": 12.5}])
