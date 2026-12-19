"""End-to-end: ``output_format`` selects the exporter and produces that file type.

Runs the real pipeline (stubbed provider and embedding model) once per format; an unknown
format is rejected with ``ValueError`` before any generation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from schemaloom.generators import structural
from schemaloom.curation.dedup import SemanticDeduplicator
from schemaloom.curation.diversity import DiversityAnalyzer
from schemaloom.generators.llm import LLMGenerationConfig
from schemaloom.pipeline import generate_dataset

_SEED = 7

_SCHEMA: dict[str, Any] = {
    "name": "mini",
    "seed": _SEED,
    "entities": {
        "user": {
            "count": 4,
            "fields": {
                "user_id": {"generation_type": "faker", "provider": "uuid4"},
                "full_name": {"generation_type": "faker", "provider": "name"},
            },
        },
    },
}


class _HashEmbeddingModel:
    """Distinct strings -> orthogonal one-hot vectors (exact-match curation, offline)."""

    _DIM = 256

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._DIM), dtype=np.float64)
        for row, text in enumerate(texts):
            idx = self._index.setdefault(text, len(self._index))
            matrix[row, idx % self._DIM] = 1.0
        return matrix


class _EchoProvider:
    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return prompt


def _write_schema(tmp_path: Path) -> Path:
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(_SCHEMA, sort_keys=False), encoding="utf-8")
    return path


def _run(tmp_path: Path, output_format: str) -> Path:
    out_dir = tmp_path / output_format
    model = _HashEmbeddingModel()
    generate_dataset(
        _write_schema(tmp_path),
        out_dir,
        seed=_SEED,
        provider_config=LLMGenerationConfig(provider="openai", model="gpt-4o-mini"),
        provider=_EchoProvider(),
        output_format=output_format,
        deduplicator=SemanticDeduplicator(model=model),
        diversity_analyzer=DiversityAnalyzer(model=model),
    )
    return out_dir


def test_jsonl_format_produces_jsonl_file(tmp_path: Path) -> None:
    out_dir = _run(tmp_path, "jsonl")
    path = out_dir / "user.jsonl"
    assert path.exists()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 4


def test_csv_format_produces_csv_file(tmp_path: Path) -> None:
    out_dir = _run(tmp_path, "csv")
    path = out_dir / "user.csv"
    assert path.exists()
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert set(rows[0].keys()) == {"user_id", "full_name"}


def test_json_format_produces_json_array_file(tmp_path: Path) -> None:
    out_dir = _run(tmp_path, "json")
    path = out_dir / "user.json"
    assert path.exists()
    rows = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(rows, list)
    assert len(rows) == 4


def test_parquet_format_produces_parquet_file(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    out_dir = _run(tmp_path, "parquet")
    path = out_dir / "user.parquet"
    assert path.exists()
    table = pq.read_table(path)
    assert table.num_rows == 4
    assert table.column_names == ["user_id", "full_name"]


def test_hf_format_saves_dataset_and_card(tmp_path: Path) -> None:
    import datasets

    out_dir = _run(tmp_path, "hf")
    dataset = datasets.load_from_disk(str(out_dir / "user"))
    assert dataset.num_rows == 4
    # The card carries the run metadata the pipeline passes through (schema name).
    assert "mini" in (out_dir / "README.md").read_text(encoding="utf-8")


def test_sql_format_writes_a_sqlite_database(tmp_path: Path) -> None:
    from sqlalchemy import create_engine, text

    out_dir = _run(tmp_path, "sql")
    path = out_dir / "dataset.db"
    assert path.exists()
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM user")).scalar_one() == 4
    engine.dispose()


def test_sql_output_target_overrides_the_default_database(tmp_path: Path) -> None:
    from sqlalchemy import create_engine, text

    target = tmp_path / "elsewhere.db"
    out_dir = tmp_path / "sql-target"
    model = _HashEmbeddingModel()
    generate_dataset(
        _write_schema(tmp_path),
        out_dir,
        seed=_SEED,
        provider_config=LLMGenerationConfig(provider="openai", model="gpt-4o-mini"),
        provider=_EchoProvider(),
        output_format="sql",
        output_target=f"sqlite:///{target.as_posix()}",
        deduplicator=SemanticDeduplicator(model=model),
        diversity_analyzer=DiversityAnalyzer(model=model),
    )

    assert target.exists()
    assert not (out_dir / "dataset.db").exists()
    engine = create_engine(f"sqlite:///{target.as_posix()}")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM user")).scalar_one() == 4
    engine.dispose()


def test_unknown_format_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown output_format"):
        generate_dataset(
            _write_schema(tmp_path),
            tmp_path / "out",
            seed=_SEED,
            provider_config=LLMGenerationConfig(provider="openai", model="gpt-4o-mini"),
            provider=_EchoProvider(),
            output_format="avro",  # a genuinely unsupported format
        )


def test_a_numeric_derivation_keeps_its_type_in_every_typed_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import datasets
    import pyarrow.parquet as pq
    from sqlalchemy import create_engine, inspect

    monkeypatch.setattr(structural, "_DERIVATIONS", dict(structural._DERIVATIONS))
    structural.register_derivation("total", lambda row, fields, fake: row["price"] * 2)
    price = {"generation_type": "rule", "rule": "uniform", "low": 1.0, "high": 9.0}
    total = {"generation_type": "rule", "rule": "derived", "from": ["price"], "dtype": "float"}
    path = tmp_path / "schema.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "orders",
                "entities": {"item": {"count": 3, "fields": {"price": price, "total": total}}},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    for output_format in ("parquet", "hf", "sql"):
        generate_dataset(
            path,
            tmp_path / output_format,
            provider_config=LLMGenerationConfig(provider="openai", model="gpt-4o-mini"),
            output_format=output_format,
        )

    table = pq.read_table(tmp_path / "parquet" / "item.parquet")
    assert str(table.schema.field("total").type) == "double"
    assert all(row["total"] == row["price"] * 2 for row in table.to_pylist())
    saved = datasets.load_from_disk(str(tmp_path / "hf" / "item"))
    assert saved.features["total"].dtype == "float64"
    engine = create_engine(f"sqlite:///{(tmp_path / 'sql' / 'dataset.db').as_posix()}")
    sql_types = {
        column["name"]: str(column["type"]) for column in inspect(engine).get_columns("item")
    }
    engine.dispose()
    assert sql_types["total"] == sql_types["price"]
