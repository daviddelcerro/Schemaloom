"""Tests for the HF ``datasets`` exporter: local save, mocked Hub push, abort-on-failure.

No network: local ``save_to_disk`` is real, ``push_to_hub`` is monkeypatched.
"""

from __future__ import annotations

from pathlib import Path

import datasets
import pytest

from schemaloom.exporters.hf_datasets import HFExporter
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema_from_dict
from schemaloom.schema.types import derive_types

try:  # keep test output clean; the API name has varied across datasets versions
    datasets.disable_progress_bars()
except AttributeError:  # pragma: no cover - older datasets
    pass

_SCHEMA = {
    "name": "people-and-dept",
    "seed": 2,
    "entities": {
        "person": {
            "count": 6,
            "fields": {
                "pid": {"generation_type": "faker", "provider": "uuid4"},
                "age": {
                    "generation_type": "rule",
                    "rule": "normal",
                    "mean": 40,
                    "std": 5,
                    "dtype": "int",
                },
                "dept": {
                    "generation_type": "rule",
                    "rule": "categorical",
                    "choices": ["eng", "sales"],
                    "weights": [0.5, 0.5],
                },
            },
        }
    },
}


def _rows_and_types() -> tuple[dict, dict]:
    schema = load_schema_from_dict(_SCHEMA)
    return StructuralGenerator(schema, seed=2).generate_all(), derive_types(schema)


def test_local_save_to_disk_with_features_and_card(tmp_path: Path) -> None:
    data, types = _rows_and_types()
    with HFExporter(tmp_path, types, card_metadata={"schema": "people-and-dept", "seed": 2}) as ex:
        ex.write("person", data["person"])
        tmp_dir = ex._tmp_dir

    dataset = datasets.load_from_disk(str(tmp_path / "person"))
    assert dataset.num_rows == 6
    assert isinstance(dataset.features["dept"], datasets.ClassLabel)
    assert dataset.features["dept"].names == ["eng", "sales"]
    assert str(dataset.features["age"]) == "Value('int64')"

    card = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "people-and-dept" in card
    assert "person" in card and "6" in card
    assert not tmp_dir.exists()  # staging cleaned up


def test_push_to_hub_is_called_per_entity(tmp_path: Path, monkeypatch) -> None:
    data, types = _rows_and_types()
    calls: list[dict] = []

    def _fake_push(self, repo_id, **kwargs):
        calls.append({"repo_id": repo_id, **kwargs})

    monkeypatch.setattr(datasets.Dataset, "push_to_hub", _fake_push)

    with HFExporter(tmp_path, types, repo_id="owner/repo", private=True) as ex:
        ex.write("person", data["person"])

    assert len(calls) == 1
    assert calls[0]["repo_id"] == "owner/repo"
    assert calls[0]["config_name"] == "person"
    assert calls[0]["private"] is True


def test_failure_mid_run_does_not_publish(tmp_path: Path, monkeypatch) -> None:
    data, types = _rows_and_types()
    calls: list = []
    monkeypatch.setattr(datasets.Dataset, "push_to_hub", lambda self, *a, **k: calls.append((a, k)))

    with pytest.raises(RuntimeError, match="boom"):
        with HFExporter(tmp_path, types, repo_id="owner/repo") as ex:
            tmp_dir = ex._tmp_dir
            ex.write("person", data["person"])
            raise RuntimeError("boom")  # generation crashes mid-run

    assert calls == []  # abort skipped the publish
    assert not tmp_dir.exists()  # staging still cleaned up


def test_failure_mid_run_does_not_save_locally(tmp_path: Path, monkeypatch) -> None:
    data, types = _rows_and_types()
    saved: list = []
    monkeypatch.setattr(
        datasets.Dataset, "save_to_disk", lambda self, *a, **k: saved.append((a, k))
    )

    with pytest.raises(RuntimeError):
        with HFExporter(tmp_path, types) as ex:
            ex.write("person", data["person"])
            raise RuntimeError("boom")

    assert saved == []
    assert not (tmp_path / "person").exists()
