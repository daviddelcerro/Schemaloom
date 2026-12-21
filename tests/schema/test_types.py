"""Tests for schema-derived logical column types (:mod:`schemaloom.schema.types`).

Derivation rules, the STRING-with-warning fallbacks, foreign-key type inheritance, and the
column-order invariant: derived columns must match the generated row's key order.
"""

from __future__ import annotations

import contextlib
import logging

import pytest

from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema_from_dict
from schemaloom.schema.types import LogicalType, derive_types


def _schema(fields: dict, **entity_extra) -> object:
    """Build a one-entity schema whose entity ``e`` carries ``fields``."""
    return load_schema_from_dict(
        {"name": "s", "seed": 1, "entities": {"e": {"count": 2, "fields": fields, **entity_extra}}}
    )


@contextlib.contextmanager
def _capture_warnings(caplog):
    """Capture this module's warnings directly (a CLI test may turn propagation off)."""
    logger = logging.getLogger("schemaloom.schema.types")
    logger.addHandler(caplog.handler)
    previous = logger.level
    logger.setLevel(logging.WARNING)
    try:
        yield
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(previous)


def test_rule_and_llm_field_types() -> None:
    schema = _schema(
        {
            "n_int": {
                "generation_type": "rule",
                "rule": "normal",
                "mean": 1,
                "std": 1,
                "dtype": "int",
            },
            "n_float": {"generation_type": "rule", "rule": "normal", "mean": 1, "std": 1},
            "u_float": {"generation_type": "rule", "rule": "uniform", "low": 0, "high": 1},
            "when": {
                "generation_type": "rule",
                "rule": "datetime_distribution",
                "start": "2024-01-01T00:00:00",
                "end": "2024-12-31T00:00:00",
            },
            "cat_str": {
                "generation_type": "rule",
                "rule": "categorical",
                "choices": ["a", "b"],
                "weights": [0.5, 0.5],
            },
            "cat_int": {
                "generation_type": "rule",
                "rule": "categorical",
                "choices": [1, 2],
                "weights": [0.5, 0.5],
            },
            "cat_bool": {
                "generation_type": "rule",
                "rule": "categorical",
                "choices": [True, False],
                "weights": [0.5, 0.5],
            },
            "note": {"generation_type": "llm", "prompt": "{cat_str}", "context": ["cat_str"]},
        }
    )
    cols = derive_types(schema)["e"]
    assert cols["n_int"].logical is LogicalType.INT
    assert cols["n_float"].logical is LogicalType.FLOAT
    assert cols["u_float"].logical is LogicalType.FLOAT
    assert cols["when"].logical is LogicalType.DATETIME
    assert cols["cat_str"].logical is LogicalType.STRING
    assert cols["cat_str"].enum_classes == ("a", "b")
    assert cols["cat_int"].logical is LogicalType.INT and cols["cat_int"].enum_classes is None
    assert cols["cat_bool"].logical is LogicalType.BOOL
    assert cols["note"].logical is LogicalType.STRING


def test_faker_mapped_providers_type_without_warning(caplog) -> None:
    schema = _schema(
        {
            "name": {"generation_type": "faker", "provider": "name"},
            "count": {"generation_type": "faker", "provider": "pyint"},
            "flag": {"generation_type": "faker", "provider": "boolean"},
        }
    )
    with _capture_warnings(caplog):
        cols = derive_types(schema)
    assert cols["e"]["name"].logical is LogicalType.STRING
    assert cols["e"]["count"].logical is LogicalType.INT
    assert cols["e"]["flag"].logical is LogicalType.BOOL
    assert caplog.records == []  # mapped providers never warn


def test_unmapped_faker_provider_falls_back_to_string_with_warning(caplog) -> None:
    schema = _schema({"coord": {"generation_type": "faker", "provider": "coordinate"}})
    with _capture_warnings(caplog):
        cols = derive_types(schema)
    assert cols["e"]["coord"].logical is LogicalType.STRING
    assert any("coordinate" in r.message and "string" in r.message for r in caplog.records)


def test_derived_field_falls_back_to_string_with_warning(caplog) -> None:
    schema = _schema(
        {
            "full_name": {"generation_type": "faker", "provider": "name"},
            "email": {"generation_type": "rule", "rule": "derived", "from": ["full_name"]},
        }
    )
    with _capture_warnings(caplog):
        cols = derive_types(schema)
    assert cols["e"]["email"].logical is LogicalType.STRING
    assert any("email" in r.message for r in caplog.records)


@pytest.mark.parametrize("dtype", ["string", "int", "float", "bool", "datetime"])
def test_derived_field_uses_its_declared_dtype(dtype: str, caplog) -> None:
    schema = _schema(
        {
            "base": {"generation_type": "faker", "provider": "name"},
            "value": {
                "generation_type": "rule",
                "rule": "derived",
                "from": ["base"],
                "dtype": dtype,
            },
        }
    )
    with _capture_warnings(caplog):
        cols = derive_types(schema)
    assert cols["e"]["value"].logical is LogicalType(dtype)
    assert caplog.records == []


def test_mixed_categorical_falls_back_to_string_with_warning(caplog) -> None:
    schema = _schema(
        {
            "mixed": {
                "generation_type": "rule",
                "rule": "categorical",
                "choices": [1, "two", True],
                "weights": [0.3, 0.4, 0.3],
            }
        }
    )
    with _capture_warnings(caplog):
        cols = derive_types(schema)
    assert cols["e"]["mixed"].logical is LogicalType.STRING
    assert cols["e"]["mixed"].enum_classes is None  # heterogeneous: no ClassLabel
    assert any("heterogeneous" in r.message for r in caplog.records)


def test_foreign_key_inherits_target_first_field_type() -> None:
    # person's first field is a string (uuid4); account's first field is an int rule.
    schema = load_schema_from_dict(
        {
            "name": "s",
            "entities": {
                "person": {
                    "count": 2,
                    "fields": {"pid": {"generation_type": "faker", "provider": "uuid4"}},
                },
                "account": {
                    "count": 2,
                    "fields": {
                        "balance": {
                            "generation_type": "rule",
                            "rule": "normal",
                            "mean": 0,
                            "std": 1,
                            "dtype": "int",
                        }
                    },
                },
                "txn": {
                    "count": 2,
                    "relations": {"owner": {"entity": "person"}, "acct": {"entity": "account"}},
                    "fields": {"tid": {"generation_type": "faker", "provider": "uuid4"}},
                },
            },
        }
    )
    cols = derive_types(schema)["txn"]
    assert cols["owner"].logical is LogicalType.STRING  # inherits person.pid
    assert cols["acct"].logical is LogicalType.INT  # inherits account.balance


def test_column_order_matches_generated_row_keys() -> None:
    """Derived column order must match the real row's keys (relations first, then fields)."""
    schema = load_schema_from_dict(
        {
            "name": "s",
            "seed": 7,
            "entities": {
                "person": {
                    "count": 3,
                    "fields": {"pid": {"generation_type": "faker", "provider": "uuid4"}},
                },
                "msg": {
                    "count": 3,
                    "relations": {
                        "sender": {"entity": "person"},
                        "recipient": {"entity": "person"},
                    },
                    "fields": {
                        "mid": {"generation_type": "faker", "provider": "uuid4"},
                        "score": {
                            "generation_type": "rule",
                            "rule": "uniform",
                            "low": 0,
                            "high": 1,
                        },
                    },
                },
            },
        }
    )
    types = derive_types(schema)
    data = StructuralGenerator(schema, seed=7).generate_all()
    for entity, rows in data.items():
        assert list(rows[0].keys()) == list(types[entity].keys())


def test_whole_and_decimal_choices_together_are_decimal(caplog) -> None:
    rule = {"generation_type": "rule", "rule": "categorical", "choices": [1, 2.5]}
    schema = _schema({"size": {**rule, "weights": [0.5, 0.5]}})
    with _capture_warnings(caplog):
        cols = derive_types(schema)
    assert cols["e"]["size"].logical is LogicalType.FLOAT
    assert caplog.records == []
