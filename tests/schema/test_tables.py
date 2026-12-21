"""Tests for the relational shape of a schema: which columns may be empty, keys and order."""

from __future__ import annotations

from typing import Any

import pytest

from schemaloom.schema import load_schema_from_dict
from schemaloom.schema.tables import ForeignKeySpec, build_tables, is_nullable
from schemaloom.schema.types import LogicalType

_UUID = {"generation_type": "faker", "provider": "uuid4"}
_MAYBE = {"generation_type": "faker", "provider": "null_boolean"}
_CITY = {"generation_type": "faker", "provider": "city"}


def _rule(rule: str, **params: Any) -> dict[str, Any]:
    return {"generation_type": "rule", "rule": rule, **params}


_STATUS = _rule("categorical", choices=["a", "b"], weights=[0.5, 0.5])
_LLM = {"generation_type": "llm", "prompt": "{status}", "context": ["status"]}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(_CITY, False, id="typed faker"),
        pytest.param(_MAYBE, True, id="untyped faker"),
        pytest.param(_rule("normal", mean=1, std=1), False, id="normal"),
        pytest.param(_rule("uniform", low=1, high=2), False, id="uniform"),
        pytest.param(_STATUS, False, id="categorical"),
        pytest.param(
            _rule("datetime_distribution", start="2024-01-01", end="2024-02-01"),
            False,
            id="datetime",
        ),
        pytest.param(_LLM, False, id="llm"),
        pytest.param({**_LLM, "when": {"field": "status", "in": ["a"]}}, True, id="llm with when"),
        pytest.param(_rule("derived", formula="number * 2", dtype="float"), False, id="formula"),
        pytest.param(
            _rule("derived", formula="number if number > 2 else None", dtype="float"),
            True,
            id="formula naming None",
        ),
        pytest.param(
            _rule("derived", formula="maybe", dtype="bool"), True, id="formula over a nullable"
        ),
        pytest.param(_rule("derived", **{"from": ["number"]}), True, id="registered derivation"),
    ],
)
def test_is_nullable(value: dict[str, Any], expected: bool) -> None:
    fields = {
        "id": _UUID,
        "maybe": _MAYBE,
        "status": _STATUS,
        "number": _rule("uniform", low=1, high=5),
        "value": value,
    }
    schema = load_schema_from_dict({"name": "s", "entities": {"e": {"count": 1, "fields": fields}}})

    assert is_nullable(schema.entities["e"], "value") is expected


def test_the_first_field_is_never_nullable() -> None:
    schema = load_schema_from_dict(
        {"name": "s", "entities": {"e": {"count": 1, "fields": {"id": _MAYBE}}}}
    )
    assert not is_nullable(schema.entities["e"], "id")


def test_tables_follow_their_targets_and_point_at_their_keys() -> None:
    schema = load_schema_from_dict(
        {
            "name": "s",
            "entities": {
                "child": {
                    "count": 1,
                    "relations": {"owner": {"entity": "parent"}, "reviewer": {"entity": "parent"}},
                    "fields": {"child_id": _UUID, "city": _CITY},
                },
                "parent": {
                    "count": 1,
                    "fields": {"parent_id": _rule("uniform", low=1, high=9, dtype="int")},
                },
            },
        }
    )
    parent, child = build_tables(schema)

    assert (parent.name, parent.primary_key, parent.foreign_keys) == ("parent", "parent_id", ())
    assert (child.name, child.primary_key) == ("child", "child_id")
    assert child.foreign_keys == (
        ForeignKeySpec("owner", "parent", "parent_id"),
        ForeignKeySpec("reviewer", "parent", "parent_id"),
    )
    assert [c.name for c in child.columns] == ["owner", "reviewer", "child_id", "city"]
    assert all(c.logical is LogicalType.INT and not c.nullable for c in child.columns[:2])
