"""Dependency-cycle detection at the entity and field levels."""

import pytest

from schemaloom.schema import SchemaValidationError, load_schema_from_dict


def test_entity_level_cycle_is_rejected() -> None:
    data = {
        "name": "cyclic",
        "entities": {
            "a": {
                "count": 1,
                "relations": {"to_b": {"entity": "b"}},
                "fields": {"x": {"generation_type": "faker", "provider": "name"}},
            },
            "b": {
                "count": 1,
                "relations": {"to_a": {"entity": "a"}},
                "fields": {"y": {"generation_type": "faker", "provider": "name"}},
            },
        },
    }
    with pytest.raises(SchemaValidationError) as exc:
        load_schema_from_dict(data)
    text = str(exc.value)
    assert "cycle" in text.lower()
    assert "a" in text and "b" in text


def test_field_level_cycle_is_rejected_naming_fields() -> None:
    data = {
        "name": "cyclic_fields",
        "entities": {
            "person": {
                "count": 1,
                "fields": {
                    "first": {
                        "generation_type": "rule",
                        "rule": "derived",
                        "from": ["second"],
                    },
                    "second": {
                        "generation_type": "rule",
                        "rule": "derived",
                        "from": ["first"],
                    },
                },
            },
        },
    }
    with pytest.raises(SchemaValidationError) as exc:
        load_schema_from_dict(data)
    text = str(exc.value)
    assert "cycle" in text.lower()
    assert "first" in text and "second" in text
