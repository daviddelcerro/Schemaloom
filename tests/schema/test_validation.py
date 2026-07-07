"""One test per schema validation rule, plus error-message-quality checks."""

import copy

import pytest

from sdg.schema import SchemaValidationError, load_schema_from_dict


def _base() -> dict:
    """A minimal valid schema used as a starting point for negative tests."""
    return {
        "name": "s",
        "entities": {
            "person": {
                "count": 3,
                "fields": {
                    "full_name": {"generation_type": "faker", "provider": "name"},
                },
            },
            "email_message": {
                "count": 5,
                "relations": {
                    "sender": {"entity": "person"},
                    "recipient": {"entity": "person", "constraint": "!= sender"},
                },
                "fields": {
                    "subject": {
                        "generation_type": "llm",
                        "prompt": "{sender.full_name}",
                        "context": ["sender.full_name"],
                    },
                },
            },
        },
    }


def _expect_error(data: dict, *needles: str) -> str:
    with pytest.raises(SchemaValidationError) as exc:
        load_schema_from_dict(data)
    text = str(exc.value)
    for needle in needles:
        assert needle in text, f"expected {needle!r} in error:\n{text}"
    return text


def test_relation_target_must_exist() -> None:
    data = _base()
    data["entities"]["email_message"]["relations"]["sender"]["entity"] = "ghost"
    _expect_error(data, "email_message", "sender", "ghost")


def test_constraint_must_reference_existing_relation() -> None:
    data = _base()
    data["entities"]["email_message"]["relations"]["recipient"]["constraint"] = "!= nobody"
    _expect_error(data, "email_message", "recipient", "nobody")


def test_derived_from_field_must_exist() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["greeting"] = {
        "generation_type": "rule",
        "rule": "derived",
        "from": ["missing_field"],
    }
    _expect_error(data, "person", "greeting", "missing_field")


def test_llm_same_entity_context_field_must_exist() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["bio"] = {
        "generation_type": "llm",
        "prompt": "{nope}",
        "context": ["nope"],
    }
    _expect_error(data, "person", "bio", "nope")


def test_llm_cross_relation_context_requires_declared_relation() -> None:
    data = _base()
    data["entities"]["email_message"]["fields"]["subject"]["context"] = ["boss.full_name"]
    _expect_error(data, "email_message", "subject", "boss")


def test_llm_cross_relation_target_field_must_exist() -> None:
    data = _base()
    data["entities"]["email_message"]["fields"]["subject"]["context"] = ["sender.unknown"]
    _expect_error(data, "email_message", "subject", "unknown", "person")


def test_empty_llm_context_is_invalid() -> None:
    data = _base()
    data["entities"]["email_message"]["fields"]["subject"]["context"] = []
    text = _expect_error(data, "email_message", "subject")
    assert "context" in text.lower()


def test_bad_normal_std_rejected_at_load() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["age"] = {
        "generation_type": "rule",
        "rule": "normal",
        "mean": 40,
        "std": -1,
    }
    _expect_error(data, "person", "age", "std")


def test_categorical_weights_must_sum_to_one() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["dept"] = {
        "generation_type": "rule",
        "rule": "categorical",
        "choices": ["a", "b"],
        "weights": [0.5, 0.2],
    }
    _expect_error(data, "person", "dept", "sum")


def test_categorical_weights_length_must_match_choices() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["dept"] = {
        "generation_type": "rule",
        "rule": "categorical",
        "choices": ["a", "b", "c"],
        "weights": [0.5, 0.5],
    }
    _expect_error(data, "person", "dept", "length")


def test_uniform_bounds_validated() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["score"] = {
        "generation_type": "rule",
        "rule": "uniform",
        "low": 10,
        "high": 1,
    }
    _expect_error(data, "person", "score")


def test_datetime_weekday_bias_length_validated() -> None:
    data = _base()
    data["entities"]["email_message"]["fields"]["sent_at"] = {
        "generation_type": "rule",
        "rule": "datetime_distribution",
        "start": "2024-01-01T00:00:00",
        "end": "2024-02-01T00:00:00",
        "weekday_bias": [0.5, 0.5],
    }
    _expect_error(data, "email_message", "sent_at", "weekday_bias")


def test_count_must_be_positive() -> None:
    data = _base()
    data["entities"]["person"]["count"] = 0
    _expect_error(data, "person")


def test_error_messages_do_not_leak_loc_tuples() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["age"] = {
        "generation_type": "rule",
        "rule": "normal",
        "mean": 40,
        "std": -5,
    }
    text = _expect_error(data)
    # Human-readable prefix, not a pydantic loc tuple like ('entities', 'person', ...).
    assert "('entities'" not in text
    assert "entity 'person'" in text.lower()
    assert "field 'age'" in text.lower()


def test_multiple_errors_are_aggregated() -> None:
    data = _base()
    data["entities"]["email_message"]["relations"]["sender"]["entity"] = "ghost"
    data["entities"]["email_message"]["relations"]["recipient"]["constraint"] = "!= nobody"
    with pytest.raises(SchemaValidationError) as exc:
        load_schema_from_dict(data)
    assert len(exc.value.messages) >= 2


def test_unsupported_constraint_form_rejected() -> None:
    data = _base()
    data["entities"]["email_message"]["relations"]["recipient"]["constraint"] = "== sender"
    _expect_error(data, "email_message", "recipient")


def test_base_schema_is_valid() -> None:
    # Guard: the negative-test base must itself load cleanly.
    schema = load_schema_from_dict(copy.deepcopy(_base()))
    assert schema.entity_order() == ["person", "email_message"]
