"""One test per schema validation rule, plus error-message-quality checks."""

import copy

import pytest

from schemaloom.schema import SchemaValidationError, load_schema_from_dict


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


# ---------------------------------------------------------------------------
# `when`: which rows an llm field applies to
# ---------------------------------------------------------------------------


def _with_status_and_condition(condition: object) -> dict:
    """Base schema plus a categorical `status` and a conditional llm field."""
    data = _base()
    fields = data["entities"]["email_message"]["fields"]
    fields["status"] = {
        "generation_type": "rule",
        "rule": "categorical",
        "choices": ["draft", "sent"],
        "weights": [0.5, 0.5],
    }
    fields["receipt"] = {
        "generation_type": "llm",
        "prompt": "Receipt for {subject}",
        "context": ["subject"],
        "when": condition,
    }
    return data


def test_condition_is_parsed_with_its_in_alias() -> None:
    schema = load_schema_from_dict(_with_status_and_condition({"field": "status", "in": ["sent"]}))

    condition = schema.entities["email_message"].fields["receipt"].when
    assert condition.field == "status"
    assert condition.values == ["sent"]
    assert condition.holds_for({"status": "sent"}) is True
    assert condition.holds_for({"status": "draft"}) is False
    assert condition.holds_for({}) is False  # missing value is not a match


def test_llm_field_without_a_condition_applies_to_every_row() -> None:
    schema = load_schema_from_dict(_base())

    assert schema.entities["email_message"].fields["subject"].when is None


def test_condition_on_an_unknown_field_is_rejected() -> None:
    _expect_error(
        _with_status_and_condition({"field": "ghost", "in": ["sent"]}),
        "'when' references field 'ghost'",
        "does not exist",
    )


def test_condition_on_the_field_itself_is_rejected() -> None:
    _expect_error(
        _with_status_and_condition({"field": "receipt", "in": ["sent"]}),
        "'when' cannot depend on the field itself",
    )


def test_condition_on_an_llm_field_is_rejected() -> None:
    """The deciding value must always exist; another llm field may itself be unset."""
    _expect_error(
        _with_status_and_condition({"field": "subject", "in": ["sent"]}),
        "'when' references field 'subject'",
        "generated by an llm",
    )


def test_condition_value_outside_the_categorical_choices_is_rejected() -> None:
    """A typo here would silently generate nothing at all — the worst failure mode."""
    _expect_error(
        _with_status_and_condition({"field": "status", "in": ["sent", "delivered"]}),
        "['delivered']",
        "choices",
    )


def test_condition_needs_at_least_one_value() -> None:
    _expect_error(_with_status_and_condition({"field": "status", "in": []}), "in")


def test_condition_may_name_a_non_categorical_field() -> None:
    """Only categorical targets can be checked against their choices; others still work."""
    data = _with_status_and_condition({"field": "attempts", "in": [1, 2]})
    data["entities"]["email_message"]["fields"]["attempts"] = {
        "generation_type": "rule",
        "rule": "uniform",
        "low": 1,
        "high": 3,
        "dtype": "int",
    }

    schema = load_schema_from_dict(data)

    assert schema.entities["email_message"].fields["receipt"].when.values == [1, 2]


def test_a_field_may_not_take_the_name_of_a_relation() -> None:
    """They are keys of the same row, so the field would replace the foreign key."""
    data = _base()
    data["entities"]["email_message"]["fields"]["sender"] = {
        "generation_type": "faker",
        "provider": "city",
    }
    _expect_error(data, "'email_message'", "'sender' is both a relation and a field")


def test_entities_may_not_differ_only_in_case() -> None:
    data = _base()
    data["entities"]["Person"] = copy.deepcopy(data["entities"]["person"])
    _expect_error(data, "Entities 'person' and 'Person' differ only in upper and lower case")


def test_columns_may_not_differ_only_in_case() -> None:
    """Relations count too: they are columns of the same table."""
    data = _base()
    field = {"generation_type": "faker", "provider": "name"}
    data["entities"]["person"]["fields"]["Full_Name"] = field
    data["entities"]["email_message"]["fields"]["Sender"] = field
    _expect_error(data, "'full_name' and 'Full_Name'", "'sender' and 'Sender'")


def test_the_first_field_may_not_have_a_condition() -> None:
    data = _with_status_and_condition({"field": "status", "in": ["sent"]})
    fields = data["entities"]["email_message"]["fields"]
    data["entities"]["email_message"]["fields"] = {"receipt": fields.pop("receipt"), **fields}
    _expect_error(data, "'receipt'", "identifies the row", "'when'")


def test_unknown_faker_provider_is_an_error() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["car"] = {
        "generation_type": "faker",
        "provider": "car_provider",
    }
    _expect_error(data, "'person'", "'car'", "unknown Faker provider 'car_provider'")


def test_unknown_locale_is_reported_once_for_the_schema() -> None:
    data = _base()
    data["locale"] = "xx_XX"
    text = _expect_error(data, "Schema locale: unknown Faker locale 'xx_XX'")
    assert len(text.splitlines()) == 1


def test_unknown_locale_of_a_field_is_an_error() -> None:
    data = _base()
    data["entities"]["person"]["fields"]["full_name"]["locale"] = "xx_XX"
    _expect_error(data, "'person'", "'full_name'", "unknown Faker locale 'xx_XX'")


@pytest.mark.parametrize("key", ["start", "end"])
def test_a_date_with_a_time_zone_is_an_error(key: str) -> None:
    window = {"start": "2024-01-01T00:00:00", "end": "2024-12-31T00:00:00"}
    data = _base()
    data["entities"]["person"]["fields"]["joined"] = {
        "generation_type": "rule",
        "rule": "datetime_distribution",
        **window,
        key: f"{window[key]}+02:00",
    }
    _expect_error(data, "'joined'", f"'{key}'", "no time zone", f"write {window[key]}")


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nan_and_infinity_are_errors(value: float) -> None:
    data = _base()
    data["entities"]["person"]["fields"]["score"] = {
        "generation_type": "rule",
        "rule": "normal",
        "mean": value,
        "std": 1.0,
    }
    _expect_error(data, "'score'", "'mean'", "finite")
