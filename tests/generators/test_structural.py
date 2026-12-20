"""Tests for deterministic structural generation."""

from __future__ import annotations

import unicodedata
from datetime import datetime

import numpy as np
import pytest

from schemaloom.generators import structural
from schemaloom.generators.structural import (
    StructuralGenerator,
    EmptyValueError,
    InvalidIdentifierError,
    NoParentRowsError,
    UnknownDerivationError,
    UnknownProviderError,
    UnsatisfiableConstraintError,
    register_derivation,
)
from schemaloom.schema import load_schema_from_dict

# ---------------------------------------------------------------------------
# Schema builders
# ---------------------------------------------------------------------------


def _person_schema(seed: int = 7, count: int = 5, extra_fields: dict | None = None) -> dict:
    """Return a simple single-entity schema dict."""
    fields = {
        "person_id": {"generation_type": "faker", "provider": "uuid4"},
        "full_name": {"generation_type": "faker", "provider": "name"},
        "age": {"generation_type": "rule", "rule": "normal", "mean": 40, "std": 10},
    }
    if extra_fields:
        fields.update(extra_fields)
    return {
        "name": "people",
        "seed": seed,
        "entities": {"person": {"count": count, "fields": fields}},
    }


def _relational_schema(person_count: int = 5, message_count: int = 50, seed: int = 11) -> dict:
    """Return a two-entity schema with a `!=` relation constraint."""
    return {
        "name": "messages",
        "seed": seed,
        "entities": {
            "person": {
                "count": person_count,
                "fields": {
                    "person_id": {"generation_type": "faker", "provider": "uuid4"},
                    "full_name": {"generation_type": "faker", "provider": "name"},
                },
            },
            "message": {
                "count": message_count,
                "relations": {
                    "sender": {"entity": "person"},
                    "recipient": {"entity": "person", "constraint": "!= sender"},
                },
                "fields": {
                    "message_id": {"generation_type": "faker", "provider": "uuid4"},
                    "note": {
                        "generation_type": "llm",
                        "prompt": "Write a note from {sender.full_name}.",
                        "context": ["sender.full_name"],
                    },
                },
            },
        },
    }


def _gen(schema_dict: dict, seed: int | None = None) -> StructuralGenerator:
    return StructuralGenerator(load_schema_from_dict(schema_dict), seed=seed)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


def test_same_seed_is_byte_identical():
    schema = _relational_schema()
    assert _gen(schema).generate_all() == _gen(schema).generate_all()


def test_generate_is_idempotent_across_calls():
    gen = _gen(_relational_schema())
    assert gen.generate_all() == gen.generate_all()


def test_different_seeds_differ():
    schema = _person_schema()
    a = _gen(schema, seed=1).generate_all()
    b = _gen(schema, seed=2).generate_all()
    assert a != b


def test_seed_isolation_when_adding_a_field():
    """Adding a new field must not change the values of existing fields."""
    base = _person_schema(seed=99, count=8)
    extended = _person_schema(
        seed=99,
        count=8,
        extra_fields={"score": {"generation_type": "rule", "rule": "uniform", "low": 0, "high": 1}},
    )
    base_rows = _gen(base).generate_all()["person"]
    extended_rows = _gen(extended).generate_all()["person"]

    for original, grown in zip(base_rows, extended_rows, strict=True):
        for field in ("person_id", "full_name", "age"):
            assert original[field] == grown[field]
        assert "score" in grown  # the new field is present, but did not perturb others


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------


def test_uniform_respects_bounds():
    schema = _person_schema(
        count=1000,
        extra_fields={
            "score": {"generation_type": "rule", "rule": "uniform", "low": -3, "high": 8}
        },
    )
    rows = _gen(schema).generate_all()["person"]
    assert all(-3 <= r["score"] < 8 for r in rows)


def test_categorical_only_emits_declared_choices():
    choices = ["red", "green", "blue"]
    schema = _person_schema(
        count=500,
        extra_fields={
            "colour": {
                "generation_type": "rule",
                "rule": "categorical",
                "choices": choices,
                "weights": [0.5, 0.3, 0.2],
            }
        },
    )
    rows = _gen(schema).generate_all()["person"]
    seen = {r["colour"] for r in rows}
    assert seen <= set(choices)
    assert seen == set(choices)  # all choices appear over a large sample


def test_normal_matches_requested_shape():
    schema = _person_schema(
        count=4000,
        extra_fields={
            "height": {"generation_type": "rule", "rule": "normal", "mean": 100, "std": 5}
        },
    )
    values = [r["height"] for r in _gen(schema).generate_all()["person"]]
    sample_mean = sum(values) / len(values)
    assert abs(sample_mean - 100) < 1.0


def test_normal_int_dtype_yields_whole_numbers_respecting_shape():
    schema = _person_schema(
        count=4000,
        extra_fields={
            "age": {
                "generation_type": "rule",
                "rule": "normal",
                "mean": 42,
                "std": 12,
                "dtype": "int",
            }
        },
    )
    ages = [r["age"] for r in _gen(schema).generate_all()["person"]]
    # Every sampled value is an exact integer, never a float such as 55.66.
    assert all(isinstance(a, int) for a in ages)
    # Rounding to nearest must not shift the distribution's centre.
    assert abs(sum(ages) / len(ages) - 42) < 1.0


def test_uniform_int_dtype_yields_whole_numbers_within_bounds():
    schema = _person_schema(
        count=2000,
        extra_fields={
            "score": {
                "generation_type": "rule",
                "rule": "uniform",
                "low": 0,
                "high": 10,
                "dtype": "int",
            }
        },
    )
    scores = [r["score"] for r in _gen(schema).generate_all()["person"]]
    assert all(isinstance(s, int) for s in scores)
    # Round-to-nearest of a [0, 10) draw stays within [0, 10].
    assert all(0 <= s <= 10 for s in scores)
    assert {s for s in scores} - set(range(11)) == set()


def test_uniform_int_dtype_floor_never_rounds_up():
    schema = _person_schema(
        count=2000,
        extra_fields={
            "score": {
                "generation_type": "rule",
                "rule": "uniform",
                "low": 0,
                "high": 10,
                "dtype": "int",
                "round": "floor",
            }
        },
    )
    scores = [r["score"] for r in _gen(schema).generate_all()["person"]]
    assert all(isinstance(s, int) for s in scores)
    # Flooring a [0, 10) draw can never reach 10.
    assert all(0 <= s <= 9 for s in scores)


def test_datetime_respects_bounds_and_hours_peak_bias():
    start = "2024-01-01T00:00:00"
    end = "2024-06-30T23:59:59"
    peak = [9, 10, 11]
    schema = {
        "name": "events",
        "seed": 3,
        "entities": {
            "event": {
                "count": 3000,
                "fields": {
                    "at": {
                        "generation_type": "rule",
                        "rule": "datetime_distribution",
                        "start": start,
                        "end": end,
                        "hours_peak": peak,
                    }
                },
            }
        },
    }
    rows = _gen(schema).generate_all()["event"]
    low = datetime.fromisoformat(start)
    high = datetime.fromisoformat(end)
    assert all(low <= r["at"] <= high for r in rows)

    peak_fraction = sum(1 for r in rows if r["at"].hour in peak) / len(rows)
    # Uniform would give 3/24 = 0.125; the peak weighting must lift this clearly.
    assert peak_fraction > 0.30


def test_datetime_weekday_bias_is_observable():
    schema = {
        "name": "events",
        "seed": 5,
        "entities": {
            "event": {
                "count": 3000,
                "fields": {
                    "at": {
                        "generation_type": "rule",
                        "rule": "datetime_distribution",
                        "start": "2024-01-01T00:00:00",
                        "end": "2024-12-31T23:59:59",
                        # Only weekdays; weekend weight zero.
                        "weekday_bias": [0.2, 0.2, 0.2, 0.2, 0.2, 0.0, 0.0],
                    }
                },
            }
        },
    }
    rows = _gen(schema).generate_all()["event"]
    weekend = sum(1 for r in rows if r["at"].weekday() >= 5)
    assert weekend == 0


# ---------------------------------------------------------------------------
# Derived fields
# ---------------------------------------------------------------------------


def _derived_email_schema(seed: int = 4, name: str = "Ana García") -> dict:
    return {
        "name": "contacts",
        "seed": seed,
        "entities": {
            "person": {
                "count": 3,
                "fields": {
                    "full_name": {
                        "generation_type": "rule",
                        "rule": "categorical",
                        "choices": [name],
                        "weights": [1.0],
                    },
                    "email": {
                        "generation_type": "rule",
                        "rule": "derived",
                        "from": ["full_name"],
                    },
                },
            }
        },
    }


@pytest.mark.parametrize(
    ("name", "expected_local"),
    [
        ("Ana García", "ana.garcia"),
        ("José Martínez", "jose.martinez"),
        ("Katherine Valdez", "katherine.valdez"),
    ],
)
def test_derive_email_local_part_is_built_from_the_source_name(name, expected_local):
    """The derived email must correspond to the name, not be an unrelated address."""
    rows = _gen(_derived_email_schema(name=name)).generate_all()["person"]
    for row in rows:
        local, _, domain = row["email"].partition("@")
        # Correspondence, not merely a valid-email shape: the local part is the name.
        assert local == expected_local
        assert domain  # a real (free-provider) faker domain
        # No non-ASCII survives normalisation.
        assert row["email"] == unicodedata.normalize("NFKD", row["email"])
        assert row["email"].isascii()


def test_derive_email_is_deterministic_per_seed():
    a = _gen(_derived_email_schema(seed=8)).generate_all()["person"]
    b = _gen(_derived_email_schema(seed=8)).generate_all()["person"]
    assert [r["email"] for r in a] == [r["email"] for r in b]


def test_register_derivation_is_extensible():
    register_derivation("shout", lambda row, fields, fake: str(row[fields[0]]).upper())
    schema = {
        "name": "loud",
        "seed": 1,
        "entities": {
            "person": {
                "count": 2,
                "fields": {
                    "full_name": {
                        "generation_type": "rule",
                        "rule": "categorical",
                        "choices": ["quiet name"],
                        "weights": [1.0],
                    },
                    "shout": {
                        "generation_type": "rule",
                        "rule": "derived",
                        "from": ["full_name"],
                    },
                },
            }
        },
    }
    rows = _gen(schema).generate_all()["person"]
    assert all(r["shout"] == "QUIET NAME" for r in rows)


# ---------------------------------------------------------------------------
# Relations
# ---------------------------------------------------------------------------


def test_foreign_keys_reference_existing_target_rows():
    data = _gen(_relational_schema(person_count=6, message_count=200)).generate_all()
    person_ids = {p["person_id"] for p in data["person"]}
    for message in data["message"]:
        assert message["sender"] in person_ids
        assert message["recipient"] in person_ids


def test_inequality_constraint_is_never_violated():
    data = _gen(_relational_schema(person_count=4, message_count=500)).generate_all()
    assert all(m["sender"] != m["recipient"] for m in data["message"])


def test_unsatisfiable_inequality_raises_at_construction():
    schema = _relational_schema(person_count=1, message_count=10)
    with pytest.raises(UnsatisfiableConstraintError) as exc:
        _gen(schema)
    message = str(exc.value)
    assert "recipient" in message
    assert "sender" in message
    assert "person" in message


def _keep(schema_dict: dict, kept: int) -> list[dict]:
    """Generate in batches, keeping only the last ``kept`` persons; return the messages."""
    accepted: dict[str, list[dict]] = {"person": [], "message": []}
    persons = schema_dict["entities"]["person"]["count"]
    seen = 0
    for entity, batch in _gen(schema_dict).iter_batches(batch_size=4, accepted=accepted):
        for row in batch:
            if entity == "person":
                seen += 1
                if seen <= persons - kept:
                    continue
            accepted[entity].append(row)
    person_ids = {row["person_id"] for row in accepted["person"]}
    assert len(person_ids) == kept
    for message in accepted["message"]:
        assert {message["sender"], message["recipient"]} <= person_ids
        assert message["sender"] != message["recipient"]
    return accepted["message"]


def test_foreign_keys_only_point_at_the_rows_the_caller_kept():
    messages = _keep(_relational_schema(person_count=10, message_count=100), kept=3)
    assert len(messages) == 100
    assert len({message["sender"] for message in messages}) == 3


def test_keeping_every_row_changes_nothing():
    schema = _relational_schema(person_count=10, message_count=100)
    assert _keep(schema, kept=10) == _gen(schema).generate_all()["message"]


def test_children_without_any_kept_parent_stop_with_both_names():
    with pytest.raises(NoParentRowsError, match=r"'message'.*'sender'.*'person'.*all 10"):
        _keep(_relational_schema(person_count=10), kept=0)


def test_an_inequality_with_one_kept_parent_says_how_many_were_kept():
    with pytest.raises(UnsatisfiableConstraintError, match=r"'recipient'.*only 1 of the 10"):
        _keep(_relational_schema(person_count=10), kept=1)


def _with_person_id(field: dict) -> dict:
    schema = _relational_schema(person_count=5, message_count=5)
    schema["entities"]["person"]["fields"]["person_id"] = field
    return schema


_TWO_VALUES = {
    "generation_type": "rule",
    "rule": "categorical",
    "choices": ["a", "b"],
    "weights": [0.5, 0.5],
}


def test_an_identifier_that_repeats_stops_the_run():
    with pytest.raises(InvalidIdentifierError, match=r"'person'.*'person_id'.*repeats the value"):
        _gen(_with_person_id(_TWO_VALUES)).generate_all()


def test_an_identifier_that_is_empty_stops_the_run():
    empty = {"generation_type": "faker", "provider": "pyobject"}
    with pytest.raises(EmptyValueError, match="gave no value in 10 attempts"):
        _gen(_with_person_id(empty)).generate_all()


def test_a_derived_identifier_that_is_empty_stops_the_run():
    register_derivation("person_id", lambda row, fields, fake: None)
    empty = {"generation_type": "rule", "rule": "derived", "from": ["full_name"]}
    with pytest.raises(InvalidIdentifierError, match="row 1 is empty"):
        _gen(_with_person_id(empty)).generate_all()


def test_a_typed_faker_field_is_drawn_again_when_it_comes_out_empty(monkeypatch):
    values = iter([None, None, "Lyon", "Turin"])
    monkeypatch.setattr("faker.providers.address.Provider.city", lambda self: next(values))
    city = {"city": {"generation_type": "faker", "provider": "city"}}
    rows = _gen(_person_schema(count=2, extra_fields=city)).generate_all()["person"]
    assert [row["city"] for row in rows] == ["Lyon", "Turin"]


def test_a_typed_faker_field_that_stays_empty_stops_the_run(monkeypatch):
    monkeypatch.setattr("faker.providers.address.Provider.city", lambda self: None)
    city = {"city": {"generation_type": "faker", "provider": "city"}}
    with pytest.raises(EmptyValueError, match=r"'person'.*'city'.*10 attempts"):
        _gen(_person_schema(extra_fields=city)).generate_all()


def test_an_untyped_faker_field_may_be_empty():
    maybe = {"maybe": {"generation_type": "faker", "provider": "pyobject"}}
    rows = _gen(_person_schema(extra_fields=maybe)).generate_all()["person"]
    assert all(row["maybe"] is None for row in rows)


def test_a_first_field_nothing_points_at_may_repeat():
    schema = _with_person_id(_TWO_VALUES)
    del schema["entities"]["message"]
    assert len(_gen(schema).generate_all()["person"]) == 5


# ---------------------------------------------------------------------------
# LLM fields and row shape
# ---------------------------------------------------------------------------


def test_llm_fields_are_none_and_keep_their_position():
    data = _gen(_relational_schema()).generate_all()
    message = data["message"][0]
    keys = list(message)
    # Relations first (declaration order), then fields in declaration order.
    assert keys == ["sender", "recipient", "message_id", "note"]
    assert message["note"] is None


# ---------------------------------------------------------------------------
# Batch iterator
# ---------------------------------------------------------------------------


def test_batch_iterator_matches_generate_all():
    schema = _relational_schema(person_count=5, message_count=23)
    gen = _gen(schema)
    whole = gen.generate_all()

    streamed: dict[str, list] = {name: [] for name in whole}
    batch_sizes: dict[str, list[int]] = {name: [] for name in whole}
    for entity, batch in gen.iter_batches(batch_size=7):
        streamed[entity].extend(batch)
        batch_sizes[entity].append(len(batch))

    assert streamed == whole
    # Batches never exceed the requested size.
    assert all(size <= 7 for sizes in batch_sizes.values() for size in sizes)


def test_batch_size_must_be_positive():
    gen = _gen(_person_schema())
    with pytest.raises(ValueError):
        list(gen.iter_batches(batch_size=0))


# ---------------------------------------------------------------------------
# Fail-fast construction
# ---------------------------------------------------------------------------


def test_unknown_faker_provider_fails_at_construction():
    schema = _person_schema(
        extra_fields={"weird": {"generation_type": "faker", "provider": "definitely_not_real"}}
    )
    with pytest.raises(UnknownProviderError):
        _gen(schema)


def test_unknown_derivation_fails_at_construction():
    schema = {
        "name": "x",
        "seed": 1,
        "entities": {
            "person": {
                "count": 2,
                "fields": {
                    "full_name": {"generation_type": "faker", "provider": "name"},
                    "unregistered_kind": {
                        "generation_type": "rule",
                        "rule": "derived",
                        "from": ["full_name"],
                    },
                },
            }
        },
    }
    with pytest.raises(UnknownDerivationError) as excinfo:
        _gen(schema)

    # The reader needs the culprit, what would work instead, and how to add their own.
    message = str(excinfo.value)
    assert "'person'" in message and "'unregistered_kind'" in message
    assert "registered: email" in message
    assert "schemaloom.generators.register_derivation('unregistered_kind', fn)" in message


def test_schema_locale_applies_to_every_faker_field():
    """Declaring the locale once is what keeps a dataset from coming out half-translated."""
    schema = _person_schema()
    schema["entities"]["person"]["fields"]["full_name"] = {
        "generation_type": "faker",
        "provider": "name",
    }
    localised = {**schema, "locale": "es_ES"}

    default_names = [r["full_name"] for r in _gen(schema).generate_all()["person"]]
    spanish_names = [r["full_name"] for r in _gen(localised).generate_all()["person"]]

    assert default_names != spanish_names
    # Same schema, same seed: the locale is the only thing that moved, and it is stable.
    assert spanish_names == [r["full_name"] for r in _gen(localised).generate_all()["person"]]


def test_field_locale_overrides_the_schema_locale():
    schema = _person_schema()
    schema["locale"] = "es_ES"
    schema["entities"]["person"]["fields"]["full_name"] = {
        "generation_type": "faker",
        "provider": "name",
        "locale": "fr_FR",
    }
    french = [r["full_name"] for r in _gen(schema).generate_all()["person"]]

    schema_wide = dict(schema)
    schema_wide["entities"] = {
        "person": {
            **schema["entities"]["person"],
            "fields": {
                **schema["entities"]["person"]["fields"],
                "full_name": {"generation_type": "faker", "provider": "name"},
            },
        }
    }
    assert french != [r["full_name"] for r in _gen(schema_wide).generate_all()["person"]]


def test_unknown_schema_locale_fails_at_construction():
    schema = _person_schema()
    schema["locale"] = "not_a_locale"
    with pytest.raises(UnknownProviderError, match="not_a_locale"):
        _gen(schema)


def test_locale_aware_faker_is_deterministic():
    schema = _person_schema()
    schema["entities"]["person"]["fields"]["full_name"] = {
        "generation_type": "faker",
        "provider": "name",
        "locale": "es_ES",
    }
    a = _gen(schema).generate_all()["person"]
    b = _gen(schema).generate_all()["person"]
    assert [r["full_name"] for r in a] == [r["full_name"] for r in b]


# ---------------------------------------------------------------------------
# Derived dtype
# ---------------------------------------------------------------------------


def _derived_value(monkeypatch, returned, dtype):
    """Generate one row whose ``value`` field is computed as ``returned``."""
    monkeypatch.setattr(structural, "_DERIVATIONS", dict(structural._DERIVATIONS))
    register_derivation("value", lambda row, fields, fake: returned)
    field = {"generation_type": "rule", "rule": "derived", "from": ["base"]}
    if dtype is not None:
        field["dtype"] = dtype
    schema = {
        "name": "typed",
        "seed": 1,
        "entities": {
            "item": {
                "count": 1,
                "fields": {
                    "base": {"generation_type": "faker", "provider": "word"},
                    "value": field,
                },
            }
        },
    }
    return _gen(schema).generate_all()["item"][0]["value"]


@pytest.mark.parametrize(
    ("returned", "dtype", "expected"),
    [
        (2.5, "float", 2.5),
        (3, "float", 3.0),
        (np.float64(2.5), "float", 2.5),
        (np.int64(3), "int", 3),
        (True, "bool", True),
        ("x", "string", "x"),
        (datetime(2024, 1, 2), "datetime", datetime(2024, 1, 2)),
        (None, "int", None),
        (2.5, None, 2.5),
    ],
)
def test_derived_value_matches_its_dtype(monkeypatch, returned, dtype, expected):
    value = _derived_value(monkeypatch, returned, dtype)
    assert value == expected
    assert type(value) is type(expected)


@pytest.mark.parametrize(
    ("returned", "dtype"),
    [(2.5, "int"), (True, "int"), (True, "float"), ("3", "int"), (3, "string"), (1, "bool")],
)
def test_derived_value_of_another_type_is_reported(monkeypatch, returned, dtype):
    with pytest.raises(structural.DerivationTypeError, match="'item', field 'value'") as excinfo:
        _derived_value(monkeypatch, returned, dtype)
    assert f"dtype {dtype!r}" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Formulas
# ---------------------------------------------------------------------------


def _formula_schema(formula, dtype, provider="word"):
    rule = {"generation_type": "rule", "rule": "uniform", "low": 1, "high": 9}
    derived = {"generation_type": "rule", "rule": "derived", "formula": formula, "dtype": dtype}
    fields = {
        "label": {"generation_type": "faker", "provider": provider},
        "total": derived,
        "price": rule,
        "qty": {**rule, "dtype": "int"},
    }
    return {"name": "shop", "seed": 1, "entities": {"item": {"count": 20, "fields": fields}}}


def test_a_formula_needs_no_registered_derivation():
    rows = _gen(_formula_schema("round(price * qty, 2)", "float")).generate_all()["item"]
    assert all(row["total"] == round(row["price"] * row["qty"], 2) for row in rows)
    assert list(rows[0]) == ["label", "total", "price", "qty"]


def test_a_formula_wins_over_a_derivation_of_the_same_name(monkeypatch):
    monkeypatch.setattr(structural, "_DERIVATIONS", {"total": lambda row, fields, fake: -1.0})
    rows = _gen(_formula_schema("price", "float")).generate_all()["item"]
    assert all(row["total"] > 0 for row in rows)


def test_a_formula_that_fails_on_a_row_names_the_field_and_its_inputs():
    with pytest.raises(structural.FormulaEvaluationError) as excinfo:
        _gen(_formula_schema("price / (qty - qty)", "float")).generate_all()
    assert "'item', field 'total'" in str(excinfo.value)
    assert "division by zero" in str(excinfo.value) and "'qty': " in str(excinfo.value)
