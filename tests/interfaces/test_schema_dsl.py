"""Tests for the ``GET /schema/dsl`` DSL-catalog endpoint (:mod:`sdg.interfaces.api`).

The endpoint introspects the real field models in :mod:`sdg.schema.models`, so these
tests assert the response reflects those models by construction: they would fail if a
rule type were added, removed, or renamed and the introspection silently broke, rather
than passing on a hand-maintained copy that had gone stale.
"""

from __future__ import annotations

from typing import Any, get_args

from fastapi.testclient import TestClient

import sdg.interfaces.api as api_module
from sdg.schema.models import FieldDef


def _catalog() -> dict[str, Any]:
    with TestClient(api_module.app) as client:
        response = client.get("/schema/dsl")
    assert response.status_code == 200
    return response.json()


def _field(tag_body: dict[str, Any], name: str) -> dict[str, Any]:
    return next(f for f in tag_body["fields"] if f["name"] == name)


def test_catalog_tags_match_the_real_discriminated_union() -> None:
    """The catalog's tag set is exactly the union's tag set — no more, no less.

    This is the anti-drift guard: rename or drop a tagged rule model in schema.models
    and this assertion fails, because both sides derive from the same union.
    """
    body = _catalog()
    union_type, _discriminator = get_args(FieldDef)
    expected_tags = {get_args(member)[1].tag for member in get_args(union_type)}
    assert set(body["tags"]) == expected_tags


def test_normal_rule_exposes_mean_and_std_fields() -> None:
    body = _catalog()
    normal = body["tags"]["normal"]
    names = {f["name"] for f in normal["fields"]}
    # mean/std are the defining members of the normal distribution rule; if introspection
    # broke or the model changed, this pins the failure to a concrete, meaningful field.
    assert {"mean", "std"} <= names

    mean = _field(normal, "mean")
    assert mean["type"] == "float"
    assert mean["required"] is True
    # phase 1 left the rule members' descriptions unset: they must surface as null.
    assert mean["description"] is None

    # The discriminator itself is introspected and, per phase 1, still lacks a description.
    rule = _field(normal, "rule")
    assert rule["required"] is True
    assert rule["description"] is None


def test_faker_provider_is_marked_open_and_locale_is_optional() -> None:
    body = _catalog()
    faker = body["tags"]["faker"]

    provider = _field(faker, "provider")
    assert provider["type"] == "string"
    assert provider["closed_list"] is False

    locale = _field(faker, "locale")
    assert locale["required"] is False
    # Non-rule fields carried descriptions over from their docstrings in phase 1.
    assert locale["description"]


def test_derived_rule_uses_the_from_alias_and_carries_descriptions() -> None:
    body = _catalog()
    derived = body["tags"]["derived"]
    names = {f["name"] for f in derived["fields"]}
    # The DSL key is the alias ``from``, not the Python attribute ``from_fields``.
    assert "from" in names
    assert "from_fields" not in names

    from_field = _field(derived, "from")
    assert from_field["type"] == "list"
    assert from_field["required"] is True
    # derived is the one rule whose members phase 1 described.
    assert from_field["description"]


def test_field_object_shape_and_constraint_grammar_note() -> None:
    body = _catalog()
    assert set(body) == {"tags", "constraint_grammar"}

    llm_prompt = _field(body["tags"]["llm"], "prompt")
    assert set(llm_prompt) == {"name", "type", "required", "description"}

    grammar = body["constraint_grammar"]
    assert grammar["supported"] == ["!= <relation_name>"]
    assert "!=" in grammar["note"]
