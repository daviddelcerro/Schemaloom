"""Tests for prompt-context interpolation (``build_prompt``)."""

from __future__ import annotations

import pytest

from sdg.generators.context import PromptContextError, build_prompt
from sdg.schema.models import LLMField


def _llm_field(prompt: str, context: list[str]) -> LLMField:
    """Build an ``LLMField`` (context strings are parsed into ``ContextRef`` objects)."""
    return LLMField(generation_type="llm", prompt=prompt, context=context)


def test_same_entity_reference_is_interpolated() -> None:
    field = _llm_field("Write a bio for {full_name}, aged {age}.", ["full_name", "age"])
    row = {"full_name": "Ada Lovelace", "age": 36}

    result = build_prompt(field, row, related_rows={})

    assert result == "Write a bio for Ada Lovelace, aged 36."


def test_cross_relation_reference_is_interpolated() -> None:
    field = _llm_field("A note from {sender.full_name} to a friend.", ["sender.full_name"])
    row = {"sender": "person-1"}
    related = {"sender": {"full_name": "Grace Hopper"}}

    result = build_prompt(field, row, related)

    assert result == "A note from Grace Hopper to a friend."


def test_field_can_reference_an_earlier_llm_field() -> None:
    # ``bio`` was generated earlier in field order and is now present on the row.
    field = _llm_field("Summarise: {bio} (name: {full_name}).", ["bio", "full_name"])
    row = {"full_name": "Alan Turing", "bio": "A pioneering computer scientist."}

    result = build_prompt(field, row, related_rows={})

    assert result == "Summarise: A pioneering computer scientist. (name: Alan Turing)."


def test_literal_braces_without_a_matching_ref_are_left_untouched() -> None:
    field = _llm_field("Return JSON like {example} for {full_name}.", ["full_name"])
    row = {"full_name": "Edsger Dijkstra"}

    result = build_prompt(field, row, related_rows={})

    assert result == "Return JSON like {example} for Edsger Dijkstra."


def test_missing_same_entity_value_raises_internal_error() -> None:
    field = _llm_field("Bio for {full_name}.", ["full_name"])

    with pytest.raises(PromptContextError) as exc:
        build_prompt(field, row={}, related_rows={})

    assert "full_name" in str(exc.value)


def test_none_value_raises_internal_error_not_empty_string() -> None:
    # An ``llm`` dependency not yet generated is still ``None``; interpolating "" would
    # hide the ordering bug, so this must raise instead.
    field = _llm_field("Summarise: {bio}.", ["bio"])

    with pytest.raises(PromptContextError):
        build_prompt(field, row={"bio": None}, related_rows={})


def test_missing_relation_target_raises_internal_error() -> None:
    field = _llm_field("From {sender.full_name}.", ["sender.full_name"])

    with pytest.raises(PromptContextError) as exc:
        build_prompt(field, row={"sender": "person-1"}, related_rows={})

    assert "sender" in str(exc.value)


def test_no_rejected_values_leaves_prompt_untouched() -> None:
    # The baseline (first-attempt) path passes no rejected values: no negative block.
    field = _llm_field("Bio for {full_name}.", ["full_name"])
    row = {"full_name": "Ada Lovelace"}

    result = build_prompt(field, row, related_rows={})

    assert result == "Bio for Ada Lovelace."
    assert "Rejected attempt" not in result


def test_rejected_values_are_appended_as_negative_context() -> None:
    field = _llm_field("Bio for {full_name}.", ["full_name"])
    row = {"full_name": "Ada Lovelace"}

    result = build_prompt(
        field,
        row,
        related_rows={},
        rejected_values=["first bad bio", "second bad bio"],
        rejection_reason="near-duplicate of an earlier accepted value",
    )

    # The interpolated template stays intact and the concrete rejected text is named.
    assert result.startswith("Bio for Ada Lovelace.")
    assert "first bad bio" in result
    assert "second bad bio" in result
    assert "near-duplicate of an earlier accepted value" in result
