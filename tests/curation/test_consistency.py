"""Unit tests for the rule-based consistency checker.

No embeddings or network here — the rule checker is pure string logic. Fields and
rows are hand-built so anchor detection, partial matching, and accent/case handling
are each asserted in isolation.
"""

from __future__ import annotations

from typing import Any

from sdg.curation.consistency import RuleConsistencyChecker
from sdg.schema.models import LLMField


def _field(context: list[Any], prompt: str = "write something") -> LLMField:
    """Build an ``llm`` field with the given context references."""
    return LLMField(generation_type="llm", prompt=prompt, context=context)


def _check(field: LLMField, value: str, row: dict, related=None):
    return RuleConsistencyChecker().check(field, value, row, related or {})


def test_name_anchor_present_passes() -> None:
    field = _field(["full_name"])
    row = {"full_name": "Ana García"}
    result = _check(field, "A note from Ana García about the order.", row)
    assert result.ok


def test_name_anchor_absent_fails_and_names_reference() -> None:
    field = _field(["full_name"])
    row = {"full_name": "Ana García"}
    result = _check(field, "A note about the order, no name here.", row)
    assert not result.ok
    assert "full_name" in result.reason


def test_partial_last_name_only_passes() -> None:
    # Referencing just the surname is still a correct reference to the person.
    field = _field(["full_name"])
    row = {"full_name": "Ana García"}
    assert _check(field, "García wrote in yesterday.", row).ok


def test_accent_insensitive_match() -> None:
    field = _field(["full_name"])
    row = {"full_name": "José"}
    assert _check(field, "Best regards, jose", row).ok


def test_case_insensitive_match() -> None:
    field = _field(["full_name"])
    row = {"full_name": "ANA"}
    assert _check(field, "Thanks, ana", row).ok


def test_non_anchor_field_is_never_checked() -> None:
    # A field with neither "name" nor an explicit anchor is not a consistency anchor,
    # so its absence from the text does not fail the row.
    field = _field(["topic"])
    row = {"topic": "Weather"}
    assert _check(field, "Completely unrelated text.", row).ok


def test_explicit_anchor_flag_on_non_name_field_present_passes() -> None:
    field = _field([{"field": "code", "consistency_anchor": True}])
    row = {"code": "ABC123"}
    assert _check(field, "Your reference abc123 is confirmed.", row).ok


def test_explicit_anchor_flag_on_non_name_field_absent_fails() -> None:
    field = _field([{"field": "code", "consistency_anchor": True}])
    row = {"code": "ABC123"}
    result = _check(field, "No reference in this message.", row)
    assert not result.ok
    assert "code" in result.reason


def test_cross_relation_name_anchor_uses_related_row() -> None:
    field = _field(["author.full_name"])
    row = {"author": "u-1"}
    related = {"author": {"full_name": "Ana García"}}
    assert _check(field, "Post by Ana García.", row, related).ok
    assert not _check(field, "Post by nobody in particular.", row, related).ok


def test_missing_structural_value_cannot_fail() -> None:
    # If the anchor's structural value is absent, there is nothing to contradict.
    field = _field(["full_name"])
    assert _check(field, "text with no name", {}).ok
