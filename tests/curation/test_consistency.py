"""Unit tests for the rule-based consistency checker (pure string logic; anchoring is opt-in)."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from schemaloom.curation.consistency import RuleConsistencyChecker
from schemaloom.schema.models import LLMField


def _field(context: list[Any], prompt: str = "write something") -> LLMField:
    """Build an ``llm`` field with the given context references."""
    return LLMField(generation_type="llm", prompt=prompt, context=context)


def _anchor(field: str, relation: str | None = None) -> dict[str, Any]:
    """Build an explicit anchor context reference in dict form."""
    ref: dict[str, Any] = {"field": field, "consistency_anchor": True}
    if relation is not None:
        ref["relation"] = relation
    return ref


def _check(field: LLMField, value: str, row: dict, related=None):
    return RuleConsistencyChecker().check(field, value, row, related or {})


def test_anchor_present_passes() -> None:
    field = _field([_anchor("full_name")])
    row = {"full_name": "Ana García"}
    result = _check(field, "A note from Ana García about the order.", row)
    assert result.ok


def test_anchor_absent_fails_and_names_reference() -> None:
    field = _field([_anchor("full_name")])
    row = {"full_name": "Ana García"}
    result = _check(field, "A note about the order, no name here.", row)
    assert not result.ok
    assert "full_name" in result.reason


def test_partial_last_name_only_passes() -> None:
    # Referencing just the surname is still a correct reference to the person.
    field = _field([_anchor("full_name")])
    row = {"full_name": "Ana García"}
    assert _check(field, "García wrote in yesterday.", row).ok


def test_accent_insensitive_match() -> None:
    field = _field([_anchor("full_name")])
    row = {"full_name": "José"}
    assert _check(field, "Best regards, jose", row).ok


def test_case_insensitive_match() -> None:
    field = _field([_anchor("full_name")])
    row = {"full_name": "ANA"}
    assert _check(field, "Thanks, ana", row).ok


def test_name_like_field_without_flag_is_not_an_anchor() -> None:
    # Regression: a context field whose name contains "name" must NOT be checked
    # unless it is explicitly flagged. The value below omits the name entirely.
    field = _field(["full_name"])
    row = {"full_name": "Ana García"}
    assert _check(field, "A note about the order, no name here.", row).ok


def test_non_anchor_field_is_never_checked() -> None:
    # A field without an explicit anchor flag is never a consistency anchor, so its
    # absence from the text does not fail the row.
    field = _field(["topic"])
    row = {"topic": "Weather"}
    assert _check(field, "Completely unrelated text.", row).ok


def test_explicit_anchor_flag_on_non_name_field_present_passes() -> None:
    field = _field([_anchor("code")])
    row = {"code": "ABC123"}
    assert _check(field, "Your reference abc123 is confirmed.", row).ok


def test_explicit_anchor_flag_on_non_name_field_absent_fails() -> None:
    field = _field([_anchor("code")])
    row = {"code": "ABC123"}
    result = _check(field, "No reference in this message.", row)
    assert not result.ok
    assert "code" in result.reason


def test_cross_relation_anchor_uses_related_row() -> None:
    field = _field([_anchor("full_name", relation="author")])
    row = {"author": "u-1"}
    related = {"author": {"full_name": "Ana García"}}
    assert _check(field, "Post by Ana García.", row, related).ok
    assert not _check(field, "Post by nobody in particular.", row, related).ok


def test_missing_structural_value_cannot_fail() -> None:
    # If the anchor's structural value is absent, there is nothing to contradict.
    field = _field([_anchor("full_name")])
    assert _check(field, "text with no name", {}).ok


def test_an_anchor_that_cannot_be_resolved_is_reported_not_silently_skipped(caplog) -> None:
    """A quietly unenforced anchor is indistinguishable from one that passed."""
    field = _field([_anchor("full_name", relation="author")])

    with caplog.at_level(logging.INFO, logger="schemaloom.curation.consistency"):
        result = _check(field, "text naming nobody", {}, {})

    assert result.ok  # nothing to compare against, so the value still passes
    assert "anchor not enforced" in caplog.text
    assert "author.full_name" in caplog.text


_SENT = datetime(2024, 1, 11, 14, 49)


def test_wrong_weekdays_fail_and_the_reason_gives_the_real_ones() -> None:
    text = "It merges by Wednesday, January 15. Reply before Friday, January 18."
    result = _check(_field(["sent_at"]), text, {"sent_at": _SENT})
    assert not result.ok
    assert "2024-01-15 is a Monday" in result.reason
    assert "2024-01-18 is a Thursday" in result.reason


def test_right_weekdays_pass() -> None:
    text = "It merges by Monday, January 15."
    assert _check(_field(["sent_at"]), text, {"sent_at": _SENT}).ok


def test_weekdays_use_a_row_date_the_prompt_did_not_include() -> None:
    result = _check(_field(["topic"]), "See you Friday, January 18.", {"topic": "x", "at": _SENT})
    assert not result.ok


def test_weekdays_accept_any_date_in_the_context() -> None:
    row = {"opened": datetime(2023, 6, 1), "closed": datetime(2025, 6, 1)}
    text = "Opened on Thursday, June 1."  # right for 2023, wrong for 2025
    assert _check(_field(["opened", "closed"]), text, row).ok


def test_weekdays_without_any_date_are_left_alone() -> None:
    assert _check(_field(["topic"]), "See you Friday, January 18.", {"topic": "x"}).ok
