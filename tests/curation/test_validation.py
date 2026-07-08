"""Unit tests for the cheap field-validation gate.

One test per rule, with hand-built passing and failing values, so a regression in
any single rule is pinpointed without relying on the end-to-end pipeline (where
regeneration would mask it).
"""

from __future__ import annotations

import pytest

from sdg.curation.validation import (
    DEFAULT_META_COMMENTARY_PATTERNS,
    DEFAULT_PLACEHOLDER_PATTERNS,
    DEFAULT_TRAILING_COMMENTARY_PATTERNS,
    FieldValidator,
)


def _validator(**kwargs) -> FieldValidator:
    return FieldValidator(**kwargs)


def test_non_empty_value_passes() -> None:
    result = _validator().validate("A perfectly ordinary sentence.")
    assert result.ok
    assert result.reason is None


@pytest.mark.parametrize("value", ["", "   ", "\n\t ", None, 123])
def test_empty_or_non_string_value_fails(value: object) -> None:
    result = _validator().validate(value)
    assert not result.ok
    assert "empty" in result.reason


def test_value_over_max_length_fails() -> None:
    validator = _validator(max_length=10)
    result = validator.validate("this is definitely longer than ten")
    assert not result.ok
    assert "max length 10" in result.reason


def test_value_at_max_length_passes() -> None:
    validator = _validator(max_length=5)
    assert validator.validate("12345").ok


def test_embedded_newline_fails_only_when_single_line() -> None:
    validator = _validator()
    multiline = "Subject line\nsecond line"
    # Rejected when the field is single-line...
    single = validator.validate(multiline, single_line=True)
    assert not single.ok
    assert "single_line" in single.reason
    # ...but accepted when the field allows multiple lines.
    assert validator.validate(multiline, single_line=False).ok


def test_carriage_return_fails_single_line() -> None:
    result = _validator().validate("Subject\rmore", single_line=True)
    assert not result.ok


@pytest.mark.parametrize(
    "value",
    [
        "Sure, here is the email you asked for.",
        "Certainly! Here is a draft.",
        "Of course, happy to help.",
        "Absolutely. Here you go.",
        "Here's the subject line you wanted.",
        "Here is the body text.",
        "Here you go: the message.",
        "I can help you with that request.",
        "I can assist with drafting this.",
        "I'd be happy to write that for you.",
        "I would be happy to help.",
        "As an AI language model, I cannot browse.",
        "As a language model I lack opinions.",
        "Below is the requested email.",
        "The following is a suitable subject.",
    ],
)
def test_each_meta_commentary_pattern_fails(value: str) -> None:
    result = _validator().validate(value)
    assert not result.ok
    assert "meta-commentary" in result.reason


def test_meta_commentary_matches_behind_leading_quote() -> None:
    # Models sometimes wrap the leaked preamble in quotes.
    result = _validator().validate('"Sure, here is the text."')
    assert not result.ok


def test_meta_commentary_only_matches_at_start() -> None:
    # A legitimate value that merely contains the word "sure" mid-sentence is fine.
    assert _validator().validate("The client was not sure about the date.").ok


def test_meta_commentary_pattern_list_is_extensible() -> None:
    # A caller can supply their own patterns without touching the module.
    validator = _validator(meta_commentary_patterns=[r"greetings human"])
    assert not validator.validate("Greetings human, here is text.").ok
    # The defaults are not applied when a custom list is given.
    assert validator.validate("Sure, this now passes.").ok


def test_default_pattern_list_is_non_empty() -> None:
    assert len(DEFAULT_META_COMMENTARY_PATTERNS) > 0


def test_unfilled_placeholder_fails_with_clean_counterexample() -> None:
    # Failing case taken from real generation output: a fill-in-the-blank token
    # the model left behind instead of inventing a concrete detail.
    bad = _validator().validate("Please review the [Project Name] proposal by Friday.")
    assert not bad.ok
    assert "placeholder" in bad.reason
    # Passing case: the same sentence with the detail actually filled in.
    assert _validator().validate("Please review the Helios proposal by Friday.").ok


def test_markdown_artifact_prefix_fails_with_clean_counterexample() -> None:
    # Failing case from real output: a bold "**Subject:**" heading prefixing a field
    # the schema treats as plain text.
    bad = _validator().validate("**Subject:** Quarterly budget review")
    assert not bad.ok
    assert "markdown" in bad.reason
    # Passing case: the same content as plain text.
    assert _validator().validate("Quarterly budget review").ok


def test_trailing_commentary_fails_with_clean_counterexample() -> None:
    # Failing case from real output: a reflective "Note:" aside appended after the
    # signature, commenting on the email itself.
    bad = _validator().validate(
        "Thanks,\nDana\n\nNote: This is a draft; adjust the tone as needed."
    )
    assert not bad.ok
    assert "trailing meta-commentary" in bad.reason
    # Passing case: a normal signature with a legitimate "please note" aside that
    # does not describe the email itself.
    assert _validator().validate(
        "Please note the deadline is Friday.\n\nBest regards,\nDana"
    ).ok


def test_new_default_pattern_lists_are_non_empty() -> None:
    assert len(DEFAULT_PLACEHOLDER_PATTERNS) > 0
    assert len(DEFAULT_TRAILING_COMMENTARY_PATTERNS) > 0


def test_non_positive_max_length_rejected() -> None:
    with pytest.raises(ValueError):
        FieldValidator(max_length=0)
