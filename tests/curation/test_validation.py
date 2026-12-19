"""Unit tests for the cheap field-validation gate, one test per rule."""

from __future__ import annotations

import pytest

from schemaloom.curation.validation import (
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


@pytest.mark.parametrize(
    "value",
    [
        "Absolutely love this kettle, best purchase this year.",
        "Absolutely! Would buy again.",
        "Of course the battery died after a week.",
        "Sure, it is cheap, but it works.",
        "Certainly the best meal of the trip.",
        "Here's the thing: it leaks.",
        "I can help your team ship faster.",
        "I'd be happy to recommend this hotel.",
        "As an AI engineer, I have led two launches.",
    ],
)
def test_ordinary_openers_are_not_meta_commentary(value: str) -> None:
    assert _validator().validate(value).ok


@pytest.mark.parametrize(
    "value",
    [
        "Sure here's a review.",
        "Of course! I'd be happy to write that.",
        "Absolutely \u2014 here is the text.",
        "Here\u2019s the message you asked for.",
        "As an AI, I cannot have opinions.",
    ],
)
def test_meta_commentary_variants_fail(value: str) -> None:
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


@pytest.mark.parametrize(
    "value",
    [
        "See ticket [ENG-12] for details.",
        "As shown before [3], the effect holds [4, 5].",
        "[2024-03-06] Restarted the service.",
        "[ERROR] Connection refused.",
        "They wrote 'recieve' [sic].",
        "It fails when items[i] is empty.",
    ],
)
def test_ordinary_brackets_are_not_placeholders(value: str) -> None:
    assert _validator().validate(value).ok


@pytest.mark.parametrize(
    "slot", ["[Date]", "[insert date]", "[YOUR NAME]", "[Name 1]", "[Nombre del proyecto]"]
)
def test_placeholder_slots_fail_next_to_ordinary_brackets(slot: str) -> None:
    result = _validator().validate(f"Ticket [ENG-12] is assigned to {slot}.")
    assert not result.ok
    assert "placeholder" in result.reason


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("subject", "Subject: Budget review"),
        ("subject", "Subject line: Budget review"),
        ("subject", "Subject line generation"),
        ("subject", '"Subject line"'),
        ("email_subject", "Subject: Budget review"),
        ("review_text", "Review text: Loved it."),
        ("título", "Título: El faro"),
    ],
)
def test_field_name_echo_fails(field_name: str, value: str) -> None:
    result = _validator().validate(value, field_name=field_name)
    assert not result.ok
    assert "echoes the field name" in result.reason


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("subject", "Subject matter experts needed on Friday"),
        ("subject", "Engineering update: sprint review"),
        ("review_text", "Great kettle: boils fast."),
        ("bug_summary", "Bug: the export button does nothing"),
    ],
)
def test_field_name_in_ordinary_text_passes(field_name: str, value: str) -> None:
    assert _validator().validate(value, field_name=field_name).ok


def test_field_name_echo_needs_the_field_name() -> None:
    assert _validator().validate("Subject: Budget review").ok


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
    assert _validator().validate("Please note the deadline is Friday.\n\nBest regards,\nDana").ok


def test_new_default_pattern_lists_are_non_empty() -> None:
    assert len(DEFAULT_PLACEHOLDER_PATTERNS) > 0
    assert len(DEFAULT_TRAILING_COMMENTARY_PATTERNS) > 0


def test_non_positive_max_length_rejected() -> None:
    with pytest.raises(ValueError):
        FieldValidator(max_length=0)


@pytest.mark.parametrize(
    "value",
    [
        "Here is my feedback on the hotel.",
        "Here is New York as I remember it.",
        "Here is the plan:\n\n- Ship on Friday\n- Rest on Monday",
        "Below is average for the price.",
        "Below is the valley, covered in fog.",
        "The following is based on two visits.",
        "I can help with this from day one.",
        "I'd be happy to help with the migration next week.",
        "Absolutely happy to help them again.",
        "Claro que volver\u00e9, aqu\u00ed se come bien.",
        "Let me know if you'd like me to send the report.",
        "Let me know if you'd like me to adjust the schedule.",
        "Feel free to edit the shared doc before Friday.",
        "Restart the router. I hope this helps.",
        "Note: this offer ends Friday.",
        "I'm sorry, but I can't offer a refund after 30 days.",
        "I can't help thinking about that meal.",
        "See [the guide](https://example.com/guide).",
        "- [x] Book the room\n- [ ] Send the agenda",
        "GET /users/{id} returns 500.",
        '"Great," she said, and "goodbye" a minute later.',
    ],
)
def test_ordinary_text_passes(value: str) -> None:
    result = _validator().validate(value)
    assert result.ok, result.reason


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("Here is the email you asked for.", "meta-commentary"),
        ("Here is a professional email:\n\nHi Ana,", "meta-commentary"),
        ("Claro, aqu\u00ed tienes el correo:\n\nHola Ana,", "meta-commentary"),
        ("\u00a1Por supuesto! Aqu\u00ed est\u00e1 la rese\u00f1a.", "meta-commentary"),
        ("Aqu\u00ed tienes el texto solicitado.", "meta-commentary"),
        ("I'm sorry, but I can't help with that.", "refusal"),
        ("I cannot generate this content.", "refusal"),
        ("Lo siento, pero no puedo ayudarte con eso.", "refusal"),
        ("Hi {recipient.full_name}, see you soon.", "placeholder"),
        ("Hi {{ name }}, see you soon.", "placeholder"),
        ("Hi [Name](555-0100), call me.", "placeholder"),
        ("- [Name] owns this task.", "placeholder"),
        ("```\nHi Ana,\n```", "markdown"),
        ('"Great kettle, works well."', "quotation marks"),
        ("\u201cGreat kettle, works well.\u201d", "quotation marks"),
        ("Hi Ana.\n\n(Word count: 142)", "trailing meta-commentary"),
        ("Let me know if you'd like me to adjust the tone.", "trailing meta-commentary"),
        ("Bye.\n\nFeel free to modify this email.", "trailing meta-commentary"),
        ("Bye.\n\nI hope this email helps!", "trailing meta-commentary"),
        ("Bye.\n\nNote: I've kept the tone friendly.", "trailing meta-commentary"),
    ],
)
def test_leaks_about_the_text_itself_fail(value: str, reason: str) -> None:
    result = _validator().validate(value)
    assert not result.ok
    assert reason in result.reason


def test_field_name_echo_allows_words_only_after_a_generic_noun() -> None:
    leaked = _validator().validate("Subject line needs: Team sync", field_name="subject")
    assert not leaked.ok
    ordinary = _validator().validate("Subject matter experts: join us", field_name="subject")
    assert ordinary.ok


def test_single_line_fields_have_a_shorter_limit() -> None:
    value = "word " * 100
    assert _validator().validate(value).ok
    result = _validator().validate(value, single_line=True)
    assert not result.ok
    assert "max length 300" in result.reason
    assert _validator(max_single_line_length=600).validate(value, single_line=True).ok
    # A lower general limit still wins.
    assert not _validator(max_length=10).validate("eleven chars", single_line=True).ok


def test_non_positive_single_line_length_rejected() -> None:
    with pytest.raises(ValueError):
        FieldValidator(max_single_line_length=0)
