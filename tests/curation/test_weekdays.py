"""Unit tests for the weekday check: formats, inferred years and text it must leave alone."""

from __future__ import annotations

from datetime import date

import pytest

from schemaloom.curation.weekdays import weekday_errors

_REFERENCE = date(2024, 1, 11)  # a Thursday


@pytest.mark.parametrize(
    "text",
    [
        "Wednesday, January 15",
        "Wednesday January 15th",
        "Wed, Jan 15",
        "Wednesday, Jan. 15",
        "Wed. Jan. 15",
        "Wednesday afternoon, January 15",
        "Wednesday, 15 January",
        "Wednesday, the 15th of January",
        "Wednesday (January 15)",
        "January 15 (Wednesday)",
        "Wednesday, 2024-01-15",
        "el miércoles 15 de enero",
        "El Miercoles, 15 de enero de 2024",
        "miércoles día 15 de enero",
        "15 de enero (miércoles)",
    ],
)
def test_a_wrong_weekday_is_found_in_every_format(text: str) -> None:
    (error,) = weekday_errors(f"Nos vemos / see you {text}, ok?", [_REFERENCE])
    assert "2024-01-15 is a Monday" in error


@pytest.mark.parametrize(
    "text",
    [
        "Monday, January 15",
        "Mon, Jan 15",
        "lunes 15 de enero",
        "January 15",
        "See you Wednesday.",
        "By Wednesday. January 15 is the deadline.",
        "On Wednesday may 10 people come.",
        "Wednesday, January 15:30",
        "Wednesday and January 15",
    ],
)
def test_right_or_unpaired_dates_pass(text: str) -> None:
    assert list(weekday_errors(text, [_REFERENCE])) == []


@pytest.mark.parametrize(
    ("text", "closest"),
    [
        ("Wednesday, January 15", "the closest Wednesday is 2024-01-17"),
        ("Saturday, January 15", "the closest Saturday is 2024-01-13"),
        ("Sunday, January 1", "the closest Sunday is 2023-12-31"),
    ],
)
def test_the_error_offers_the_closest_right_date(text: str, closest: str) -> None:
    assert closest in next(weekday_errors(text, [_REFERENCE]))


def test_a_missing_year_is_the_closest_one() -> None:
    # Across New Year, "January 3" is next year's, and "December 30" last year's.
    assert not list(weekday_errors("Friday, January 3", [date(2024, 12, 28)]))
    assert not list(weekday_errors("Saturday, December 30", [date(2024, 1, 4)]))


def test_a_written_year_wins_over_the_reference() -> None:
    assert not list(weekday_errors("Friday, March 13, 2020", [_REFERENCE]))
    assert list(weekday_errors("Monday, March 13, 2020", [_REFERENCE]))
    assert list(weekday_errors("Monday, March 13, 2020"))


def test_a_date_that_does_not_exist_is_an_error() -> None:
    assert "not a date that exists" in next(weekday_errors("Friday, February 30"))
    assert "not a date that exists" in next(weekday_errors("Friday, February 29, 2023"))


def test_a_leap_day_far_from_the_reference_is_left_alone() -> None:
    assert not list(weekday_errors("Friday, February 29", [date(2022, 2, 1)]))
