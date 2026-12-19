"""Do the weekdays a text gives its dates match the calendar?

Models pair weekdays and dates freely and often wrongly ("Wednesday, January 15" for a Monday),
even when the prompt says which weekday the row's own date is. The calendar settles it without
a model, so a mismatch is always a real error, whatever the dataset is about.

Only a weekday written next to a full date is checked, in English and Spanish. A date without
a year is read as the occurrence closest to one of the row's dates; with neither a year nor a
row date there is nothing to compare it with, and it is left alone.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from datetime import date, timedelta

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_WEEKDAYS_ES = ("lunes", "martes", "mi[eé]rcoles", "jueves", "viernes", "s[aá]bado", "domingo")
_MONTHS = (
    "Jan(?:uary)?",
    "Feb(?:ruary)?",
    "Mar(?:ch)?",
    "Apr(?:il)?",
    "May",
    "June?",
    "July?",
    "Aug(?:ust)?",
    "Sept?(?:ember)?",
    "Oct(?:ober)?",
    "Nov(?:ember)?",
    "Dec(?:ember)?",
)
_MONTHS_ES = (
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "sep?tiembre",
    "octubre",
    "noviembre",
    "diciembre",
)
# A leap year has every valid month and day, so it tells "February 30" from "February 29".
_LEAP_YEAR = 2024


def _one_of(group: str, names: Iterable[str]) -> str:
    return f"(?P<{group}>{'|'.join(names)})"


_DAY = r"(?P<day>\d{1,2})"
_YEAR = r"(?P<year>\d{4})"
_DAY_EN = rf"{_DAY}(?:st|nd|rd|th)?"
_WEEKDAY_EN = _one_of("weekday", (f"{day}|{day[:3]}" for day in _WEEKDAYS))
_MONTH_EN = _one_of("month", _MONTHS)
_DATES_EN = (
    rf"{_MONTH_EN}\.? {_DAY_EN}(?:,? {_YEAR})?",
    rf"(?:the )?{_DAY_EN} (?:of )?{_MONTH_EN}(?:,? {_YEAR})?",
    rf"{_YEAR}-(?P<month_number>\d\d)-{_DAY}",
)
_DATE_ES = rf"(?:d[ií]a )?{_DAY} de {_one_of('month', _MONTHS_ES)}(?: (?:de|del) {_YEAR})?"
# No digit may follow, nor a colon and a digit: "January 10:30" is not the tenth.
_END = r"(?![\w]|:\d)"

# English names are capitalised, which keeps the verb "may" out; Spanish ones are not.
_PATTERNS: tuple[tuple[re.Pattern[str], tuple[str, ...], tuple[str, ...]], ...] = (
    *(
        (re.compile(pattern), tuple(f"{day}|{day[:3]}" for day in _WEEKDAYS), _MONTHS)
        for dates in _DATES_EN
        for pattern in (
            rf"\b{_WEEKDAY_EN}(?:(?<=\b[A-Z][a-z]{{2}})\.)?(?: (?:morning|afternoon|evening|night))?,? \(?{dates}{_END}",
            rf"\b{dates},? \({_WEEKDAY_EN}\)",
        )
    ),
    *(
        (re.compile(pattern, re.IGNORECASE), _WEEKDAYS_ES, _MONTHS_ES)
        for pattern in (
            rf"\b{_one_of('weekday', _WEEKDAYS_ES)},? \(?{_DATE_ES}{_END}",
            rf"\b{_DATE_ES},? \({_one_of('weekday', _WEEKDAYS_ES)}\)",
        )
    ),
)


def _index(name: str, patterns: Iterable[str]) -> int:
    """Return the position of the pattern that spells ``name``."""
    return next(
        index
        for index, pattern in enumerate(patterns)
        if re.fullmatch(pattern, name, re.IGNORECASE)
    )


def _valid_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _closest(month: int, day: int, reference: date) -> date | None:
    """Return the occurrence of a month and day closest to ``reference``, if one is near."""
    found = (_valid_date(reference.year + offset, month, day) for offset in (-1, 0, 1))
    return min(
        (candidate for candidate in found if candidate is not None),
        key=lambda candidate: abs((candidate - reference).days),
        default=None,
    )


def weekday_errors(text: str, references: Iterable[date] = ()) -> Iterator[str]:
    """Yield a description of every date in ``text`` whose weekday the calendar denies.

    Args:
        text: The generated text.
        references: Dates the row carries, used to infer a missing year. A date is accepted
            when its weekday is right for the occurrence closest to any of them.

    Yields:
        One sentence per error, with the real weekday and the closest date that has the written
        one, so that a regeneration can correct either.
    """
    anchors = list(references)
    for pattern, weekdays, months in _PATTERNS:
        for match in pattern.finditer(text):
            groups = match.groupdict()
            day = int(groups["day"])
            month = int(groups.get("month_number") or 0) or _index(groups["month"], months) + 1
            written = match.group(0)
            if _valid_date(_LEAP_YEAR, month, day) is None:
                yield f"{written!r} is not a date that exists"
                continue
            if groups["year"]:
                exact = _valid_date(int(groups["year"]), month, day)
                if exact is None:
                    yield f"{written!r} is not a date that exists"
                    continue
                candidates = [exact]
            else:
                near = (_closest(month, day, anchor) for anchor in anchors)
                candidates = [candidate for candidate in near if candidate is not None]
            weekday = _index(groups["weekday"], weekdays)
            if candidates and all(candidate.weekday() != weekday for candidate in candidates):
                real = candidates[0]
                # Told only that it was wrong, a model tends to pick another wrong date.
                shift = (weekday - real.weekday() + 3) % 7 - 3
                yield (
                    f"{written!r} is wrong: {real.isoformat()} is a "
                    f"{_WEEKDAYS[real.weekday()]}, and the closest {_WEEKDAYS[weekday]} is "
                    f"{(real + timedelta(days=shift)).isoformat()}"
                )
