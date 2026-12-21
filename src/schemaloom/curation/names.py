"""Proper names a model invents and then reuses from one row to the next.

Each ``llm`` value is written without seeing the others, so the model falls back on its
favourites: in a batch of twelve emails, one invented colleague turned up in nine of them.
Dedup compares whole texts and the repeated-phrase metric compares lowercased word runs, so
neither sees a single name. This module finds them, to report them and to name them to the
rows still to be written.

A name here is a capitalised word in the middle of a sentence. The start of a sentence, line
or list item is skipped because any word is capitalised there ("Best regards", "Thanks"). A
word that the row's own data already carries is not an invention, so callers pass those
values to be left out. Calendar names ("Friday", "March") are skipped for the same reason as
numbers: every text about dates has them. The check reads Latin-script text; in another
script it finds nothing. German capitalises every noun, so there a capital says nothing about
names, and German text is skipped. Both are missed reports, never wrong ones.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

# Letters only, as in the phrase metric: digits and punctuation split real matches.
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
# What a capitalised word may follow without being a name: it starts a sentence, a line, a
# quotation or a list item.
_OPENERS = frozenset(".!?:\n\r\"'“”‘’(¿¡-*•>#")
_MIN_LENGTH = 3
# A line with at least this many words, mostly capitalised, is a title and not prose.
_TITLE_MIN_WORDS = 3
_TITLE_RATIO = 0.6
# Spelled out, not taken from ``calendar``, which follows the machine's locale.
_CALENDAR = frozenset(
    word.lower()
    for word in (
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    )
)
# Frequent German words that are rare in the other languages with Latin script, so not "die",
# "in" or "der". They are about a fifth of ordinary German prose.
_GERMAN = frozenset(
    "auf bei bitte das dem ein eine einen für haben ich im ist mit nach nicht oder sich sie sind "
    "und uns unser unsere von werden wir wird wurde zu zum zur".split()
)
_GERMAN_RATIO = 0.08
# Names reported or avoided per batch: a handful says what is wrong, a page of them hides it.
_MAX_NAMES = 5


@dataclass(frozen=True)
class RecurringName:
    """One invented name shared by several values of a batch.

    Attributes:
        name: The name as it is written.
        values: How many of the batch's values contain it.
    """

    name: str
    values: int


def proper_names(text: str) -> set[str]:
    """Return the capitalised words of ``text`` that do not open a sentence.

    Args:
        text: One generated value.

    Returns:
        The distinct words, as written. Calendar names are left out, and German text has none.
    """
    if _is_german(text):
        return set()
    names: set[str] = set()
    for line in text.splitlines():
        if _is_title_case(line):
            continue
        for match in _WORD.finditer(line):
            word = match.group()
            if len(word) < _MIN_LENGTH or not word[0].isupper() or not word[1:].islower():
                continue
            if word.lower() in _CALENDAR:
                continue
            before = match.start() - 1
            while before >= 0 and line[before] in " \t":
                before -= 1
            if before < 0 or line[before] in _OPENERS:
                continue
            names.add(word)
    return names


def _is_german(text: str) -> bool:
    """Is the text written in German, where every noun is capitalised?"""
    words = _WORD.findall(text.lower())
    return sum(word in _GERMAN for word in words) > _GERMAN_RATIO * len(words)


def _is_title_case(line: str) -> bool:
    """Is most of the line capitalised and not a sentence, as a subject line or heading is?

    Every word of "Team Update: Sprint Review" is capitalised by style, so none of them says
    anything about names. A line that ends like a sentence is prose, however many names it has.
    """
    if line.rstrip().endswith((".", "!", "?")):
        return False
    words = _WORD.findall(line)
    capitalised = sum(word[0].isupper() for word in words)
    return len(words) >= _TITLE_MIN_WORDS and capitalised / len(words) >= _TITLE_RATIO


def known_words(values: Iterable[object]) -> set[str]:
    """Return the lowercased words of ``values``, which a name may not come from.

    Args:
        values: The structural values of a row, and of the rows it relates to.

    Returns:
        Every word they contain.
    """
    return {word.lower() for value in values for word in _WORD.findall(str(value))}


def recurring_names(
    values: Sequence[str],
    structural_values: Iterable[object] = (),
    *,
    minimum: int = 2,
) -> tuple[RecurringName, ...]:
    """Find the invented names that many values of a batch share.

    Args:
        values: The accepted values of one ``(entity, field)`` batch.
        structural_values: Values the rows already carry. A name built from their words is
            the schema being honoured (a sender named in the email), not an invention.
        minimum: How many values must share a name before it is reported.

    Returns:
        The names, most shared first and at most a handful.
    """
    known = known_words(structural_values)
    counts: Counter[str] = Counter()
    for value in values:
        counts.update(name for name in proper_names(value) if name.lower() not in known)
    found = sorted(
        ((name, count) for name, count in counts.items() if count >= minimum),
        key=lambda pair: (-pair[1], pair[0]),
    )
    return tuple(RecurringName(name, count) for name, count in found[:_MAX_NAMES])


class NameTally:
    """Counts, while a batch is written, how many accepted values use each name.

    The pipeline asks it which names are already in use so that the rows still to be written
    can be told to pick others. A value is added when it is accepted and removed when its row
    is discarded, so the count follows what the dataset will hold.
    """

    def __init__(self) -> None:
        self._counts: Counter[str] = Counter()

    def add(self, value: str, *, known: Collection[str] = ()) -> frozenset[str]:
        """Count the names of an accepted value.

        Args:
            value: The accepted text.
            known: Lowercased words the value's own row is built from. A sender's name in
                the email that is about them is the schema at work, not an invention, so it
                is not counted.

        Returns:
            The names that were counted, to hand back to :meth:`remove`.
        """
        counted = frozenset(name for name in proper_names(value) if name.lower() not in known)
        self._counts.update(counted)
        return counted

    def remove(self, counted: Iterable[str]) -> None:
        """Stop counting the names of a value whose row was discarded.

        Args:
            counted: What :meth:`add` returned for that value.
        """
        self._counts.subtract(counted)
        self._counts += Counter()  # drops what fell to zero

    def in_use(self, *, minimum: int = 2, known: Collection[str] = ()) -> list[str]:
        """Return the names that ``minimum`` or more accepted values already use.

        Args:
            minimum: How many values must use a name before it is listed. Two is already a
                recurrence; waiting for more would leave most of a small batch unprotected.
            known: Lowercased words the row being written is built from, and that it may
                need to use, such as the sender's name. They are never listed.

        Returns:
            At most a handful of names, most used first.
        """
        found = sorted(
            ((name, count) for name, count in self._counts.items() if count >= minimum),
            key=lambda pair: (-pair[1], pair[0]),
        )
        return [name for name, _ in found if name.lower() not in known][:_MAX_NAMES]
