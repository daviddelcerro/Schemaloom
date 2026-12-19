"""Does an ``llm`` field's text contradict the structural context it was given?

Catches the model inventing a different name/entity than the one it was told about.
Callers depend on the :class:`ConsistencyChecker` ABC; :class:`RuleConsistencyChecker`
is the shipped implementation (an LLM-judge could sit behind the same interface).

The rule-based check requires each context reference flagged ``consistency_anchor`` in
the schema to appear in the text. Anchoring is opt-in; matching is case- and accent-
insensitive, and any meaningful token counts ("Ana García" is satisfied by "garcia").
It also requires every weekday written next to a date to match the calendar.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional

from ..schema.models import ContextRef, LLMField
from .weekdays import weekday_errors

_logger = logging.getLogger(__name__)

# Tokens shorter than this are ignored when looking for a partial match: single
# letters and initials match far too much text to be evidence of anything.
_MIN_PARTIAL_TOKEN_LEN = 2


@dataclass(frozen=True)
class ConsistencyResult:
    """The outcome of a consistency check on one field value.

    Attributes:
        ok: True when the text is consistent with its anchor references.
        reason: A specific failure reason when ``ok`` is false, naming the expected
            reference that was not found; ``None`` when ``ok`` is true.
    """

    ok: bool
    reason: Optional[str] = None


class ConsistencyChecker(ABC):
    """Interface every consistency implementation (rule-based or LLM-judge) satisfies."""

    @abstractmethod
    def check(
        self,
        field_def: LLMField,
        value: str,
        row: dict[str, Any],
        related_rows: dict[str, dict[str, Any]],
    ) -> ConsistencyResult:
        """Judge whether ``value`` is consistent with its structural context.

        Args:
            field_def: The ``llm`` field definition (its context references drive
                which structural values are expected to appear).
            value: The generated text to judge.
            row: The value's own row (resolves same-entity references).
            related_rows: The target row per relation (resolves cross-relation
                references), keyed by relation name.

        Returns:
            A :class:`ConsistencyResult`.
        """
        raise NotImplementedError


def _normalize(text: str) -> str:
    """Lowercase and strip accents so comparison is case- and accent-insensitive."""
    decomposed = unicodedata.normalize("NFKD", text)
    return decomposed.encode("ascii", "ignore").decode("ascii").lower()


def _tokens(normalized: str) -> list[str]:
    """Split normalised text into alphanumeric tokens of a meaningful length."""
    return [
        tok for tok in re.split(r"[^a-z0-9]+", normalized) if len(tok) >= _MIN_PARTIAL_TOKEN_LEN
    ]


class RuleConsistencyChecker(ConsistencyChecker):
    """Rule-based checker: anchors must appear in the text, and weekdays must be real.

    An anchor reference is one that carries the schema's ``consistency_anchor`` flag, and it
    may appear fully or partially. Weekdays need no flag: one that the calendar denies is
    wrong in any dataset.
    """

    def check(
        self,
        field_def: LLMField,
        value: str,
        row: dict[str, Any],
        related_rows: dict[str, dict[str, Any]],
    ) -> ConsistencyResult:
        """Verify that ``value`` names every anchor and gives its dates the right weekday.

        See :meth:`ConsistencyChecker.check` for argument semantics.
        """
        normalized_text = _normalize(value)
        for ref in field_def.context:
            if not self._is_anchor(ref):
                continue
            expected = self._resolve(ref, row, related_rows)
            if expected is None:
                # No structural value to check against; nothing to contradict. Said out
                # loud, because an anchor that quietly stops being enforced looks exactly
                # like an anchor that passed.
                _logger.info(
                    "anchor not enforced: reference %r resolved to None, so nothing "
                    "required it to appear in the text",
                    ref.raw,
                )
                continue
            if not self._appears(str(expected), normalized_text):
                return ConsistencyResult(
                    ok=False,
                    reason=(
                        f"expected reference {ref.raw!r} (value {expected!r}) does not "
                        "appear in the generated text"
                    ),
                )
        # All at once, so that one regeneration can correct them all.
        errors = list(weekday_errors(value, self._dates(field_def, row, related_rows)))
        if errors:
            return ConsistencyResult(ok=False, reason="; ".join(errors))
        return ConsistencyResult(ok=True)

    @classmethod
    def _dates(
        cls,
        field_def: LLMField,
        row: dict[str, Any],
        related_rows: dict[str, dict[str, Any]],
    ) -> list[date]:
        """Return the dates the text may be about: those in its context, else the row's own."""
        in_context = [cls._resolve(ref, row, related_rows) for ref in field_def.context]
        for values in (in_context, row.values()):
            dates = [
                v.date() if isinstance(v, datetime) else v for v in values if isinstance(v, date)
            ]
            if dates:
                return dates
        return []

    @staticmethod
    def _is_anchor(ref: ContextRef) -> bool:
        """An anchor is a reference explicitly flagged ``consistency_anchor`` in the schema."""
        return ref.consistency_anchor

    @staticmethod
    def _resolve(
        ref: ContextRef,
        row: dict[str, Any],
        related_rows: dict[str, dict[str, Any]],
    ) -> Any:
        """Resolve a reference to its structural value, or ``None`` if unavailable."""
        if ref.relation is None:
            return row.get(ref.field)
        target = related_rows.get(ref.relation)
        return None if target is None else target.get(ref.field)

    @staticmethod
    def _appears(expected: str, normalized_text: str) -> bool:
        """True if the whole value, or any meaningful token of it, is in the text."""
        normalized_expected = _normalize(expected)
        if not normalized_expected.strip():
            return True  # an empty expected value cannot be contradicted
        if normalized_expected in normalized_text:
            return True
        return any(token in normalized_text for token in _tokens(normalized_expected))
