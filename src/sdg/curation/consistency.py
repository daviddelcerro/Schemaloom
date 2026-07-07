"""Does an ``llm`` field's text contradict the structural context it was given?

Structural generation hands the LLM concrete facts (a sender's name, an order's
code) through the prompt; a coherent free-text field should reflect them. This gate
catches the case where the model invents a *different* name/entity than the one it
was told about.

Callers depend on the :class:`ConsistencyChecker` abstract base class;
:class:`RuleConsistencyChecker` is the shipped implementation. An LLM-judge
implementation can be added later behind the same interface.

Rule-based check
----------------
For each of the field's context references that is *anchor-like* — its field name
contains ``"name"``, or it is explicitly marked ``consistency_anchor`` in the schema
— the referenced value must appear in the generated text. Matching is
case-insensitive and accent-insensitive, and a partial match on any token of the
value counts (so "Ana García" is satisfied by "garcia" alone). A reference whose
value is missing from the text entirely fails, and the reason names which expected
reference was not found.
"""

from __future__ import annotations

import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

from ..schema.models import ContextRef, LLMField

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
        tok
        for tok in re.split(r"[^a-z0-9]+", normalized)
        if len(tok) >= _MIN_PARTIAL_TOKEN_LEN
    ]


class RuleConsistencyChecker(ConsistencyChecker):
    """Rule-based checker: anchor references must appear (fully or partially) in text.

    An anchor reference is one whose field name contains ``"name"`` or that carries
    the schema's ``consistency_anchor`` flag. A field with no anchor references always
    passes — there is nothing structural to contradict.
    """

    def check(
        self,
        field_def: LLMField,
        value: str,
        row: dict[str, Any],
        related_rows: dict[str, dict[str, Any]],
    ) -> ConsistencyResult:
        """Verify each anchor reference's value appears in ``value``.

        See :meth:`ConsistencyChecker.check` for argument semantics.
        """
        normalized_text = _normalize(value)
        for ref in field_def.context:
            if not self._is_anchor(ref):
                continue
            expected = self._resolve(ref, row, related_rows)
            if expected is None:
                # No structural value to check against; nothing to contradict.
                continue
            if not self._appears(str(expected), normalized_text):
                return ConsistencyResult(
                    ok=False,
                    reason=(
                        f"expected reference {ref.raw!r} (value {expected!r}) does not "
                        "appear in the generated text"
                    ),
                )
        return ConsistencyResult(ok=True)

    @staticmethod
    def _is_anchor(ref: ContextRef) -> bool:
        """An anchor is a name-like reference or one explicitly flagged in the schema."""
        return ref.consistency_anchor or "name" in ref.field.lower()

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
