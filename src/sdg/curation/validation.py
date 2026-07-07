"""Cheap, synchronous schema-compliance checks on a generated ``llm`` field value.

Pure string inspection: no embeddings and no network. Each check returns a
:class:`ValidationResult` carrying a specific reason string (not just a boolean); the
reason is what the run summary reports and what drives regeneration decisions.

The three checks:

- **Non-empty / length.** A value must be present, non-blank, and within a
  configurable maximum length.
- **Single-line.** A field the schema marks ``single_line`` must not contain a
  literal newline (a chat-tuned model asked for a "subject" line will sometimes pad
  it with embedded line breaks).
- **No chat meta-commentary.** Chat-tuned models leak conversational preambles
  ("Sure! Here's ...", "I can help you with that", ...). These are matched against an
  extensible list of regex patterns, so new leak shapes are added in one place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_DEFAULT_MAX_LENGTH = 2000

# Meta-commentary preambles a chat-tuned model prepends to an answer. Each pattern is
# anchored at the start (after optional quoting/whitespace) and matched
# case-insensitively; extend this list to catch new leak shapes.
DEFAULT_META_COMMENTARY_PATTERNS: tuple[str, ...] = (
    r"sure[,!.\s]",
    r"certainly[,!.\s]",
    r"of course[,!.\s]",
    r"absolutely[,!.\s]",
    r"here(?:'s| is| you go)\b",
    r"i can (?:help|assist)\b",
    r"i'd be happy to\b",
    r"i would be happy to\b",
    r"as (?:an|a) (?:ai|language model)\b",
    r"below is\b",
    r"the following is\b",
)

# Optional leading quotes/whitespace a preamble may hide behind before the phrase.
_META_PREFIX = r"[\"'\s]*"


@dataclass(frozen=True)
class ValidationResult:
    """The outcome of validating one field value.

    Attributes:
        ok: True when the value passed every check.
        reason: A specific, human-readable failure reason when ``ok`` is false;
            ``None`` when ``ok`` is true. Fed verbatim into the run summary.
    """

    ok: bool
    reason: Optional[str] = None


def _passed() -> ValidationResult:
    return ValidationResult(ok=True)


def _failed(reason: str) -> ValidationResult:
    return ValidationResult(ok=False, reason=reason)


class FieldValidator:
    """Runs the cheap per-value checks with configurable limits and leak patterns.

    The maximum length and the meta-commentary pattern list are both injectable so a
    caller can tighten limits or extend the leak list without editing this module.

    Attributes:
        max_length: Maximum allowed value length in characters.
    """

    def __init__(
        self,
        *,
        max_length: int = _DEFAULT_MAX_LENGTH,
        meta_commentary_patterns: Optional[list[str]] = None,
    ) -> None:
        """Build a validator.

        Args:
            max_length: Maximum allowed value length in characters. Must be positive.
            meta_commentary_patterns: Override for the leak-preamble source patterns.
                ``None`` uses :data:`DEFAULT_META_COMMENTARY_PATTERNS`. Each entry is
                anchored at the start and compiled case-insensitively.

        Raises:
            ValueError: If ``max_length`` is not positive.
        """
        if max_length <= 0:
            raise ValueError(f"max_length must be positive (got {max_length})")
        self.max_length = max_length
        sources = (
            list(meta_commentary_patterns)
            if meta_commentary_patterns is not None
            else list(DEFAULT_META_COMMENTARY_PATTERNS)
        )
        self._meta_patterns: list[re.Pattern[str]] = [
            re.compile(_META_PREFIX + src, re.IGNORECASE) for src in sources
        ]

    def validate(self, value: object, *, single_line: bool = False) -> ValidationResult:
        """Validate one generated field value.

        Checks run cheapest-first and short-circuit on the first failure so the reason
        names the single most fundamental problem.

        Args:
            value: The generated value. Anything that is not a non-blank string fails
                the emptiness check.
            single_line: When true, a literal newline in the value is rejected. Comes
                from the field's ``single_line`` schema flag.

        Returns:
            A :class:`ValidationResult`; on failure its ``reason`` is specific enough
            to appear unedited in the run summary.
        """
        if not isinstance(value, str) or not value.strip():
            return _failed("value is empty or blank")

        length = len(value)
        if length > self.max_length:
            return _failed(f"value length {length} exceeds max length {self.max_length}")

        if single_line and ("\n" in value or "\r" in value):
            return _failed("value contains a newline but the field is marked single_line")

        for pattern in self._meta_patterns:
            if pattern.match(value):
                return _failed(
                    f"value opens with chat meta-commentary (matched {pattern.pattern!r})"
                )

        return _passed()
