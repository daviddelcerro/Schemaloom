"""Cheap, synchronous schema-compliance checks on a generated ``llm`` field value.

Pure string inspection (no embeddings, no network). Each check returns a
:class:`ValidationResult` with a specific reason string that feeds the run summary and
regeneration. Checks: non-empty/length, single-line (when flagged), and four families of
chat-model leaks — meta-commentary preambles, unfilled ``[placeholders]``, markdown
artifacts, and trailing self-commentary — each an injectable regex list.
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

# Unfilled template placeholders: any [bracketed] span, e.g. "[Project Name]",
# "[Date]", "[Your Job Title]", "[insert date]". Matched anywhere in the value.
DEFAULT_PLACEHOLDER_PATTERNS: tuple[str, ...] = (r"\[[^\]]+\]",)

# Markdown bold markers in a plain-text field, e.g. a leading "**Subject:**" or
# "**Label:**" heading. Anchored at the start (after optional quoting/whitespace).
DEFAULT_MARKDOWN_ARTIFACT_PATTERNS: tuple[str, ...] = (r"\*\*",)

# Trailing meta-commentary: text a model appends describing the email itself — a
# draft/sample note, an offer to revise, or a "Note:" aside. Matched anywhere.
DEFAULT_TRAILING_COMMENTARY_PATTERNS: tuple[str, ...] = (
    r"this (?:email|message) (?:is|was) (?:a )?(?:draft|sample|example|template)\b",
    r"i hope this (?:email |message )?helps\b",
    r"let me know if you(?:'d| would) like me to\b",
    r"feel free to (?:adjust|modify|customi[sz]e|revise|edit)\b",
    r"note:\s*(?:this|the above|i've|i have)\b",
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

    The maximum length and every leak pattern list are injectable so a caller can
    tighten limits or extend a leak family without editing this module.

    Attributes:
        max_length: Maximum allowed value length in characters.
    """

    def __init__(
        self,
        *,
        max_length: int = _DEFAULT_MAX_LENGTH,
        meta_commentary_patterns: Optional[list[str]] = None,
        placeholder_patterns: Optional[list[str]] = None,
        markdown_artifact_patterns: Optional[list[str]] = None,
        trailing_commentary_patterns: Optional[list[str]] = None,
    ) -> None:
        """Build a validator.

        Each ``*_patterns`` argument overrides its leak family's ``DEFAULT_*`` list;
        ``None`` uses the default. All patterns are compiled case-insensitively.

        Args:
            max_length: Maximum allowed value length in characters. Must be positive.
            meta_commentary_patterns: Start-anchored leak-preamble patterns.
            placeholder_patterns: Unfilled-placeholder patterns (searched anywhere).
            markdown_artifact_patterns: Start-anchored markdown-artifact patterns.
            trailing_commentary_patterns: Trailing-commentary patterns (searched anywhere).

        Raises:
            ValueError: If ``max_length`` is not positive.
        """
        if max_length <= 0:
            raise ValueError(f"max_length must be positive (got {max_length})")
        self.max_length = max_length
        # Start-anchored families (matched with the shared leading-quote prefix).
        self._meta_patterns = self._compile(
            meta_commentary_patterns, DEFAULT_META_COMMENTARY_PATTERNS, prefix=True
        )
        self._markdown_patterns = self._compile(
            markdown_artifact_patterns, DEFAULT_MARKDOWN_ARTIFACT_PATTERNS, prefix=True
        )
        # Search-anywhere families (matched with ``search`` in ``validate``).
        self._placeholder_patterns = self._compile(
            placeholder_patterns, DEFAULT_PLACEHOLDER_PATTERNS, prefix=False
        )
        self._trailing_patterns = self._compile(
            trailing_commentary_patterns, DEFAULT_TRAILING_COMMENTARY_PATTERNS, prefix=False
        )

    @staticmethod
    def _compile(
        override: Optional[list[str]],
        default: tuple[str, ...],
        *,
        prefix: bool,
    ) -> list[re.Pattern[str]]:
        """Compile a leak-pattern family case-insensitively.

        ``prefix=True`` prepends the shared leading-quote prefix so start-anchored
        ``match`` calls tolerate quoting; ``False`` compiles as-is (for ``search``).
        """
        sources = list(override) if override is not None else list(default)
        head = _META_PREFIX if prefix else ""
        return [re.compile(head + src, re.IGNORECASE) for src in sources]

    def validate(self, value: object, *, single_line: bool = False) -> ValidationResult:
        """Validate one generated field value (cheapest checks first, short-circuiting).

        Args:
            value: The generated value; anything not a non-blank string fails the check.
            single_line: When true, reject a literal newline (the field's schema flag).

        Returns:
            A :class:`ValidationResult`; its ``reason`` is specific enough for the summary.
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

        for pattern in self._placeholder_patterns:
            if pattern.search(value):
                return _failed(
                    f"value contains an unfilled template placeholder "
                    f"(matched {pattern.pattern!r})"
                )

        for pattern in self._markdown_patterns:
            if pattern.match(value):
                return _failed(
                    f"value opens with markdown formatting (matched {pattern.pattern!r})"
                )

        for pattern in self._trailing_patterns:
            if pattern.search(value):
                return _failed(
                    f"value contains trailing meta-commentary about itself "
                    f"(matched {pattern.pattern!r})"
                )

        return _passed()
