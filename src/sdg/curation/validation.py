"""Cheap, synchronous schema-compliance checks on a generated ``llm`` field value.

Pure string inspection: no embeddings and no network. Each check returns a
:class:`ValidationResult` carrying a specific reason string (not just a boolean); the
reason is what the run summary reports and what drives regeneration decisions.

The checks:

- **Non-empty / length.** A value must be present, non-blank, and within a
  configurable maximum length.
- **Single-line.** A field the schema marks ``single_line`` must not contain a
  literal newline (a chat-tuned model asked for a "subject" line will sometimes pad
  it with embedded line breaks).
- **No chat meta-commentary.** Chat-tuned models leak conversational preambles
  ("Sure! Here's ...", "I can help you with that", ...).
- **No unfilled template placeholders.** A model told to invent details sometimes
  leaves a fill-in-the-blank token behind ("[Project Name]", "[Date]").
- **No markdown artifacts.** A plain-text field should not open with bold markers
  ("**Subject:**", "**Label:**").
- **No trailing meta-commentary.** A model sometimes appends reflective text about
  the email itself after the signature ("Note: ...", "Let me know if you'd like ...").

Each leak family is matched against its own extensible list of regex patterns, so
new leak shapes are added in one place per family.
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

        Args:
            max_length: Maximum allowed value length in characters. Must be positive.
            meta_commentary_patterns: Override for the leak-preamble source patterns.
                ``None`` uses :data:`DEFAULT_META_COMMENTARY_PATTERNS`. Each entry is
                anchored at the start and compiled case-insensitively.
            placeholder_patterns: Override for the unfilled-placeholder patterns.
                ``None`` uses :data:`DEFAULT_PLACEHOLDER_PATTERNS`. Each entry is
                searched anywhere in the value and compiled case-insensitively.
            markdown_artifact_patterns: Override for the markdown-artifact patterns.
                ``None`` uses :data:`DEFAULT_MARKDOWN_ARTIFACT_PATTERNS`. Each entry
                is anchored at the start and compiled case-insensitively.
            trailing_commentary_patterns: Override for the trailing-commentary
                patterns. ``None`` uses :data:`DEFAULT_TRAILING_COMMENTARY_PATTERNS`.
                Each entry is searched anywhere in the value and compiled
                case-insensitively.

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
        """Compile a leak-pattern family, case-insensitively.

        Args:
            override: Caller-supplied source patterns, or ``None`` for the default.
            default: The module default used when ``override`` is ``None``.
            prefix: When true, prepend the shared leading-quote/whitespace prefix so
                start-anchored ``match`` calls tolerate quoting; when false, compile
                the source as-is (used by families matched anywhere with ``search``).

        Returns:
            The compiled patterns in source order.
        """
        sources = list(override) if override is not None else list(default)
        head = _META_PREFIX if prefix else ""
        return [re.compile(head + src, re.IGNORECASE) for src in sources]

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
