"""Cheap, synchronous schema-compliance checks on a generated ``llm`` field value.

Pure string inspection (no embeddings, no network). Each check returns a
:class:`ValidationResult` with a specific reason string that feeds the run summary and
regeneration. Checks: non-empty/length, single-line (when flagged), the field's own name
echoed as a label, a value wrapped in quotes, and five families of chat-model leaks —
meta-commentary preambles, refusals, unfilled ``[placeholders]``, markdown artifacts, and
trailing self-commentary — each an injectable regex list.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

_DEFAULT_MAX_LENGTH = 2000

# Cap for ``single_line`` fields: long enough for any title or subject, far too short for the
# reasoning or the list of options a model may dump into one.
_DEFAULT_MAX_SINGLE_LINE_LENGTH = 300

# The patterns below share one rule: a phrase people also write is a leak only when it refers
# to the generated text itself ("feel free to edit this email", not "edit the shared doc").

# What a chat-tuned model says when it answers the request instead of writing the value.
_OFFER = (
    r"(?:here(?:'s| is| are| you go)\b"
    r"|i(?:'d| would) be (?:happy|glad) to\b"
    r"|i(?:'ll| will| can) (?:help|assist|write|draft|create|generate|provide)\b"
    r"|let me (?:help|write|draft|create|generate|provide)\b)"
)
# How an announcement of the text ends: naming the request, or a colon and a blank line that
# does not open a list.
_AS_REQUESTED = r"(?:\byou(?:'ve| have)? (?:asked|requested|wanted)\b|\brequested\b)"
_ANNOUNCES = (
    rf"[^.!?\n]{{0,60}}?(?:{_AS_REQUESTED}"
    r"|\b(?:text|draft|version|output|response)\s*[.:]"
    r"|:[ \t]*\n\s*\n(?!\s*(?:[-*\u2022]|\d+[.)])))"
)
# The generated text as an object: its tone, or itself by name.
_ITSELF = (
    r"(?:(?:the|its) (?:tone|length|style|wording|phrasing|formality)"
    r"|this (?:email|message|text|draft|version|response)"
    r"|it (?:shorter|longer|less formal|more (?:formal|casual|concise)))\b"
)
_REVISE = (
    r"(?:adjust|modify|change|customi[sz]e|revise|edit|rewrite|shorten|expand|refine|tweak|make)"
)

# Meta-commentary preambles a chat-tuned model prepends to an answer. Each pattern is
# anchored at the start (after optional quoting/whitespace) and matched
# case-insensitively; extend this list to catch new leak shapes.
DEFAULT_META_COMMENTARY_PATTERNS: tuple[str, ...] = (
    rf"(?:sure(?: thing)?|certainly|of course|absolutely)\b[\s,!.:\u2013\u2014-]*{_OFFER}",
    r"(?:sure|certainly|of course|absolutely)\s*[,!.\u2013\u2014-]\s*(?:happy|glad) to (?:help|assist)\b",
    rf"here(?:'s| is| are) (?:the|an?|your)\b{_ANNOUNCES}",
    r"here you go\b",
    r"i can (?:help|assist)(?: you)? with (?:(?:this|that|your) request\b|(?:this|that)[.!,:]"
    r"|(?:writing|drafting|creating|generating) (?:this|that|it)\b)",
    r"i(?:'d| would) be (?:happy|glad) to (?:(?:help|assist)(?: you)?(?: with (?:this|that))?[.!,:]"
    r"|(?:write|draft|create|generate|rewrite) (?:this|that|it|one)\b)",
    r"as an? (?:large )?language model\b",
    r"as an ai(?: (?:language model|assistant|model))?(?:,| i\b)",
    rf"below is (?:the|an?|your)\b{_ANNOUNCES}",
    rf"the following is (?:the|an?|your)\b(?: (?:suitable|suggested|possible|sample)\b|{_ANNOUNCES})",
    # Spanish, the other language the bundled templates are written in.
    r"\u00a1?(?:claro(?: que s[i\u00ed])?|por supuesto|desde luego)\b[\s,!.:\u2013\u2014-]*"
    r"\u00a1?(?:aqu[i\u00ed] (?:tienes|tiene|est[a\u00e1]|va)|te (?:dejo|presento|comparto))\b",
    r"aqu[i\u00ed] (?:tienes|tiene|te dejo) (?:el|la|un|una|tu|su)\b[^.\n]{0,60}?"
    r"(?::[ \t]*\n\s*\n|\bsolicitad[oa]\b|\bque (?:me )?(?:pediste|has pedido|pidi\u00f3)\b)",
)

# Refusals to write the text at all. A person declining something else ("I'm sorry, but I
# can't offer a refund") is ordinary content. Anchored at the start.
DEFAULT_REFUSAL_PATTERNS: tuple[str, ...] = (
    r"(?:(?:i(?:'m| am) )?sorry,? (?:but )?|unfortunately,? )?"
    r"i(?: can't| cannot| can not| won't|(?:'m| am) (?:unable|not able) to)"
    r" (?:(?:help|assist|comply)(?: you)?(?: with (?:this|that|your request))?[.!,]"
    r"|(?:fulfil?l|complete) (?:this|that|your) request\b"
    r"|(?:generate|create|write|produce) (?:this|that|such|any) "
    r"(?:content|text|material|type|kind|request)\b)",
    r"lo siento,? (?:pero )?no puedo (?:ayudar(?:te|le)? con (?:eso|esto)"
    r"|(?:generar|crear|escribir) (?:ese|este) (?:contenido|texto))\b",
)

# Unfilled template placeholders, e.g. "[Project Name]", "[Date]", "{name}". Any [bracketed]
# span counts, whatever its language, except shapes that people do write: numbers, dates and
# citations ("[3]"), ticket ids ("[ENG-12]"), log levels, "[sic]", list checkboxes, links, and
# an index attached to a word ("items[i]"). Braces attached to a path or a word
# ("/users/{id}") are code. Matched anywhere in the value.
DEFAULT_PLACEHOLDER_PATTERNS: tuple[str, ...] = (
    r"(?<!\w)\[(?!(?:"
    r"v?\d[\w.:/-]*(?:, ?\d+)*"
    r"|[a-z]+-\d+"
    r"|trace|debug|info|warn|warning|error|critical|fatal"
    r"|sic"
    r"|(?<=[-*] \[)[ x]"
    r")\])[^\]]+\](?!\((?:https?:|mailto:|www\.|[/#]))",
    r"(?<![\w/$\\{])(?:\{\{\s*[a-z_][\w. ]*\}\}|\{[a-z_][\w.]*\})",
)

# Formatting around a plain-text value: a leading bold marker ("**Subject:**"), or the whole
# value wrapped in a code fence or in one pair of quotes. Anchored at the start.
DEFAULT_MARKDOWN_ARTIFACT_PATTERNS: tuple[str, ...] = (
    r"\*\*",
    r"```[\s\S]*```\s*\Z",
)
_WRAPPED_IN_QUOTES = re.compile(r"\s*(?:\"[^\"]+\"|\u201c[^\u201c\u201d]+\u201d)\s*\Z")

# Trailing meta-commentary: text a model appends describing the value itself — a
# draft/sample note, an offer to revise, a word count. Matched anywhere.
DEFAULT_TRAILING_COMMENTARY_PATTERNS: tuple[str, ...] = (
    r"this (?:email|message) (?:is|was) (?:a )?(?:draft|sample|example|template)\b(?! of\b)",
    r"i hope this (?:email|message|text|draft|version|response) helps\b",
    rf"let me know if you(?:'d| would) like me to {_REVISE} {_ITSELF}",
    rf"feel free to {_REVISE} {_ITSELF}",
    r"note:\s*(?:this|the above) (?:(?:email|message|text|draft|version|response)\b"
    r"|is (?:a |an )?(?:draft|sample|example|template|fictional)\b)",
    r"note:\s*i(?:'ve| have) (?:kept|used|written|added|included|avoided|assumed|tried)\b",
    r"(?m:^[\s(*]*word count:?\s*~?\d+)",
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


def _echoes_field_name(value: str, field_name: str) -> bool:
    """Whether ``value`` labels itself with the field's name or only names the task.

    Catches ``"Subject: ..."``, ``"Subject line: ..."``, ``"Subject line needs: ..."`` and
    ``"Subject line generation"`` for a field called ``subject``, but not ``"Subject matter
    experts: ..."``. Built from the schema's own field name, so no label of any
    particular domain is written here. A qualified name also matches by its last word
    (``email_subject`` by ``"Subject:"``).
    """
    words = [re.escape(word) for word in re.split(r"[\W_]+", field_name) if word]
    if not words:
        return False
    label = rf"(?:{r'[ _]'.join(words)}|{words[-1]})"
    echo = (
        rf"{_META_PREFIX}{label}"
        r"(?:(?: (?:line|text)(?: \w+){0,2})?\s*:|(?: (?:line|text))?(?: generation)?[\"'.\s]*$)"
    )
    return re.match(echo, value, re.IGNORECASE) is not None


class FieldValidator:
    """Runs the cheap per-value checks with configurable limits and leak patterns.

    The maximum length and every leak pattern list are injectable so a caller can
    tighten limits or extend a leak family without editing this module.

    Attributes:
        max_length: Maximum allowed value length in characters.
        max_single_line_length: The same limit for ``single_line`` fields.
    """

    def __init__(
        self,
        *,
        max_length: int = _DEFAULT_MAX_LENGTH,
        max_single_line_length: int = _DEFAULT_MAX_SINGLE_LINE_LENGTH,
        meta_commentary_patterns: Optional[list[str]] = None,
        refusal_patterns: Optional[list[str]] = None,
        placeholder_patterns: Optional[list[str]] = None,
        markdown_artifact_patterns: Optional[list[str]] = None,
        trailing_commentary_patterns: Optional[list[str]] = None,
    ) -> None:
        """Build a validator.

        Each ``*_patterns`` argument overrides its leak family's ``DEFAULT_*`` list;
        ``None`` uses the default. All patterns are compiled case-insensitively.

        Args:
            max_length: Maximum allowed value length in characters. Must be positive.
            max_single_line_length: Limit for ``single_line`` fields; ``max_length`` still
                applies when it is lower. Must be positive.
            meta_commentary_patterns: Start-anchored leak-preamble patterns.
            refusal_patterns: Start-anchored refusal patterns.
            placeholder_patterns: Unfilled-placeholder patterns (searched anywhere).
            markdown_artifact_patterns: Start-anchored markdown-artifact patterns.
            trailing_commentary_patterns: Trailing-commentary patterns (searched anywhere).

        Raises:
            ValueError: If either maximum length is not positive.
        """
        if max_length <= 0:
            raise ValueError(f"max_length must be positive (got {max_length})")
        if max_single_line_length <= 0:
            raise ValueError(
                f"max_single_line_length must be positive (got {max_single_line_length})"
            )
        self.max_length = max_length
        self.max_single_line_length = min(max_single_line_length, max_length)
        # Start-anchored families (matched with the shared leading-quote prefix).
        self._meta_patterns = self._compile(
            meta_commentary_patterns, DEFAULT_META_COMMENTARY_PATTERNS, prefix=True
        )
        self._refusal_patterns = self._compile(
            refusal_patterns, DEFAULT_REFUSAL_PATTERNS, prefix=True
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

    def validate(
        self, value: object, *, single_line: bool = False, field_name: Optional[str] = None
    ) -> ValidationResult:
        """Validate one generated field value (cheapest checks first, short-circuiting).

        Args:
            value: The generated value; anything not a non-blank string fails the check.
            single_line: The field's schema flag: reject a literal newline and apply the
                shorter length limit.
            field_name: The field's schema name; when given, a value that echoes it as a
                label is rejected.

        Returns:
            A :class:`ValidationResult`; its ``reason`` is specific enough for the summary.
        """
        if not isinstance(value, str) or not value.strip():
            return _failed("value is empty or blank")

        length = len(value)
        max_length = self.max_single_line_length if single_line else self.max_length
        if length > max_length:
            return _failed(f"value length {length} exceeds max length {max_length}")

        if single_line and ("\n" in value or "\r" in value):
            return _failed("value contains a newline but the field is marked single_line")

        if field_name is not None and _echoes_field_name(value, field_name):
            return _failed(f"value echoes the field name {field_name!r} instead of its content")

        if _WRAPPED_IN_QUOTES.match(value):
            return _failed("value is wrapped in quotation marks")

        # Models write both apostrophes; the patterns only spell the straight one.
        value = value.replace("\u2019", "'")

        for pattern in self._meta_patterns:
            if pattern.match(value):
                return _failed(
                    f"value opens with chat meta-commentary (matched {pattern.pattern!r})"
                )

        for pattern in self._refusal_patterns:
            if pattern.match(value):
                return _failed(f"value is a refusal to write it (matched {pattern.pattern!r})")

        for pattern in self._placeholder_patterns:
            if pattern.search(value):
                return _failed(
                    f"value contains an unfilled template placeholder "
                    f"(matched {pattern.pattern!r})"
                )

        for pattern in self._markdown_patterns:
            if pattern.match(value):
                return _failed(
                    f"value has markdown formatting around it (matched {pattern.pattern!r})"
                )

        for pattern in self._trailing_patterns:
            if pattern.search(value):
                return _failed(
                    f"value contains trailing meta-commentary about itself "
                    f"(matched {pattern.pattern!r})"
                )

        return _passed()
