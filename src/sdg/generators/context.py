"""Prompt-context interpolation for ``llm`` fields.

This is the single place where a row's already-generated values are interpolated
into an ``llm`` field's prompt template. Every semantic field, regardless of the
entity it belongs to, builds its prompt through :func:`build_prompt`; no other
module reimplements this logic.

Interpolation syntax
--------------------
A prompt template refers to context values with brace placeholders that mirror the
schema's context-reference grammar exactly:

- ``{field}`` for a value of the same row
  (a :class:`~sdg.schema.models.ContextRef` with ``relation is None``);
- ``{relation.field}`` for a value one relation hop away
  (``relation`` names the relation, ``field`` the target entity's field).

The placeholder text is the reference's original ``raw`` string wrapped in braces,
so ``context: ["sender.full_name"]`` is interpolated wherever ``{sender.full_name}``
appears. Braces that do not correspond to a declared context reference are left
untouched, so a template may still contain literal braces.

A referenced value that is missing at call time (an absent key or a value still
``None`` because a dependency was not generated first) is a bug in generation
ordering, not user input: :func:`build_prompt` raises :class:`PromptContextError`
rather than silently interpolating an empty string. Schema validation and the
structural/semantic generation order guarantee this never happens in correct runs;
the check exists to make an ordering regression fail loudly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..schema.models import ContextRef, LLMField


class PromptContextError(RuntimeError):
    """A context reference could not be resolved when building a prompt.

    This signals an internal ordering/generation bug (a referenced value is absent
    or not yet generated), never invalid user input — reference validity is proven
    at schema load time.
    """


def build_prompt(
    field_def: LLMField,
    row: dict[str, Any],
    related_rows: dict[str, dict[str, Any]],
    *,
    rejected_values: Sequence[str] = (),
    rejection_reason: str | None = None,
) -> str:
    """Interpolate a row's context values into an ``llm`` field's prompt template.

    Args:
        field_def: The ``llm`` field whose ``prompt`` template and ``context``
            references drive interpolation.
        row: This entity's row generated so far. Same-entity references
            (``{field}``) resolve against it, so earlier-generated fields — including
            earlier ``llm`` fields — are visible here.
        related_rows: The already-generated target row for each relation this row
            participates in, keyed by relation name. Cross-relation references
            (``{relation.field}``) resolve against these.
        rejected_values: Previously rejected value(s) for this field, oldest first. When
            non-empty (the curation regeneration path), the actual rejected text is
            appended as negative context so the model produces something meaningfully
            different rather than repeating a byte-identical output. Empty (the default)
            leaves the baseline prompt untouched.
        rejection_reason: Why the most recent attempt was rejected, surfaced to the model
            alongside the rejected text(s). Ignored when ``rejected_values`` is empty.

    Returns:
        The prompt template with every declared context placeholder replaced by the
        string form of its resolved value, plus a negative-context block when
        ``rejected_values`` is supplied.

    Raises:
        PromptContextError: If a referenced value is absent or still ``None``,
            indicating a generation-ordering bug rather than user error.
    """
    prompt = field_def.prompt
    for ref in field_def.context:
        value = _resolve(ref, row, related_rows)
        prompt = prompt.replace("{" + ref.raw + "}", str(value))
    if rejected_values:
        prompt += _negative_context(rejected_values, rejection_reason)
    return prompt


def _negative_context(rejected_values: Sequence[str], rejection_reason: str | None) -> str:
    """Render the rejected-attempt block appended to a regeneration prompt.

    Naming the exact rejected text (not merely "try again") is what lets a
    low-temperature model diverge from an output it would otherwise reproduce verbatim.
    """
    lines = [
        "",
        "",
        "The following previous attempt(s) for this field were rejected and must not be "
        "repeated. Produce a response that is meaningfully different from them in both "
        "wording and content:",
    ]
    for index, value in enumerate(rejected_values, start=1):
        lines.append(f"Rejected attempt {index}: {value!r}")
    if rejection_reason:
        lines.append(f"Reason the most recent attempt was rejected: {rejection_reason}")
    return "\n".join(lines)


def _resolve(
    ref: ContextRef,
    row: dict[str, Any],
    related_rows: dict[str, dict[str, Any]],
) -> Any:
    """Resolve a single context reference to its value, or raise on a bug."""
    if ref.relation is None:
        if ref.field not in row:
            raise PromptContextError(
                f"context reference {ref.raw!r} points to same-entity field "
                f"{ref.field!r}, which is absent from the row; this indicates a "
                "field-ordering bug"
            )
        value = row[ref.field]
        source = f"same-entity field {ref.field!r}"
    else:
        if ref.relation not in related_rows:
            raise PromptContextError(
                f"context reference {ref.raw!r} uses relation {ref.relation!r}, for "
                "which no target row was provided; this indicates a relation-"
                "resolution bug"
            )
        target = related_rows[ref.relation]
        if ref.field not in target:
            raise PromptContextError(
                f"context reference {ref.raw!r} points to field {ref.field!r} on the "
                f"target row of relation {ref.relation!r}, which is absent from that "
                "row; this indicates a relation-resolution bug"
            )
        value = target[ref.field]
        source = f"field {ref.field!r} across relation {ref.relation!r}"

    if value is None:
        raise PromptContextError(
            f"context reference {ref.raw!r} resolved {source} to None; the value was "
            "not generated before this field, which indicates a generation-ordering bug"
        )
    return value
