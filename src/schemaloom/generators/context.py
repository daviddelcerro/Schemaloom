"""Prompt-context interpolation for ``llm`` fields — the single place it happens.

A template references context with braces mirroring the schema grammar: ``{field}`` for
the same row, ``{relation.field}`` one relation hop away. The placeholder is the
reference's ``raw`` string in braces; braces with no declared reference are left literal.
A reference missing at call time raises :class:`PromptContextError` rather than
interpolating empty text — that state is an ordering bug, never user input.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

from ..schema.models import ContextRef, LLMField

# Spelled out because ``strftime("%A")`` follows the machine's locale, which would make the
# same schema and seed produce different prompts on different machines.
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


class PromptContextError(RuntimeError):
    """A context reference could not be resolved — an internal ordering bug, not user input."""


def build_prompt(
    field_def: LLMField,
    row: dict[str, Any],
    related_rows: dict[str, dict[str, Any]],
    *,
    rejected_values: Sequence[str] = (),
    rejection_reason: str | None = None,
    avoid_names: Sequence[str] = (),
) -> str:
    """Interpolate a row's context values into an ``llm`` field's prompt template.

    Args:
        field_def: The ``llm`` field whose ``prompt`` and ``context`` drive interpolation.
        row: This entity's row so far; same-entity ``{field}`` references resolve here.
        related_rows: Target row per relation (by relation name); ``{relation.field}``
            references resolve here.
        rejected_values: Previously rejected value(s), oldest first, appended as negative
            context on the regeneration path. Empty leaves the baseline prompt untouched.
        rejection_reason: Why the most recent attempt was rejected. Ignored when
            ``rejected_values`` is empty.
        avoid_names: Names that other rows of the batch already use. Empty leaves the
            prompt untouched.

    Returns:
        The template with placeholders replaced, plus a negative-context block when
        ``rejected_values`` is supplied and a block naming ``avoid_names`` when given.

    Raises:
        PromptContextError: If a referenced value is absent or still ``None``.
    """
    prompt = field_def.prompt
    for ref in field_def.context:
        value = _resolve(ref, row, related_rows)
        prompt = prompt.replace("{" + ref.raw + "}", _render(value))
    prompt += _condition_context(field_def, row)
    if avoid_names:
        prompt += _avoid_context(avoid_names)
    if rejected_values:
        prompt += _negative_context(rejected_values, rejection_reason)
    return prompt


def _render(value: Any) -> str:
    """Return ``value`` as prompt text, naming the weekday of a date.

    Models write weekdays freely but compute them badly from a bare date ("Wednesday,
    January 15" for a Monday). Given one, they can count from it. Naming the calendar quarter
    the same way did not help: over 8 seeds of 12 emails it changed nothing measurable.
    """
    if isinstance(value, date):  # datetime included
        return f"{value} ({_WEEKDAYS[value.weekday()]})"
    return str(value)


def _condition_context(field_def: LLMField, row: dict[str, Any]) -> str:
    """State the ``when`` condition's value, unless the template already interpolates it.

    This field exists on this row *because* that value holds — a resolution note because
    the issue is closed, a damage report because the vehicle came back damaged. Saying so
    is what stops the text describing a state the row is not in. Schemas that already put
    the condition field in their `context` get nothing extra, so their prompts are
    unchanged.
    """
    condition = field_def.when
    if condition is None:
        return ""
    if any(ref.relation is None and ref.field == condition.field for ref in field_def.context):
        return ""
    return (
        f"\n\nThis field applies to this row because its {condition.field} is "
        f"{row.get(condition.field)!r}. Write text consistent with that; do not describe "
        "the row as being in any other state."
    )


def _avoid_context(names: Sequence[str]) -> str:
    """Name what other rows of the batch already invented, so that this one picks others.

    Each row is written without seeing the others, so a model falls back on its favourite
    names. Only the names it invents are listed: the ones the prompt itself supplies are
    never in ``names``, and the sentence says they stay as given.
    """
    return (
        "\n\nOther texts in this dataset already use these invented names: "
        + ", ".join(names)
        + ". Do not reuse them for any person, project or company you invent here; choose "
        "different ones. Names given above stay as they are."
    )


def _negative_context(rejected_values: Sequence[str], rejection_reason: str | None) -> str:
    """Render the rejected-attempt block appended to a regeneration prompt.

    Naming the exact rejected text lets a low-temperature model diverge from what it
    would otherwise reproduce verbatim.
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
