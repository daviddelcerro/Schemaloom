"""A machine-readable catalog of the schema DSL, introspected from the real models.

There is exactly one description of the DSL in this project, and it is not written by
hand: :func:`dsl_catalog` walks the ``FieldDef`` discriminated union declared in
:mod:`sdg.schema.models` and reports, per discriminator tag, the model's fields with their
type, requiredness, and description. Add, rename, or remove a tagged rule model and this
output changes with it — a transcribed copy could not make that promise.

Two consumers share it, and must keep sharing it:

- ``GET /schema/dsl`` (:mod:`sdg.interfaces.api`), which the web UI's editor reads;
- the schema-drafting prompt (:mod:`sdg.schema_init`), which teaches an LLM the grammar.

It therefore lives in the schema layer — framework-agnostic, importable without FastAPI —
rather than inside the API module that first exposed it.
"""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Any, Literal, Union, get_args, get_origin

from .models import FakerField, FieldDef

__all__ = ["dsl_catalog"]

# Simple, wire-friendly names for the Python types the DSL field models use. bool is
# checked before int would matter because lookup is by exact type, so ``bool`` maps to
# "boolean" rather than being mistaken for an integer.
_TYPE_NAMES: dict[type, str] = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "float",
    datetime: "datetime",
}

# The only relation constraint grammar the schema loader accepts today. Surfaced here so
# every consumer has a single source of truth for this fact (see Constraint in .models).
_CONSTRAINT_GRAMMAR: dict[str, Any] = {
    "supported": ["!= <relation_name>"],
    "note": (
        "Relation constraints support only inequality against a sibling relation of the "
        "same entity, written '!= <relation_name>' (e.g. '!= sender')."
    ),
}


def _render_type(annotation: Any) -> str:
    """Render a pydantic field annotation as a simple, wire-friendly type name.

    ``Optional[X]`` is unwrapped to ``X``; ``Literal[...]`` reports the type of its
    members (the DSL literals are all strings, so they render as ``"string"``); any
    ``list[...]`` renders as ``"list"``. Unknown types fall back to their lowercased
    class name so the catalog degrades gracefully rather than crashing.

    Args:
        annotation: The ``FieldInfo.annotation`` of a schema field.

    Returns:
        A short type name such as ``"string"``, ``"integer"``, ``"list"``, etc.
    """
    origin = get_origin(annotation)
    if origin is Union:
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return _render_type(members[0])
        return "union"
    if origin is Literal:
        values = get_args(annotation)
        return _render_type(type(values[0])) if values else "string"
    if origin is list:
        return "list"
    if isinstance(annotation, type):
        if annotation in _TYPE_NAMES:
            return _TYPE_NAMES[annotation]
        return annotation.__name__.lower()
    return str(annotation)


def _iter_tagged_members(field_def: Any) -> Any:
    """Yield ``(tag, model)`` pairs from the ``FieldDef`` discriminated union.

    Walks the ``Annotated[Union[Annotated[Model, Tag(...)], ...], Discriminator]``
    structure declared in :mod:`sdg.schema.models`, so the catalog is derived from the
    real union membership: adding, removing, or renaming a tagged field model changes
    this output automatically.

    Args:
        field_def: The ``FieldDef`` annotated union type.

    Yields:
        Tuples of the discriminator tag string and the pydantic model bound to it.
    """
    union_type, _discriminator = get_args(field_def)
    for member in get_args(union_type):
        model, *metadata = get_args(member)
        tag = next(meta.tag for meta in metadata if hasattr(meta, "tag"))
        yield tag, model


@lru_cache(maxsize=1)
def _catalog() -> dict[str, Any]:
    """Build the DSL catalog once by introspecting the real schema field models.

    The payload is static per backend build (it depends only on the model definitions,
    never on request state), so it is computed a single time and memoised.

    Returns:
        A JSON-serialisable catalog: per discriminator tag, its ordered field list; plus
        the relation-constraint grammar note.
    """
    tags: dict[str, Any] = {}
    for tag, model in _iter_tagged_members(FieldDef):
        fields: list[dict[str, Any]] = []
        for name, info in model.model_fields.items():
            entry: dict[str, Any] = {
                # The alias is the key a user writes in the DSL (e.g. ``from`` for
                # DerivedRule.from_fields); fall back to the field name otherwise.
                "name": info.alias or name,
                "type": _render_type(info.annotation),
                "required": info.is_required(),
                # None where phase 1 has not yet added a Field(description=...) — emitted
                # as null, never fabricated.
                "description": info.description,
            }
            if model is FakerField and name == "provider":
                # Provider values are not enumerated here: pulling the live Faker provider
                # list is deferred to separate future work. Flag it as an open string.
                entry["closed_list"] = False
            fields.append(entry)
        tags[tag] = {"fields": fields}
    return {"tags": tags, "constraint_grammar": _CONSTRAINT_GRAMMAR}


def dsl_catalog() -> dict[str, Any]:
    """Return the DSL catalog: every discriminator tag with its field list.

    Returns:
        A JSON-serialisable mapping with two keys: ``tags`` (per discriminator tag —
        ``faker``, ``llm``, ``normal``, ``uniform``, ``categorical``,
        ``datetime_distribution``, ``derived`` — the model's ``fields``, each with
        ``name``, ``type``, ``required`` and ``description``), and
        ``constraint_grammar`` (the supported relation-constraint syntax). The payload is
        static per backend build and memoised; the returned mapping is the shared instance
        and must be treated as read-only.
    """
    return _catalog()
