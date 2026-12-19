"""A machine-readable catalog of the schema DSL, introspected from the real models.

:func:`dsl_catalog` walks the ``FieldDef`` discriminated union in :mod:`schemaloom.schema.models`
and reports, per discriminator tag, each model's fields (type, requiredness, description),
so it never drifts from the models. Shared by ``GET /schema/dsl`` (the UI editor) and the
schema-drafting prompt (:mod:`schemaloom.schema_init`); lives in the schema layer so both can
import it without FastAPI.
"""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from typing import Any, Literal, Union, get_args, get_origin

from .models import FakerField, FieldDef

__all__ = ["dsl_catalog"]

# Wire-friendly names for the Python types the DSL field models use (lookup is by exact
# type, so bool maps to "boolean", never mistaken for an integer).
_TYPE_NAMES: dict[type, str] = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "float",
    datetime: "datetime",
}

# The only relation constraint grammar the loader accepts today (see Constraint in .models).
_CONSTRAINT_GRAMMAR: dict[str, Any] = {
    "supported": ["!= <relation_name>"],
    "note": (
        "Relation constraints support only inequality against a sibling relation of the "
        "same entity, written '!= <relation_name>' (e.g. '!= sender')."
    ),
}


def _render_type(annotation: Any) -> str:
    """Render a pydantic annotation as a wire-friendly type name.

    ``Optional[X]`` unwraps to ``X``; ``Literal[...]`` reports its members' type; any
    ``list[...]`` is ``"list"``; unknown types fall back to their lowercased class name.

    Args:
        annotation: The ``FieldInfo.annotation`` of a schema field.

    Returns:
        A short type name such as ``"string"``, ``"integer"``, ``"list"``.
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

    Args:
        field_def: The ``FieldDef`` annotated union type.

    Yields:
        Tuples of the discriminator tag and the pydantic model bound to it.
    """
    union_type, _discriminator = get_args(field_def)
    for member in get_args(union_type):
        model, *metadata = get_args(member)
        tag = next(meta.tag for meta in metadata if hasattr(meta, "tag"))
        yield tag, model


@lru_cache(maxsize=1)
def _catalog() -> dict[str, Any]:
    """Build the DSL catalog once by introspecting the real field models (memoised)."""
    tags: dict[str, Any] = {}
    for tag, model in _iter_tagged_members(FieldDef):
        fields: list[dict[str, Any]] = []
        for name, info in model.model_fields.items():
            entry: dict[str, Any] = {
                # The alias is the key a user writes in the DSL (e.g. ``from`` for
                # DerivedRule.from_fields); fall back to the field name.
                "name": info.alias or name,
                "type": _render_type(info.annotation),
                "required": info.is_required(),
                "description": info.description,
            }
            if model is FakerField and name == "provider":
                # Faker provider values are not enumerated here (open string).
                entry["closed_list"] = False
            fields.append(entry)
        tags[tag] = {"fields": fields}
    return {"tags": tags, "constraint_grammar": _CONSTRAINT_GRAMMAR}


def dsl_catalog() -> dict[str, Any]:
    """Return the DSL catalog: every discriminator tag with its field list.

    Returns:
        A JSON-serialisable mapping with ``tags`` (per tag, its ``fields`` — each ``name``,
        ``type``, ``required``, ``description``) and ``constraint_grammar``. Memoised and
        shared, so treat it as read-only.
    """
    return _catalog()
