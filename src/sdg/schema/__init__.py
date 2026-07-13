"""Schema layer: the synthetic-data-generator DSL and its loader.

Public surface:

- :class:`Schema` and the field/entity/relation models that make up the DSL.
- :func:`load_schema` / :func:`load_schema_from_dict` to parse and validate.
- :class:`SchemaValidationError` for human-readable validation failures.
- :func:`list_templates` for the built-in starting-point schemas.
"""

from .loader import SchemaValidationError, load_schema, load_schema_from_dict
from .models import (
    CategoricalRule,
    Constraint,
    ContextRef,
    DatetimeRule,
    DerivedRule,
    EntityDef,
    FakerField,
    FieldDef,
    LLMField,
    NormalRule,
    RelationDef,
    Schema,
    UniformRule,
)
from .templates import list_templates

__all__ = [
    "CategoricalRule",
    "Constraint",
    "ContextRef",
    "DatetimeRule",
    "DerivedRule",
    "EntityDef",
    "FakerField",
    "FieldDef",
    "LLMField",
    "NormalRule",
    "RelationDef",
    "Schema",
    "SchemaValidationError",
    "UniformRule",
    "list_templates",
    "load_schema",
    "load_schema_from_dict",
]
