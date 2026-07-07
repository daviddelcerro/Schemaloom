"""Schema layer: the synthetic-data-generator DSL and its loader.

Public surface:

- :class:`Schema` and the field/entity/relation models that make up the DSL.
- :func:`load_schema` / :func:`load_schema_from_dict` to parse and validate.
- :class:`SchemaValidationError` for human-readable validation failures.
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
    "load_schema",
    "load_schema_from_dict",
]
