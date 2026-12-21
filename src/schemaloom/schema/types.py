"""Logical column types derived from a schema, for the typed exporters (Parquet, HF).

A typed sink needs the full column type before the first row: a ``ParquetWriter`` is built
from a ``pa.schema`` and a ``ClassLabel`` needs the class list. Both come from the schema,
never from inferring on generated data.

Five logical types cover what the generator produces (``STRING``, ``INT``, ``FLOAT``,
``BOOL``, ``DATETIME``), plus ``enum_classes`` on a closed all-string categorical (the only
shape that maps to a ``ClassLabel``). Derivation is a ``generator -> type`` mapping; an
unmapped Faker provider or a ``derived`` field without ``dtype`` falls back to ``STRING`` with
a warning. Columns are emitted in row-key order (relations first, then fields).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from itertools import islice, product
from typing import Any, Optional

from .formula import FormulaError, FormulaTypeError
from .models import (
    CategoricalRule,
    DatetimeRule,
    DerivedRule,
    FakerField,
    LLMField,
    NormalRule,
    Schema,
    UniformRule,
)

_logger = logging.getLogger(__name__)


class LogicalType(Enum):
    """The logical column types the generator can produce."""

    STRING = "string"
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    DATETIME = "datetime"


@dataclass(frozen=True)
class ColumnType:
    """The derived type of one exported column.

    Attributes:
        logical: The column's logical type.
        enum_classes: Ordered class list for a closed all-string categorical, else ``None``.
    """

    logical: LogicalType
    enum_classes: Optional[tuple[str, ...]] = None


# Common Faker providers to their logical type. Rescues non-string providers from the
# STRING fallback and suppresses the fallback warning on known string providers. Kept
# small: anything unlisted falls back to STRING with a warning.
_FAKER_PROVIDER_TYPES: dict[str, LogicalType] = {
    # string
    "name": LogicalType.STRING,
    "first_name": LogicalType.STRING,
    "last_name": LogicalType.STRING,
    "prefix": LogicalType.STRING,
    "suffix": LogicalType.STRING,
    "user_name": LogicalType.STRING,
    "email": LogicalType.STRING,
    "safe_email": LogicalType.STRING,
    "free_email": LogicalType.STRING,
    "company_email": LogicalType.STRING,
    "ascii_email": LogicalType.STRING,
    "uuid4": LogicalType.STRING,
    "password": LogicalType.STRING,
    "sha256": LogicalType.STRING,
    "md5": LogicalType.STRING,
    "phone_number": LogicalType.STRING,
    "msisdn": LogicalType.STRING,
    "address": LogicalType.STRING,
    "street_address": LogicalType.STRING,
    "street_name": LogicalType.STRING,
    "building_number": LogicalType.STRING,
    "city": LogicalType.STRING,
    "state": LogicalType.STRING,
    "country": LogicalType.STRING,
    "country_code": LogicalType.STRING,
    "postcode": LogicalType.STRING,
    "currency_code": LogicalType.STRING,
    "currency_name": LogicalType.STRING,
    "company": LogicalType.STRING,
    "job": LogicalType.STRING,
    "word": LogicalType.STRING,
    "sentence": LogicalType.STRING,
    "paragraph": LogicalType.STRING,
    "text": LogicalType.STRING,
    "url": LogicalType.STRING,
    "uri": LogicalType.STRING,
    "domain_name": LogicalType.STRING,
    "hostname": LogicalType.STRING,
    "ipv4": LogicalType.STRING,
    "ipv6": LogicalType.STRING,
    "mac_address": LogicalType.STRING,
    "file_name": LogicalType.STRING,
    "file_path": LogicalType.STRING,
    "mime_type": LogicalType.STRING,
    "color_name": LogicalType.STRING,
    "hex_color": LogicalType.STRING,
    "license_plate": LogicalType.STRING,
    "iban": LogicalType.STRING,
    "credit_card_number": LogicalType.STRING,
    "ssn": LogicalType.STRING,
    "language_name": LogicalType.STRING,
    "locale": LogicalType.STRING,
    "timezone": LogicalType.STRING,
    # int
    "pyint": LogicalType.INT,
    "random_int": LogicalType.INT,
    "random_number": LogicalType.INT,
    # float
    "pyfloat": LogicalType.FLOAT,
    # bool
    "boolean": LogicalType.BOOL,
    "pybool": LogicalType.BOOL,
    # datetime (only providers returning datetime.datetime; date/string ones fall back)
    "date_time": LogicalType.DATETIME,
    "date_time_this_century": LogicalType.DATETIME,
    "date_time_this_decade": LogicalType.DATETIME,
    "date_time_this_year": LogicalType.DATETIME,
    "date_time_this_month": LogicalType.DATETIME,
    "past_datetime": LogicalType.DATETIME,
    "future_datetime": LogicalType.DATETIME,
}


def is_typed_provider(provider: str) -> bool:
    """Return whether a Faker provider has a known type, rather than falling back to text."""
    return provider in _FAKER_PROVIDER_TYPES


def _element_logical(value: object) -> LogicalType:
    """Return the logical type of a categorical choice (``bool`` before ``int``)."""
    if isinstance(value, bool):
        return LogicalType.BOOL
    if isinstance(value, int):
        return LogicalType.INT
    if isinstance(value, float):
        return LogicalType.FLOAT
    return LogicalType.STRING


def _categorical_type(field: CategoricalRule, entity: str, column: str) -> ColumnType:
    """Type a categorical: shared scalar for homogeneous choices (classes if all-string).

    Whole and decimal numbers together are decimal: ``[1, 2.5]`` is a list of numbers.

    Heterogeneous choices (e.g. ``[1, "two", true]``) are almost always a schema error, so
    the column resolves to ``STRING`` with a warning rather than guessing a scalar type.
    """
    kinds = {_element_logical(choice) for choice in field.choices}
    if kinds == {LogicalType.INT, LogicalType.FLOAT}:
        return ColumnType(LogicalType.FLOAT)
    if len(kinds) == 1:
        logical = next(iter(kinds))
        if logical is LogicalType.STRING:
            return ColumnType(
                LogicalType.STRING,
                enum_classes=tuple(str(choice) for choice in field.choices),
            )
        return ColumnType(logical)
    _logger.warning(
        "entity %r, column %r: categorical has heterogeneous choices %r; exporting as "
        "string (homogeneous choices are expected; this is almost always a schema error)",
        entity,
        column,
        field.choices,
    )
    return ColumnType(LogicalType.STRING)


def _faker_type(field: FakerField, entity: str, column: str, warn: bool) -> ColumnType:
    """Type a Faker field from the provider map, else fall back to STRING (warns if ``warn``)."""
    logical = _FAKER_PROVIDER_TYPES.get(field.provider)
    if logical is not None:
        return ColumnType(logical)
    if warn:
        _logger.warning(
            "entity %r, column %r: Faker provider %r is not in the type map; exporting "
            "as string. If it produces a non-string value, add it to the provider map.",
            entity,
            column,
            field.provider,
        )
    return ColumnType(LogicalType.STRING)


def _field_type(field: object, entity: str, column: str, *, warn: bool = True) -> ColumnType:
    """Return the :class:`ColumnType` for one field definition.

    ``warn`` is silenced when a relation resolves this field indirectly, so the fallback
    warning fires once — when the field is typed as its own column.
    """
    if isinstance(field, FakerField):
        return _faker_type(field, entity, column, warn)
    if isinstance(field, (NormalRule, UniformRule)):
        return ColumnType(LogicalType.INT if field.dtype == "int" else LogicalType.FLOAT)
    if isinstance(field, CategoricalRule):
        return _categorical_type(field, entity, column)
    if isinstance(field, DatetimeRule):
        return ColumnType(LogicalType.DATETIME)
    if isinstance(field, LLMField):
        return ColumnType(LogicalType.STRING)
    if isinstance(field, DerivedRule) and field.dtype is not None:
        return ColumnType(LogicalType(field.dtype))
    if warn:
        _logger.warning(
            "entity %r, column %r: derived field without a dtype; exporting as string. "
            "Declare its dtype if it is not text.",
            entity,
            column,
        )
    return ColumnType(LogicalType.STRING)


def derive_types(schema: Schema) -> dict[str, dict[str, ColumnType]]:
    """Derive every column's type per entity, in row-key order (relations, then fields).

    A relation inherits the type of the referenced entity's first declared field (the
    foreign-key identifying-value convention). The column order matches the structural
    generator's row keys — a typed exporter relies on it to align columns with values.

    Args:
        schema: A validated schema.

    Returns:
        ``{entity_name: {column_name: ColumnType}}``.
    """
    result: dict[str, dict[str, ColumnType]] = {}
    for entity_name, entity in schema.entities.items():
        columns: dict[str, ColumnType] = {}
        for rel_name, rel in entity.relations.items():
            target = schema.entities[rel.entity]
            first_field_name = next(iter(target.fields))
            # warn=False: the target field warns when typed as its own column.
            columns[rel_name] = _field_type(
                target.fields[first_field_name], rel.entity, first_field_name, warn=False
            )
        for field_name, field in entity.fields.items():
            columns[field_name] = _field_type(field, entity_name, field_name)
        result[entity_name] = columns
    return result


# One stand-in value per type; which one does not matter, only its type does.
_SAMPLES: dict[LogicalType, Any] = {
    LogicalType.STRING: "x",
    LogicalType.INT: 7,
    LogicalType.FLOAT: 7.5,
    LogicalType.BOOL: True,
    LogicalType.DATETIME: datetime(2024, 1, 1),
}

_MAX_TRIALS = 200


def _sample_values(field: object) -> Optional[list[Any]]:
    """Return values of the types ``field`` can hold, or ``None`` if they are not known.

    A categorical gives all its choices, so that both sides of a condition on it are tried.
    """
    if isinstance(field, CategoricalRule):
        return list(field.choices)
    if isinstance(field, FakerField):
        logical = _FAKER_PROVIDER_TYPES.get(field.provider)
        return None if logical is None else [_SAMPLES[logical]]
    if isinstance(field, DerivedRule) and field.dtype is None:
        return None
    return [_SAMPLES[_field_type(field, "", "", warn=False).logical]]


def formula_type_errors(schema: Schema) -> list[str]:
    """Try every formula on stand-in values and report those that mix or return wrong types.

    Catches ``name + price``, or a number without its ``dtype``, when the schema loads rather
    than in the middle of a run. Only type errors count: a division by zero may come from the
    stand-in values. Formulas over a field of unknown type are skipped.

    Args:
        schema: A schema whose references have already been checked.

    Returns:
        One message per failing formula.
    """
    errors: list[str] = []
    for entity_name, entity in schema.entities.items():
        for field_name, field in entity.fields.items():
            if not isinstance(field, DerivedRule) or field.formula is None:
                continue
            samples = [_sample_values(entity.fields[name]) for name in field.from_fields]
            known = [values for values in samples if values is not None]
            if len(known) != len(samples):
                continue
            for values in islice(product(*known), _MAX_TRIALS):
                try:
                    field.compute(dict(zip(field.from_fields, values)))
                except FormulaTypeError as exc:
                    errors.append(f"Entity {entity_name!r}, field {field_name!r}: {exc}")
                    break
                except FormulaError:
                    continue
    return errors
