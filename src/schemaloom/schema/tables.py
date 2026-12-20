"""The relational shape of a schema: tables, keys and which columns may be empty.

Free of any SQL dialect or library. The DDL and the SQL exporters all read it, so they cannot
disagree about a constraint.

Keys follow the foreign-key convention: an entity's first declared field is its primary key,
and each relation is a foreign key to the primary key of its target.

A column is ``NOT NULL`` only when generation guarantees a value; see :func:`is_nullable`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import DerivedRule, EntityDef, FakerField, LLMField, Schema
from .types import LogicalType, derive_types, is_typed_provider


@dataclass(frozen=True)
class ColumnSpec:
    """One column: its name, logical type and whether it may be empty."""

    name: str
    logical: LogicalType
    nullable: bool


@dataclass(frozen=True)
class ForeignKeySpec:
    """``column`` points at ``target_column``, the primary key of ``target_table``."""

    column: str
    target_table: str
    target_column: str


@dataclass(frozen=True)
class TableSpec:
    """One entity as a table; ``columns`` are in the order of the generated rows' keys."""

    name: str
    columns: tuple[ColumnSpec, ...]
    primary_key: str
    foreign_keys: tuple[ForeignKeySpec, ...] = ()


def is_nullable(entity: EntityDef, name: str) -> bool:
    """Return whether the field ``name`` may be left empty in a delivered row.

    Not empty: the first field (it identifies the row); every distribution; a Faker field whose
    provider has a known type, which the generator retries and then rejects if it is empty; an
    ``llm`` field without ``when``, because a row that lacks its text is discarded; and a
    formula that neither names ``None`` nor reads a field that may be empty. When in doubt, a
    column is nullable.

    Args:
        entity: The entity that declares the field.
        name: A field of ``entity`` (not a relation, which always has a value).
    """
    if name == next(iter(entity.fields)):
        return False
    field = entity.fields[name]
    if isinstance(field, FakerField):
        return not is_typed_provider(field.provider)
    if isinstance(field, LLMField):
        return field.when is not None
    if isinstance(field, DerivedRule):
        return field.may_compute_none or any(
            is_nullable(entity, source) for source in field.from_fields
        )
    return False


def build_tables(schema: Schema) -> list[TableSpec]:
    """Return one table per entity, every table after the ones its foreign keys point at.

    The order always exists: a schema whose relations form a cycle, or point at their own
    entity, does not load.

    Args:
        schema: A validated schema.
    """
    types = derive_types(schema)
    tables = []
    for ename in schema.entity_order():
        entity = schema.entities[ename]
        tables.append(
            TableSpec(
                name=ename,
                columns=tuple(
                    ColumnSpec(
                        name,
                        column.logical,
                        nullable=name in entity.fields and is_nullable(entity, name),
                    )
                    for name, column in types[ename].items()
                ),
                primary_key=next(iter(entity.fields)),
                foreign_keys=tuple(
                    ForeignKeySpec(
                        rname, rel.entity, next(iter(schema.entities[rel.entity].fields))
                    )
                    for rname, rel in entity.relations.items()
                ),
            )
        )
    return tables
