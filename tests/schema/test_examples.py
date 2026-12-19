"""Every shipped example schema still loads, resolves and generates.

The `generated/` examples are verbatim `schemaloom init` drafts that exposed the defects analysed
in ``docs/``; keeping them under test means a later change to the DSL, the loader or the
generators is checked against the exact schemas that produced those findings, offline and
without a provider (structural generation only — ``llm`` fields stay ``None``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema
from schemaloom.schema.types import derive_types

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples" / "schemas"
EXAMPLE_PATHS = sorted(EXAMPLES_DIR.rglob("*.yaml"))
# Rows are capped per entity: this asserts the schemas still work, not how big they are.
_ROWS = 3


def _ids(paths: list[Path]) -> list[str]:
    return [str(path.relative_to(EXAMPLES_DIR)).replace("\\", "/") for path in paths]


def test_the_expected_examples_are_present() -> None:
    """A renamed or deleted example should fail loudly, not silently stop being tested."""
    assert _ids(EXAMPLE_PATHS) == [
        "emails.yaml",
        "generated/bug_tracker.yaml",
        "generated/bug_tracker_conditional.yaml",
        "generated/course_feedback.yaml",
        "generated/flight_incidents.yaml",
        "generated/inmuebles.yaml",
        "generated/job_applications.yaml",
        "people.yaml",
    ]


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=_ids(EXAMPLE_PATHS))
def test_example_loads_and_resolves_its_generation_order(path: Path) -> None:
    schema = load_schema(path)

    assert schema.name
    assert schema.entities
    # Topological order covers every entity, so no cycle and no orphan.
    assert set(schema.entity_order()) == set(schema.entities)
    for entity in schema.entities:
        assert set(schema.field_order(entity)) == set(schema.entities[entity].fields)


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=_ids(EXAMPLE_PATHS))
def test_example_generates_structurally_and_keeps_referential_integrity(path: Path) -> None:
    schema = load_schema(path)
    for entity in schema.entities.values():
        entity.count = min(entity.count, _ROWS)

    data = StructuralGenerator(schema, seed=21).generate_all()

    for name, entity in schema.entities.items():
        rows = data[name]
        assert len(rows) == entity.count
        assert list(rows[0]) == list(entity.relations) + list(entity.fields)
        # llm fields wait for the semantic stage; everything else is filled.
        for field_name, field_def in entity.fields.items():
            filled = [row[field_name] for row in rows]
            if field_def.generation_type == "llm":
                assert all(value is None for value in filled)
            else:
                assert all(value is not None for value in filled)
        # Every foreign key points at a row that exists.
        for relation_name, relation in entity.relations.items():
            target_id = next(iter(schema.entities[relation.entity].fields))
            valid = {row[target_id] for row in data[relation.entity]}
            assert {row[relation_name] for row in rows} <= valid


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=_ids(EXAMPLE_PATHS))
def test_example_derives_a_column_type_for_every_exported_column(path: Path) -> None:
    """The typed exporters (Parquet/HF/SQL) need a type per column, derived from the schema."""
    schema = load_schema(path)

    types = derive_types(schema)

    for name, entity in schema.entities.items():
        assert set(types[name]) == set(entity.relations) | set(entity.fields)


@pytest.mark.parametrize("path", EXAMPLE_PATHS, ids=_ids(EXAMPLE_PATHS))
def test_example_generation_is_reproducible_for_a_seed(path: Path) -> None:
    schema_a, schema_b = load_schema(path), load_schema(path)
    for schema in (schema_a, schema_b):
        for entity in schema.entities.values():
            entity.count = min(entity.count, _ROWS)

    assert (
        StructuralGenerator(schema_a, seed=21).generate_all()
        == StructuralGenerator(schema_b, seed=21).generate_all()
    )
