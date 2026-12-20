"""Every schema fragment and derivation shown in the README must really work."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from schemaloom import schema_ddl
from schemaloom.generators import structural
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema_from_dict

_README = Path(__file__).resolve().parents[1] / "README.md"
_FENCE = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
_PLACEHOLDER_FIELD = {"generation_type": "faker", "provider": "word"}


def _blocks(language: str) -> list[str]:
    text = _README.read_text(encoding="utf-8")
    return [body for lang, body in _FENCE.findall(text) if lang == language]


def _entity() -> dict[str, Any]:
    return {"count": 3, "fields": {"row_id": {"generation_type": "faker", "provider": "uuid4"}}}


def _as_schema(fragment: dict[str, Any]) -> dict[str, Any]:
    """Wrap a README fragment into a full schema.

    Fragments leave out what their prose already explains, so whatever one refers to but does
    not define (a related entity, a context field) is added as a placeholder. Nothing the
    fragment does define is touched.
    """
    if "entities" in fragment:
        schema = {"name": "readme", **fragment}
    else:
        entity = _entity()
        entity["fields"].update(fragment)
        schema = {"name": "readme", "entities": {"item": entity}}

    entities = schema["entities"]
    for entity in list(entities.values()):
        relations = entity.setdefault("relations", {})
        fields = entity["fields"]
        for definition in list(fields.values()):
            references = list(definition.get("from", []))
            if "when" in definition:
                references.append(definition["when"]["field"])
            for reference in definition.get("context", []):
                if isinstance(reference, str):
                    references.append(reference)
                elif "relation" in reference:
                    references.append(f"{reference['relation']}.{reference['field']}")
                else:
                    references.append(reference["field"])
            for reference in references:
                relation, dot, name = reference.rpartition(".")
                if not dot:
                    fields.setdefault(name, _PLACEHOLDER_FIELD)
                    continue
                target = relations.setdefault(relation, {"entity": relation})["entity"]
                entities.setdefault(target, _entity())
                entities[target]["fields"].setdefault(name, _PLACEHOLDER_FIELD)
        for relation in relations.values():
            entities.setdefault(relation["entity"], _entity())
    return schema


@pytest.fixture
def readme_derivations(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the README's own registration code against a copy of the registry."""
    monkeypatch.setattr(structural, "_DERIVATIONS", dict(structural._DERIVATIONS))
    snippets = [block for block in _blocks("python") if "register_derivation(" in block]
    assert snippets, "the README no longer shows how to register a derivation"
    for snippet in snippets:
        exec(snippet, {})


def test_the_readme_still_has_schema_fragments() -> None:
    """Guards the parametrised test below against silently matching nothing."""
    assert len(_blocks("yaml")) >= 5


@pytest.mark.parametrize("block", _blocks("yaml"))
def test_readme_schema_fragment_loads_and_generates(block: str, readme_derivations: None) -> None:
    schema = load_schema_from_dict(_as_schema(yaml.safe_load(block)))

    # Loading alone is not enough: an unknown provider or an unregistered derivation only
    # surfaces when the generator is built.
    rows = StructuralGenerator(schema, seed=1).generate_all()

    assert all(rows[name] for name in schema.entities)


def test_readme_fragments_need_only_the_documented_registration() -> None:
    """Without the custom registration, exactly the fragment that documents it fails."""
    failing = []
    for block in _blocks("yaml"):
        schema = load_schema_from_dict(_as_schema(yaml.safe_load(block)))
        try:
            StructuralGenerator(schema, seed=1)
        except structural.UnknownDerivationError:
            failing.append(block)

    assert len(failing) == 1
    assert "reference:" in failing[0]


def test_readme_formulas_compute_the_documented_values() -> None:
    block = next(block for block in _blocks("yaml") if "total:" in block)
    rows = StructuralGenerator(
        load_schema_from_dict(_as_schema(yaml.safe_load(block)))
    ).generate_all()

    for row in rows["item"]:
        assert row["total"] == round(row["price"] * row["quantity"], 2)
        assert (row["due"] - row["ordered"]).days == 30


def test_the_readme_shows_the_tables_its_schema_gives() -> None:
    [sql] = _blocks("sql")
    schema = next(block for block in _blocks("yaml") if "name: helpdesk" in block)

    assert sql == schema_ddl(load_schema_from_dict(yaml.safe_load(schema)))
