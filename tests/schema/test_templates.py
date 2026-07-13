"""The built-in template catalog: shape, completeness, and that every template validates."""

from pathlib import Path

import pytest
import yaml

from sdg.schema import list_templates, load_schema, load_schema_from_dict

EXPECTED_NAMES = [
    "emails",
    "iot_sensors",
    "ecommerce_orders",
    "tech_support",
    "social_reviews",
    "financial_transactions",
]


def test_catalog_has_the_six_templates_in_order() -> None:
    names = [template["name"] for template in list_templates()]
    assert names == EXPECTED_NAMES


def test_every_template_exposes_name_description_content() -> None:
    for template in list_templates():
        assert set(template) == {"name", "description", "content"}
        assert template["name"]
        # The description feeds both the picker UI and the few-shot prompt: it must be a
        # single non-empty line.
        assert template["description"].strip()
        assert "\n" not in template["description"]
        assert template["content"].strip()


@pytest.mark.parametrize("name", EXPECTED_NAMES)
def test_template_content_validates_through_the_real_loader(name: str) -> None:
    template = next(entry for entry in list_templates() if entry["name"] == name)

    schema = load_schema_from_dict(yaml.safe_load(template["content"]))

    assert schema.entities
    # The dependency graph is acyclic and resolvable for every entity — the same check the
    # pipeline performs before generating anything.
    for entity in schema.entity_order():
        schema.field_order(entity)


@pytest.mark.parametrize("name", EXPECTED_NAMES)
def test_template_content_validates_as_a_file(name: str, tmp_path: Path) -> None:
    template = next(entry for entry in list_templates() if entry["name"] == name)
    path = tmp_path / f"{name}.yaml"
    path.write_text(template["content"], encoding="utf-8")

    assert load_schema(path).name


def test_returned_mappings_are_copies_and_do_not_corrupt_the_cache() -> None:
    first = list_templates()
    first[0]["content"] = "tampered"

    assert list_templates()[0]["content"] != "tampered"
