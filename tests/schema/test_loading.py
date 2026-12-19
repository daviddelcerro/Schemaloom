"""Happy-path loading and cross-format equivalence for the schema layer."""

import json
from pathlib import Path

import pytest
import yaml

from schemaloom.schema import (
    CategoricalRule,
    DatetimeRule,
    FakerField,
    LLMField,
    NormalRule,
    Schema,
    load_schema,
    load_schema_from_dict,
)

EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "examples" / "schemas" / "emails.yaml"


def _valid_schema_dict() -> dict:
    """Return a full, valid emails-between-people schema as a plain dict."""
    return {
        "name": "emails_between_people",
        "seed": 7,
        "entities": {
            "person": {
                "count": 5,
                "fields": {
                    "person_id": {"generation_type": "faker", "provider": "uuid4"},
                    "full_name": {"generation_type": "faker", "provider": "name"},
                    "age": {
                        "generation_type": "rule",
                        "rule": "normal",
                        "mean": 40,
                        "std": 10,
                    },
                    "department": {
                        "generation_type": "rule",
                        "rule": "categorical",
                        "choices": ["eng", "sales"],
                        "weights": [0.7, 0.3],
                    },
                },
            },
            "email_message": {
                "count": 20,
                "relations": {
                    "sender": {"entity": "person"},
                    "recipient": {"entity": "person", "constraint": "!= sender"},
                },
                "fields": {
                    "sent_at": {
                        "generation_type": "rule",
                        "rule": "datetime_distribution",
                        "start": "2024-01-01T00:00:00",
                        "end": "2024-12-31T23:59:59",
                    },
                    "subject": {
                        "generation_type": "llm",
                        "prompt": "Subject from {sender.full_name} to {recipient.full_name}",
                        "context": ["sender.full_name", "recipient.full_name"],
                    },
                    "body": {
                        "generation_type": "llm",
                        "prompt": "Body for {subject} from {sender.full_name}",
                        "context": ["subject", "sender.full_name"],
                    },
                },
            },
        },
    }


def test_happy_path_loads_and_types_fields() -> None:
    schema = load_schema_from_dict(_valid_schema_dict())

    assert isinstance(schema, Schema)
    assert schema.name == "emails_between_people"
    assert schema.seed == 7

    person = schema.entities["person"]
    assert isinstance(person.fields["person_id"], FakerField)
    assert isinstance(person.fields["age"], NormalRule)
    assert isinstance(person.fields["department"], CategoricalRule)

    email = schema.entities["email_message"]
    assert isinstance(email.fields["sent_at"], DatetimeRule)
    assert isinstance(email.fields["subject"], LLMField)

    constraint = email.relations["recipient"].constraint
    assert constraint is not None
    assert constraint.op == "!="
    assert constraint.other == "sender"


def test_entity_order_puts_dependencies_first() -> None:
    schema = load_schema_from_dict(_valid_schema_dict())
    order = schema.entity_order()
    assert order.index("person") < order.index("email_message")


def test_field_order_resolves_llm_dependency_chain() -> None:
    schema = load_schema_from_dict(_valid_schema_dict())
    order = schema.field_order("email_message")
    # body depends on subject (llm -> llm, same entity).
    assert order.index("subject") < order.index("body")


def test_context_reference_is_parsed_not_raw() -> None:
    schema = load_schema_from_dict(_valid_schema_dict())
    subject = schema.entities["email_message"].fields["subject"]
    assert isinstance(subject, LLMField)
    ref = subject.context[0]
    assert ref.relation == "sender"
    assert ref.field == "full_name"
    assert ref.raw == "sender.full_name"


def test_example_file_loads(tmp_path: Path) -> None:
    schema = load_schema(EXAMPLE_PATH)
    assert schema.name == "emails_between_people"
    assert "person" in schema.entities
    assert schema.field_order("email_message").index("subject") < schema.field_order(
        "email_message"
    ).index("body")


def test_yaml_and_json_load_to_identical_models(tmp_path: Path) -> None:
    data = _valid_schema_dict()
    yaml_path = tmp_path / "schema.yaml"
    json_path = tmp_path / "schema.json"
    yaml_path.write_text(yaml.safe_dump(data), encoding="utf-8")
    json_path.write_text(json.dumps(data), encoding="utf-8")

    from_yaml = load_schema(yaml_path)
    from_json = load_schema(json_path)
    assert from_yaml.model_dump() == from_json.model_dump()


def test_unsupported_extension_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "schema.txt"
    bad.write_text("name: x", encoding="utf-8")
    from schemaloom.schema import SchemaValidationError

    with pytest.raises(SchemaValidationError) as exc:
        load_schema(bad)
    assert "extension" in str(exc.value)
