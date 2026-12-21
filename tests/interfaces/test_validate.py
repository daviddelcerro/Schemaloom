"""Tests for the ``POST /validate`` schema-only endpoint (:mod:`schemaloom.interfaces.api`).

Exercises the HTTP boundary with the real loader: a valid schema yields order info plus
per-field ``generation_type``; an invalid one yields structured, per-problem errors.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest
from fastapi.testclient import TestClient

import schemaloom.interfaces.api as api_module
from schemaloom import load_schema_from_dict, schema_ddl

_VALID_SCHEMA: dict[str, Any] = {
    "name": "people_and_mail",
    "seed": 42,
    "entities": {
        "person": {
            "count": 3,
            "fields": {
                "person_id": {"generation_type": "faker", "provider": "uuid4"},
                "full_name": {"generation_type": "faker", "provider": "name"},
                "email": {
                    "generation_type": "rule",
                    "rule": "derived",
                    "from": ["full_name"],
                },
            },
        },
        "email_message": {
            "count": 5,
            "relations": {
                "sender": {"entity": "person"},
                "recipient": {"entity": "person", "constraint": "!= sender"},
            },
            "fields": {
                "subject": {
                    "generation_type": "llm",
                    "prompt": "{sender.full_name}",
                    "context": ["sender.full_name"],
                },
            },
        },
    },
}


def test_validate_valid_schema_returns_200_with_order_and_generation_types() -> None:
    with TestClient(api_module.app) as client:
        response = client.post("/validate", json={"schema": _VALID_SCHEMA})

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "people_and_mail"
    assert body["entity_count"] == 2
    assert body["field_count"] == 4

    # person has no relations, so it must be generated before email_message.
    assert body["entity_order"] == ["person", "email_message"]

    person = body["entities"]["person"]
    # email is derived from full_name, so full_name must precede it in field order.
    assert person["field_order"].index("full_name") < person["field_order"].index("email")

    # generation_type is exposed per field so the graph can colour nodes.
    assert person["fields"]["person_id"]["generation_type"] == "faker"
    assert person["fields"]["email"]["generation_type"] == "rule"
    assert body["entities"]["email_message"]["fields"]["subject"]["generation_type"] == "llm"

    # relations are exposed for entity-to-entity arrows.
    assert body["entities"]["email_message"]["relations"]["sender"]["entity"] == "person"


def test_validate_accepts_a_yaml_string_body() -> None:
    yaml_text = (
        "name: tiny\n"
        "entities:\n"
        "  user:\n"
        "    count: 2\n"
        "    fields:\n"
        "      user_id:\n"
        "        generation_type: faker\n"
        "        provider: uuid4\n"
    )
    with TestClient(api_module.app) as client:
        response = client.post("/validate", json={"schema": yaml_text})

    assert response.status_code == 200
    assert response.json()["entity_count"] == 1


def test_validate_invalid_schema_returns_422_with_structured_errors() -> None:
    broken = {
        "name": "broken",
        "entities": {
            "person": {
                "count": 3,
                "fields": {
                    "age": {
                        "generation_type": "rule",
                        "rule": "normal",
                        "mean": 40,
                        "std": -5,  # invalid: std must be > 0
                    },
                },
            },
        },
    }
    with TestClient(api_module.app) as client:
        response = client.post("/validate", json={"schema": broken})

    assert response.status_code == 422
    errors = response.json()["detail"]["errors"]
    assert isinstance(errors, list) and errors

    # A structured error, not a formatted blob: location fields are separate keys.
    problem = next(e for e in errors if e["field"] == "age")
    assert problem["entity"] == "person"
    assert "std" in problem["message"].lower()
    assert set(problem.keys()) == {"entity", "field", "key", "message", "type", "input", "ctx"}


def test_validate_missing_schema_returns_422() -> None:
    with TestClient(api_module.app) as client:
        response = client.post("/validate", json={})
    assert response.status_code == 422


def test_validate_warns_about_a_derivation_the_server_cannot_compute() -> None:
    fields = {
        "price": {"generation_type": "rule", "rule": "uniform", "low": 1, "high": 9},
        "total": {"generation_type": "rule", "rule": "derived", "from": ["price"]},
    }
    schema = {"name": "shop", "entities": {"order": {"count": 2, "fields": fields}}}
    with TestClient(api_module.app) as client:
        warned = client.post("/validate", json={"schema": schema})
        clean = client.post("/validate", json={"schema": _VALID_SCHEMA})

    assert warned.status_code == 200
    [warning] = warned.json()["warnings"]
    assert (warning["entity"], warning["field"]) == ("order", "total")
    assert clean.json()["warnings"] == []


# ---------------------------------------------------------------------------
# POST /schema/ddl
# ---------------------------------------------------------------------------


def test_ddl_returns_the_tables_of_the_schema() -> None:
    with TestClient(api_module.app) as client:
        sqlite = client.post("/schema/ddl", json={"schema": _VALID_SCHEMA})
        postgresql = client.post(
            "/schema/ddl", json={"schema": _VALID_SCHEMA, "dialect": "postgresql"}
        )

    assert sqlite.status_code == postgresql.status_code == 200
    assert sqlite.json()["dialect"] == "sqlite"
    assert sqlite.json()["sql"] == schema_ddl(load_schema_from_dict(_VALID_SCHEMA))
    assert "CREATE TABLE email_message" in postgresql.json()["sql"]


def test_ddl_reports_an_invalid_schema_like_validate() -> None:
    body = {"schema": {"name": "s", "entities": {"a": {"count": 0, "fields": {}}}}}
    with TestClient(api_module.app) as client:
        validate = client.post("/validate", json=body)
        ddl = client.post("/schema/ddl", json=body)

    assert ddl.status_code == 422
    assert ddl.json() == validate.json()


def test_ddl_without_the_extra_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "schemaloom.exporters._sqlalchemy_tables", None)
    with TestClient(api_module.app) as client:
        response = client.post(
            "/schema/ddl", json={"schema": _VALID_SCHEMA, "dialect": "postgresql"}
        )
        unknown = client.post("/schema/ddl", json={"schema": _VALID_SCHEMA, "dialect": "oracle"})

    assert response.status_code == 422
    assert 'pip install "schemaloom[sql]"' in response.json()["detail"]
    assert unknown.status_code == 422


def test_too_few_rows_or_values_are_warnings_because_the_run_can_change_the_counts() -> None:
    schema = {
        "name": "s",
        "entities": {
            "team": {
                "count": 1,
                "fields": {
                    "code": {
                        "generation_type": "rule",
                        "rule": "categorical",
                        "choices": ["a", "b"],
                        "weights": [1.0, 0.0],
                    }
                },
            },
            "match": {
                "count": 2,
                "relations": {
                    "home": {"entity": "team"},
                    "away": {"entity": "team", "constraint": "!= home"},
                },
                "fields": {"match_id": {"generation_type": "faker", "provider": "uuid4"}},
            },
        },
    }
    with TestClient(api_module.app) as client:
        [few_rows] = client.post("/validate", json={"schema": schema}).json()["warnings"]
        schema["entities"]["team"]["count"] = 2
        [few_values] = client.post("/validate", json={"schema": schema}).json()["warnings"]

    assert (few_rows["entity"], few_rows["field"]) == ("match", "away")
    assert "only 1 row(s)" in few_rows["message"]
    assert (few_values["entity"], few_values["field"]) == ("team", "code")
    assert "1 possible value(s) for 2 rows" in few_values["message"]
