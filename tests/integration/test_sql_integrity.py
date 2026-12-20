"""End-to-end SQL output: every template lands in a database whose constraints hold.

PostgreSQL is tested only when ``SCHEMALOOM_TEST_POSTGRES_URL`` names a server. Each test works
in a schema of its own there, and drops it at the end.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from itertools import count
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, inspect, make_url, text
from typer.testing import CliRunner

from schemaloom import GenerationSummary, LLMGenerationConfig, generate_dataset, list_templates
from schemaloom.curation.consistency import ConsistencyResult
from schemaloom.exporters._integrity import IntegrityViolationError
from schemaloom.exporters.ddl import quote_identifier
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.interfaces.cli import app

_POSTGRES_URL = os.environ.get("SCHEMALOOM_TEST_POSTGRES_URL")
_TEMPLATES = {template["name"]: template["content"] for template in list_templates()}

# Curation is not what is tested here, and loading a model would triple the time of the suite.
pytestmark = pytest.mark.usefixtures("without_embeddings")


class _DistinctText:
    """Writes a different text on every call and counts them."""

    def __init__(self) -> None:
        self.calls = 0
        self._numbers = count()

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        self.calls += 1
        # Letters only and all different, so that no two texts look alike to dedup.
        return " ".join(
            uuid4().hex.translate(str.maketrans("0123456789", "ghijklmnop")) for _ in "ab"
        )


class _AlwaysConsistent:
    def check(self, *args: Any, **kwargs: Any) -> ConsistencyResult:
        return ConsistencyResult(ok=True)


def _generate(
    tmp_path: Path, template: str, *, provider: _DistinctText | None = None, **kwargs: Any
) -> GenerationSummary:
    schema_path = tmp_path / f"{template}.yaml"
    schema_path.write_text(_TEMPLATES[template], encoding="utf-8")
    return generate_dataset(
        schema_path,
        tmp_path / "out",
        provider_config=LLMGenerationConfig(provider="openai", model="stub"),
        provider=provider or _DistinctText(),
        consistency_checker=_AlwaysConsistent(),
        output_format="sql",
        **kwargs,
    )


def _assert_sound(path: Path, rows_per_entity: dict[str, int]) -> None:
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        stored = {
            name: connection.execute(f"SELECT COUNT(*) FROM {quote_identifier(name)}").fetchone()[0]
            for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
        }
    assert stored == rows_per_entity


@pytest.mark.parametrize("options", ["", "?timeout=5"], ids=["sqlite3", "sqlalchemy"])
@pytest.mark.parametrize("template", _TEMPLATES)
def test_every_template_fills_a_sound_sqlite_database(
    tmp_path: Path, template: str, options: str
) -> None:
    path = tmp_path / "result.db"
    summary = _generate(
        tmp_path, template, output_target=f"sqlite:///{path.as_posix()}{options}", batch_size=7
    )

    assert summary.rows_per_entity == summary.rows_requested
    _assert_sound(path, summary.rows_per_entity)


def test_a_cancelled_run_leaves_a_sound_database(tmp_path: Path) -> None:
    polls = count()
    summary = _generate(
        tmp_path, "ecommerce_orders", batch_size=5, cancel_check=lambda: next(polls) >= 9
    )

    assert 0 < summary.total_rows < summary.total_requested
    _assert_sound(tmp_path / "out" / "dataset.db", summary.rows_per_entity)


def _point_one_order_nowhere(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the eighth order a customer that does not exist."""
    iter_batches = StructuralGenerator.iter_batches

    def tampered(self: StructuralGenerator, *args: Any, **kwargs: Any) -> Iterator[Any]:
        orders = 0
        for entity, batch in iter_batches(self, *args, **kwargs):
            for row in batch:
                orders += entity == "orders"
                if entity == "orders" and orders == 8:
                    row["customer"] = "nobody"
            yield entity, batch

    monkeypatch.setattr(StructuralGenerator, "iter_batches", tampered)


def test_an_invalid_foreign_key_stops_the_run_and_says_which_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Without the review, its last field, so that the CLI below needs no provider.
    structural = _TEMPLATES["ecommerce_orders"].partition("      review:")[0]
    monkeypatch.setitem(_TEMPLATES, "ecommerce_orders", structural)
    _point_one_order_nowhere(monkeypatch)

    with pytest.raises(
        IntegrityViolationError,
        match=r"table 'orders', row 8 \(order_id='.+'\): foreign key 'customer' has the value "
        r"'nobody', which no written row of 'customers' has in 'customer_id'",
    ):
        _generate(tmp_path, "ecommerce_orders", batch_size=5)

    _assert_sound(tmp_path / "out" / "dataset.db", {"customers": 20, "products": 15, "orders": 5})

    result = CliRunner().invoke(
        app,
        ["generate", str(tmp_path / "ecommerce_orders.yaml"), "--format", "sql"]
        + ["-o", str(tmp_path / "cli")],
    )
    assert result.exit_code == 1
    assert "Error: table 'orders', row 8" in result.output


def test_an_existing_table_stops_the_run_before_any_call(tmp_path: Path) -> None:
    path = tmp_path / "mine.db"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("CREATE TABLE email_message (body TEXT)")
    provider = _DistinctText()

    with pytest.raises(ValueError, match="already has: 'email_message'"):
        _generate(
            tmp_path, "emails", provider=provider, output_target=f"sqlite:///{path.as_posix()}"
        )
    assert provider.calls == 0


@pytest.fixture
def postgres_url() -> Iterator[str]:
    if not _POSTGRES_URL:
        pytest.skip("SCHEMALOOM_TEST_POSTGRES_URL is not set")
    namespace = f"schemaloom_test_{uuid4().hex}"
    engine = create_engine(_POSTGRES_URL)
    with engine.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA {namespace}"))
    try:
        url = make_url(_POSTGRES_URL).update_query_dict({"options": f"-csearch_path={namespace}"})
        yield url.render_as_string(hide_password=False)
    finally:
        with engine.begin() as connection:
            connection.execute(text(f"DROP SCHEMA {namespace} CASCADE"))
        engine.dispose()


@pytest.mark.parametrize("template", _TEMPLATES)
def test_every_template_fills_a_postgresql_database(
    tmp_path: Path, template: str, postgres_url: str
) -> None:
    """The server checks every key on insert, so a run that ends has sound foreign keys."""
    summary = _generate(tmp_path, template, output_target=postgres_url)

    engine = create_engine(postgres_url)
    with engine.connect() as connection:
        stored = {
            name: connection.execute(
                text(f"SELECT COUNT(*) FROM {quote_identifier(name)}")
            ).scalar_one()
            for name in inspect(connection).get_table_names()
        }
    engine.dispose()
    assert stored == summary.rows_per_entity == summary.rows_requested


def test_postgresql_refuses_tables_that_already_exist(tmp_path: Path, postgres_url: str) -> None:
    _generate(tmp_path, "iot_sensors", output_target=postgres_url)
    with pytest.raises(ValueError, match="already has: 'devices', 'readings'"):
        _generate(tmp_path, "iot_sensors", output_target=postgres_url)
