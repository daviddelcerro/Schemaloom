"""Tests for the ``schemaloom`` CLI, in-process via Typer's ``CliRunner``.

``generate`` drives the real pipeline with only the LLM provider and embedding model
stubbed, so the full CLI boundary is exercised offline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

import schemaloom.interfaces.cli as cli_module
from schemaloom import load_schema, schema_ddl
from schemaloom.curation.dedup import SemanticDeduplicator
from schemaloom.curation.diversity import DiversityAnalyzer
from schemaloom.interfaces.cli import app
from schemaloom.pipeline import generate_dataset as real_generate_dataset
from schemaloom.schema_init import draft_schema as real_draft_schema

runner = CliRunner()

_EXAMPLE_EMAILS = Path(__file__).resolve().parents[2] / "examples" / "schemas" / "emails.yaml"


# ---------------------------------------------------------------------------
# Offline stubs (mirror the pipeline integration tests)
# ---------------------------------------------------------------------------


class _HashEmbeddingModel:
    """Maps each distinct string to its own orthogonal one-hot vector (offline dedup)."""

    _DIM = 512

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._DIM), dtype=np.float64)
        for row, text in enumerate(texts):
            idx = self._index.setdefault(text, len(self._index))
            matrix[row, idx % self._DIM] = 1.0
        return matrix


class _EchoProvider:
    """Returns the prompt verbatim: fills every llm field cleanly and distinctly."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return prompt


class _EmptyProvider:
    """Always returns an empty string: every llm value fails the validation gate."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return ""


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch, provider: Any) -> None:
    """Patch the CLI's ``generate_dataset`` to inject offline stubs into the real one."""

    def _fake(*args: Any, **kwargs: Any) -> Any:
        model = _HashEmbeddingModel()
        kwargs.setdefault("provider", provider)
        kwargs.setdefault("deduplicator", SemanticDeduplicator(model=model))
        kwargs.setdefault("diversity_analyzer", DiversityAnalyzer(model=model))
        return real_generate_dataset(*args, **kwargs)

    monkeypatch.setattr(cli_module, "generate_dataset", _fake)


# ---------------------------------------------------------------------------
# Schemas written to disk per test
# ---------------------------------------------------------------------------


def _write_llm_schema(tmp_path: Path, *, user_count: int = 3, post_count: int = 4) -> Path:
    """A tiny schema with a structural entity and an llm-bearing entity."""
    schema = {
        "name": "mini",
        "seed": 7,
        "entities": {
            "user": {
                "count": user_count,
                "fields": {
                    "user_id": {"generation_type": "faker", "provider": "uuid4"},
                    "full_name": {"generation_type": "faker", "provider": "name"},
                },
            },
            "post": {
                "count": post_count,
                "relations": {"author": {"entity": "user"}},
                "fields": {
                    "post_id": {"generation_type": "faker", "provider": "uuid4"},
                    "body": {
                        "generation_type": "llm",
                        "prompt": "Post {post_id} by {author.full_name}.",
                        "context": [
                            "post_id",
                            {
                                "relation": "author",
                                "field": "full_name",
                                "consistency_anchor": True,
                            },
                        ],
                    },
                },
            },
        },
    }
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    return path


def _write_broken_schema(tmp_path: Path) -> Path:
    """A schema whose llm context references a field that does not exist."""
    schema = {
        "name": "broken",
        "entities": {
            "post": {
                "count": 2,
                "fields": {
                    "post_id": {"generation_type": "faker", "provider": "uuid4"},
                    "body": {
                        "generation_type": "llm",
                        "prompt": "Write a post.",
                        "context": ["nonexistent_field"],
                    },
                },
            }
        },
    }
    path = tmp_path / "broken.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def test_validate_valid_example_schema_reports_order() -> None:
    result = runner.invoke(app, ["validate", str(_EXAMPLE_EMAILS)])

    assert result.exit_code == 0, result.output
    assert "is valid" in result.output
    # Entity order (person before email_message, which relates to person).
    assert "person" in result.output
    assert "email_message" in result.output
    # Per-entity field order is shown (a body field depends on subject).
    assert "subject" in result.output
    assert "body" in result.output
    assert "->" in result.output


def test_validate_broken_schema_reports_specific_error(tmp_path: Path) -> None:
    schema_path = _write_broken_schema(tmp_path)

    result = runner.invoke(app, ["validate", str(schema_path)])

    assert result.exit_code != 0
    assert "validation failed" in result.output
    # The specific, human-readable message names the offending reference.
    assert "nonexistent_field" in result.output
    # No raw traceback leaked to the user.
    assert "Traceback" not in result.output


def test_validate_missing_file_reports_clean_error(tmp_path: Path) -> None:
    result = runner.invoke(app, ["validate", str(tmp_path / "does_not_exist.yaml")])

    assert result.exit_code != 0
    assert "not found" in result.output
    assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# ddl
# ---------------------------------------------------------------------------


def test_ddl_prints_only_the_sql() -> None:
    result = runner.invoke(app, ["ddl", str(_EXAMPLE_EMAILS)])

    assert result.exit_code == 0, result.output
    assert result.stdout == schema_ddl(load_schema(_EXAMPLE_EMAILS))
    assert 'FOREIGN KEY ("sender") REFERENCES "person" ("person_id")' in result.stdout


def test_ddl_writes_a_file_and_does_not_overwrite_it_unless_forced(tmp_path: Path) -> None:
    target = tmp_path / "new folder" / "tables.sql"
    arguments = ["ddl", str(_EXAMPLE_EMAILS), "--dialect", "postgresql", "-o", str(target)]

    assert runner.invoke(app, arguments).exit_code == 0
    assert "CREATE TABLE person" in target.read_text(encoding="utf-8")

    target.write_text("mine", encoding="utf-8")
    refused = runner.invoke(app, arguments)
    assert refused.exit_code == 1
    assert "--force" in refused.output
    assert target.read_text(encoding="utf-8") == "mine"
    assert runner.invoke(app, [*arguments, "--force"]).exit_code == 0


def test_ddl_without_the_extra_says_what_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "schemaloom.exporters._sqlalchemy_tables", None)

    result = runner.invoke(app, ["ddl", str(_EXAMPLE_EMAILS), "--dialect", "postgresql"])

    assert result.exit_code == 1
    assert 'pip install "schemaloom[sql]"' in result.output
    assert runner.invoke(app, ["ddl", str(_EXAMPLE_EMAILS)]).exit_code == 0


def test_ddl_reports_a_broken_schema_like_validate(tmp_path: Path) -> None:
    path = str(_write_broken_schema(tmp_path))
    result = runner.invoke(app, ["ddl", path])

    assert result.exit_code == 1
    assert result.output == runner.invoke(app, ["validate", path]).output


# ---------------------------------------------------------------------------
# generate
# ---------------------------------------------------------------------------


def test_generate_end_to_end_writes_files_and_prints_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_pipeline(monkeypatch, _EchoProvider())
    schema_path = _write_llm_schema(tmp_path, user_count=3, post_count=4)
    out_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        ["generate", str(schema_path), "--output-dir", str(out_dir), "--provider", "openai"],
    )

    assert result.exit_code == 0, result.output
    assert "Run summary" in result.output
    assert "delivered" in result.output

    assert len(_read_jsonl(out_dir / "user.jsonl")) == 3
    assert len(_read_jsonl(out_dir / "post.jsonl")) == 4


def test_generate_rows_override_changes_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_pipeline(monkeypatch, _EchoProvider())
    schema_path = _write_llm_schema(tmp_path, user_count=3, post_count=4)
    out_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        [
            "generate",
            str(schema_path),
            "--output-dir",
            str(out_dir),
            "--rows",
            "user=6",
            "--rows",
            "post=2",
        ],
    )

    assert result.exit_code == 0, result.output
    # Overrides replace the schema counts (3/4) with 6/2.
    assert len(_read_jsonl(out_dir / "user.jsonl")) == 6
    assert len(_read_jsonl(out_dir / "post.jsonl")) == 2


def test_generate_zero_delivered_rows_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty provider => every post's body fails validation and is discarded.
    _patch_pipeline(monkeypatch, _EmptyProvider())
    schema_path = _write_llm_schema(tmp_path, user_count=2, post_count=3)
    out_dir = tmp_path / "out"

    result = runner.invoke(
        app,
        ["generate", str(schema_path), "--output-dir", str(out_dir)],
    )

    assert result.exit_code != 0
    assert "no usable rows delivered" in result.output
    assert "post" in result.output


def test_generate_bad_rows_override_is_rejected(tmp_path: Path) -> None:
    schema_path = _write_llm_schema(tmp_path)

    result = runner.invoke(app, ["generate", str(schema_path), "--rows", "user"])  # missing '=N'

    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_generate_unknown_entity_override_reports_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_pipeline(monkeypatch, _EchoProvider())
    schema_path = _write_llm_schema(tmp_path)

    result = runner.invoke(app, ["generate", str(schema_path), "--rows", "ghost=5"])

    assert result.exit_code != 0
    assert "unknown entity" in result.output
    assert "Traceback" not in result.output


def test_generate_sql_format_writes_to_the_target_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy import create_engine, text

    _patch_pipeline(monkeypatch, _EchoProvider())
    schema_path = _write_llm_schema(tmp_path, user_count=3, post_count=4)
    target = tmp_path / "cli.db"

    result = runner.invoke(
        app,
        [
            "generate",
            str(schema_path),
            "--output-dir",
            str(tmp_path / "out"),
            "--format",
            "sql",
            "--target",
            f"sqlite:///{target.as_posix()}",
        ],
    )

    assert result.exit_code == 0, result.output
    assert target.exists()
    engine = create_engine(f"sqlite:///{target.as_posix()}")
    with engine.connect() as connection:
        assert connection.execute(text("SELECT COUNT(*) FROM user")).scalar_one() == 3
    engine.dispose()


# ---------------------------------------------------------------------------
# --debug
# ---------------------------------------------------------------------------


def test_debug_flag_surfaces_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    schema_path = _write_llm_schema(tmp_path)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("forced failure")

    monkeypatch.setattr(cli_module, "generate_dataset", _boom)

    # With --debug the exception propagates (full traceback), so CliRunner re-raises it.
    with pytest.raises(RuntimeError, match="forced failure"):
        runner.invoke(
            app,
            ["generate", str(schema_path), "--debug"],
            catch_exceptions=False,
        )


def test_without_debug_only_clean_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    schema_path = _write_llm_schema(tmp_path)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("forced failure")

    monkeypatch.setattr(cli_module, "generate_dataset", _boom)

    result = runner.invoke(app, ["generate", str(schema_path)])

    assert result.exit_code != 0
    assert "Error: forced failure" in result.output
    assert "Traceback" not in result.output


# ---------------------------------------------------------------------------
# endpoint settings
# ---------------------------------------------------------------------------


def test_generate_forwards_the_endpoint_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def capture(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli_module, "generate_dataset", capture)
    runner.invoke(
        app,
        ["generate", "schema.yaml", "--api-base", "http://localhost:8080/v1", "--reasoning"],
    )

    assert seen["provider_config"].api_base == "http://localhost:8080/v1"
    assert seen["provider_config"].reasoning is True


def test_generate_without_an_endpoint_explains_what_to_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default model needs a server; failing up front beats exhausting every row."""
    monkeypatch.setenv("OPENAI_BASE_URL", "")
    monkeypatch.setenv("OPENAI_API_BASE", "")
    schema_path = _write_llm_schema(tmp_path, user_count=1, post_count=1)

    result = runner.invoke(app, ["generate", str(schema_path), "-o", str(tmp_path / "out")])

    assert result.exit_code == 1
    assert "--api-base" in result.output and "OPENAI_BASE_URL" in result.output


def test_generate_forwards_the_batch_size(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def capture(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(cli_module, "generate_dataset", capture)
    runner.invoke(app, ["generate", "schema.yaml", "--batch-size", "7"])
    assert seen["batch_size"] == 7

    assert runner.invoke(app, ["generate", "schema.yaml", "--batch-size", "0"]).exit_code == 2


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------

_DRAFT = """\
name: libros
entities:
  libro:
    count: 2
    fields:
      título: {generation_type: faker, provider: sentence}"""


def _patch_draft(monkeypatch: pytest.MonkeyPatch, *completions: str) -> list[dict[str, Any]]:
    """Run the real drafting loop against canned completions; return the calls it makes."""
    calls: list[dict[str, Any]] = []

    class _Stub:
        async def generate(self, prompt: str, **kwargs: Any) -> str:
            calls.append(kwargs)
            return completions[min(len(calls), len(completions)) - 1]

    def fake(description: str, config: Any) -> Any:
        return real_draft_schema(description, config, provider=_Stub())

    monkeypatch.setattr(cli_module, "draft_schema", fake)
    return calls


def test_init_writes_a_schema_that_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _patch_draft(monkeypatch, _DRAFT)
    path = tmp_path / "new" / "books.yaml"

    result = runner.invoke(
        app,
        ["init", "a catalogue of books", "-o", str(path), "--api-base", "http://localhost:8080/v1"],
    )

    assert result.exit_code == 0, result.output
    assert path.read_text(encoding="utf-8") == _DRAFT + "\n"
    assert calls[0]["api_base"] == "http://localhost:8080/v1"
    assert runner.invoke(app, ["validate", str(path)]).exit_code == 0


def test_init_keeps_the_last_invalid_draft_and_lists_its_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    invalid = _DRAFT.replace("faker", "bogus")
    calls = _patch_draft(monkeypatch, invalid)
    path = tmp_path / "books.yaml"

    result = runner.invoke(app, ["init", "books", "-o", str(path), "--max-attempts", "2"])

    assert result.exit_code == 1
    assert len(calls) == 2
    assert "2 attempt(s)" in result.output and "libro" in result.output
    assert path.read_text(encoding="utf-8") == invalid + "\n"


def test_init_does_not_overwrite_a_file_unless_forced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _patch_draft(monkeypatch, _DRAFT)
    path = tmp_path / "books.yaml"
    path.write_text("mine", encoding="utf-8")

    refused = runner.invoke(app, ["init", "books", "-o", str(path)])
    assert refused.exit_code == 1
    assert "--force" in refused.output
    assert path.read_text(encoding="utf-8") == "mine"
    assert calls == []  # refused before spending an LLM call

    assert runner.invoke(app, ["init", "books", "-o", str(path), "--force"]).exit_code == 0
    assert path.read_text(encoding="utf-8") == _DRAFT + "\n"


def test_init_reports_a_blank_description_cleanly(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", "  ", "-o", str(tmp_path / "x.yaml")])
    assert result.exit_code == 1
    assert "description is required" in result.output


def test_validate_warns_about_a_derivation_nothing_can_compute(tmp_path: Path) -> None:
    fields = {
        "price": {"generation_type": "rule", "rule": "uniform", "low": 1, "high": 9},
        "total": {"generation_type": "rule", "rule": "derived", "from": ["price"]},
    }
    path = tmp_path / "shop.yaml"

    def validate() -> Any:
        schema = {"name": "shop", "entities": {"order": {"count": 2, "fields": fields}}}
        path.write_text(yaml.safe_dump(schema), encoding="utf-8")
        return runner.invoke(app, ["validate", str(path)])

    result = validate()
    assert result.exit_code == 0  # still valid: Python callers can register it
    assert "Warning: order.total" in result.output and "'formula'" in result.output

    fields["total"] = {
        "generation_type": "rule",
        "rule": "derived",
        "formula": "price * 2",
        "dtype": "float",
    }
    assert "Warning" not in validate().output
