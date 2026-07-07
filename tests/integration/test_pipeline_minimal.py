"""End-to-end tests for the minimal, curation-free pipeline.

The LLM provider is always mocked — no network access, no API keys. Structural
output is deterministic, so the files the pipeline writes must carry exactly the
structural fields :class:`StructuralGenerator` produces for the same seed.

The fixture schema mirrors ``examples/schemas/emails.yaml``: a structural-only
target entity (``user``) and a leaf entity (``post``) that carries the ``llm``
field and a relation into the target.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from sdg.generators.llm import LLMGenerationConfig
from sdg.generators.structural import StructuralGenerator
from sdg.pipeline import generate_dataset
from sdg.schema.loader import load_schema

_SEED = 7

_SCHEMA: dict[str, Any] = {
    "name": "mini",
    "seed": _SEED,
    "entities": {
        "user": {
            "count": 5,
            "fields": {
                "user_id": {"generation_type": "faker", "provider": "uuid4"},
                "full_name": {"generation_type": "faker", "provider": "name"},
            },
        },
        "post": {
            "count": 8,
            "relations": {"author": {"entity": "user"}},
            "fields": {
                "post_id": {"generation_type": "faker", "provider": "uuid4"},
                "body": {
                    "generation_type": "llm",
                    "prompt": "Post by {author.full_name}.",
                    "context": ["author.full_name"],
                },
            },
        },
    },
}

# Structural field names per entity (everything except the ``llm`` fields), used to
# assert the exported files match pure structural generation.
_STRUCTURAL_FIELDS = {
    "user": ["user_id", "full_name"],
    "post": ["author", "post_id"],
}


class EchoProvider:
    """Returns the prompt it received; enough to fill ``llm`` fields deterministically."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return prompt


class FailForOneNameProvider:
    """Fails whenever the prompt mentions one specific person, succeeds otherwise.

    Failing on prompt *content* (not call count) makes the failure deterministic and
    tied to specific rows, so the row-by-row fallback re-fails the same rows.
    """

    def __init__(self, doomed_name: str) -> None:
        self._doomed = doomed_name

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        if self._doomed in prompt:
            raise RuntimeError("provider refused this prompt")
        return prompt


def _config() -> LLMGenerationConfig:
    return LLMGenerationConfig(
        provider="openai",
        model="gpt-4o-mini",
        max_retries=0,
        retry_base_delay_seconds=0.0,
    )


def _write_schema(tmp_path: Path) -> Path:
    path = tmp_path / "schema.yaml"
    # sort_keys=False preserves field declaration order, which the FK convention
    # (identifying value = first declared field) depends on.
    path.write_text(yaml.safe_dump(_SCHEMA, sort_keys=False), encoding="utf-8")
    return path


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_happy_path_writes_files_with_expected_rows_and_structural_fields(
    tmp_path: Path,
) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(),
        provider=EchoProvider(),
        batch_size=3,  # forces multiple batches per entity
    )

    # Files exist, one per entity.
    user_rows = _read_jsonl(out_dir / "user.jsonl")
    post_rows = _read_jsonl(out_dir / "post.jsonl")

    # Right number of rows per entity.
    assert summary.rows_per_entity == {"user": 5, "post": 8}
    assert summary.total_rows == 13
    assert len(user_rows) == 5
    assert len(post_rows) == 8

    # Structural fields match pure structural generation for the same seed.
    reference = StructuralGenerator(load_schema(schema_path), seed=_SEED).generate_all()
    for entity, exported in (("user", user_rows), ("post", post_rows)):
        for produced, expected in zip(exported, reference[entity]):
            for field_name in _STRUCTURAL_FIELDS[entity]:
                assert produced[field_name] == expected[field_name]

    # The llm field was filled (not left None) and reflects the row's relation context.
    users_by_id = {u["user_id"]: u for u in user_rows}
    for post in post_rows:
        author = users_by_id[post["author"]]
        assert post["body"] == f"Post by {author['full_name']}."

    # Happy path: no failures.
    assert summary.failure_count == 0
    assert summary.failures == []


def test_provider_failure_for_one_row_is_reported_not_swallowed(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"

    # Pick a real generated author name so every post by that author fails and the
    # count is known in advance.
    reference = StructuralGenerator(load_schema(schema_path), seed=_SEED).generate_all()
    doomed_name = reference["user"][0]["full_name"]
    doomed_ids = {u["user_id"] for u in reference["user"] if u["full_name"] == doomed_name}
    expected_failures = sum(1 for p in reference["post"] if p["author"] in doomed_ids)
    assert expected_failures >= 1, "fixture must produce at least one doomed post"

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(),
        provider=FailForOneNameProvider(doomed_name),
        batch_size=3,
    )

    # The failures are surfaced, not hidden, and correctly attributed.
    assert summary.failure_count == expected_failures
    assert summary.failure_count >= 1
    assert all(f.entity == "post" and f.field == "body" for f in summary.failures)

    # Every row is still written; the failed field is left None (never a placeholder).
    post_rows = _read_jsonl(out_dir / "post.jsonl")
    assert len(post_rows) == 8
    doomed_posts = [p for p in post_rows if p["author"] in doomed_ids]
    assert doomed_posts and all(p["body"] is None for p in doomed_posts)
    healthy_posts = [p for p in post_rows if p["author"] not in doomed_ids]
    assert all(p["body"] is not None for p in healthy_posts)
