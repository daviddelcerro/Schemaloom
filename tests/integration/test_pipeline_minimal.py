"""End-to-end tests for the full pipeline, including the curation stage.

The LLM provider is always a stub — no network, no API keys. The embedding model is
also stubbed (:class:`_HashEmbeddingModel`): it maps each distinct string to its own
orthogonal one-hot vector, so semantic dedup/diversity behave as *exact*-match here.
That keeps the pipeline deterministic and offline while still exercising the real
curation control flow (validation, dedup, consistency, regeneration, discard).

The fixture schema mirrors ``examples/schemas/emails.yaml``: a structural-only target
entity (``user``) and a leaf entity (``post``) with the ``llm`` ``body`` field and a
relation into the target. ``body``'s prompt embeds the unique ``post_id`` so distinct
posts produce distinct text (no spurious dedup collisions on the happy path).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sdg.curation.consistency import ConsistencyChecker, ConsistencyResult
from sdg.curation.dedup import SemanticDeduplicator
from sdg.curation.diversity import DiversityAnalyzer
from sdg.generators import llm as llm_module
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
                    "prompt": "Post {post_id} by {author.full_name}.",
                    "context": [
                        "post_id",
                        {"relation": "author", "field": "full_name", "consistency_anchor": True},
                    ],
                },
            },
        },
    },
}

_STRUCTURAL_FIELDS = {
    "user": ["user_id", "full_name"],
    "post": ["author", "post_id"],
}


class _HashEmbeddingModel:
    """Maps each distinct string to its own orthogonal one-hot vector.

    Identical strings collide (cosine 1.0); distinct strings are orthogonal (cosine
    0.0). This makes embedding-based curation behave as exact-match, which is what the
    deterministic pipeline assertions rely on.
    """

    _DIM = 512

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._DIM), dtype=np.float64)
        for row, text in enumerate(texts):
            idx = self._index.setdefault(text, len(self._index))
            matrix[row, idx % self._DIM] = 1.0
        return matrix


class EchoProvider:
    """Returns the prompt it received; fills ``body`` deterministically and cleanly."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return prompt


class EmptyProvider:
    """Always returns an empty string: every value fails the validation gate."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return ""


class GenericProvider:
    """Returns text that never mentions the author: every value fails consistency."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return "A generic announcement about nothing in particular."


class MetaThenCleanProvider:
    """Leaks chat meta-commentary on the initial fill, then answers clean on regeneration.

    The first fill of a field trips the validation gate; the single-field regeneration
    then returns clean text, so the row is accepted after exactly one retry. Regeneration
    is detected by the rejected-attempt negative context the pipeline appends to the retry
    prompt (``"Rejected attempt"``), not by prompt identity — the retry prompt now carries
    that extra block. The clean answer echoes only the original interpolated template (the
    text before the negative-context block), so it stays distinct per post. ``calls``
    records every provider invocation for assertion.
    """

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.calls += 1
        base = prompt.split("The following previous attempt", 1)[0].rstrip()
        if "Rejected attempt" in prompt:  # this is a regeneration: answer cleanly
            return base
        return "Sure, here you go: " + base


def _config(max_retries: int = 0) -> LLMGenerationConfig:
    return LLMGenerationConfig(
        provider="openai",
        model="gpt-4o-mini",
        max_retries=max_retries,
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


def _curation_kwargs(model: _HashEmbeddingModel) -> dict[str, Any]:
    """Wire the stub embedding model into both embedding-based curation components."""
    return {
        "deduplicator": SemanticDeduplicator(model=model),
        "diversity_analyzer": DiversityAnalyzer(model=model),
    }


def test_happy_path_delivers_all_rows_and_reports_diversity(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(),
        provider=EchoProvider(),
        batch_size=3,  # forces multiple batches per entity
        **_curation_kwargs(model),
    )

    # Everything requested is delivered; nothing discarded.
    assert summary.rows_requested == {"user": 5, "post": 8}
    assert summary.rows_per_entity == {"user": 5, "post": 8}
    assert summary.total_rows == 13
    assert summary.discard_count == 0
    assert summary.failure_count == 0

    user_rows = _read_jsonl(out_dir / "user.jsonl")
    post_rows = _read_jsonl(out_dir / "post.jsonl")
    assert len(user_rows) == 5
    assert len(post_rows) == 8

    # Structural fields match pure structural generation for the same seed.
    reference = StructuralGenerator(load_schema(schema_path), seed=_SEED).generate_all()
    for entity, exported in (("user", user_rows), ("post", post_rows)):
        for produced, expected in zip(exported, reference[entity]):
            for field_name in _STRUCTURAL_FIELDS[entity]:
                assert produced[field_name] == expected[field_name]

    # The llm field is filled and reflects its relation context.
    users_by_id = {u["user_id"]: u for u in user_rows}
    for post in post_rows:
        author = users_by_id[post["author"]]
        assert post["body"] == f"Post {post['post_id']} by {author['full_name']}."

    # Diversity is always reported, even though nothing was rejected.
    assert any(m.entity == "post" and m.field == "body" for m in summary.diversity)
    assert "delivered" in summary.format_summary()


def test_validation_failures_discard_rows_and_are_reported(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(max_retries=0),  # no retries: fail once -> discard
        provider=EmptyProvider(),
        batch_size=3,
        **_curation_kwargs(model),
    )

    # Every post is discarded on the validation gate; users (no llm field) survive.
    assert summary.rows_requested == {"user": 5, "post": 8}
    assert summary.rows_per_entity == {"user": 5, "post": 0}
    assert summary.discard_count == 8
    assert summary.discards_by_check("post") == {"validation": 8}
    assert all(d.check == "validation" and d.field == "body" for d in summary.discards)

    # Discarded rows are never exported: the post file is not written at all.
    assert not (out_dir / "post.jsonl").exists()
    assert len(_read_jsonl(out_dir / "user.jsonl")) == 5


def test_consistency_failures_discard_rows_and_are_reported(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(max_retries=0),
        provider=GenericProvider(),
        batch_size=4,
        **_curation_kwargs(model),
    )

    # Text never mentions the author -> the consistency gate rejects every post.
    assert summary.rows_per_entity["post"] == 0
    assert summary.discards_by_check("post") == {"consistency": 8}
    assert not (out_dir / "post.jsonl").exists()


def test_regeneration_recovers_rows_within_retry_budget(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()
    provider = MetaThenCleanProvider()

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(max_retries=2),  # budget covers the single retry needed
        provider=provider,
        batch_size=3,
        **_curation_kwargs(model),
    )

    # The first fill leaks meta-commentary; one regeneration per post recovers it.
    assert summary.rows_per_entity == {"user": 5, "post": 8}
    assert summary.discard_count == 0
    # 8 initial fills + 8 single-field regenerations.
    assert provider.calls == 16

    post_rows = _read_jsonl(out_dir / "post.jsonl")
    assert len(post_rows) == 8
    assert all(not p["body"].startswith("Sure") for p in post_rows)


def test_provider_exhaustion_discards_row_after_retries(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()

    # Pick a real generated author name so posts by that author fail generation, are
    # regenerated (also failing), and are ultimately discarded — never exported.
    reference = StructuralGenerator(load_schema(schema_path), seed=_SEED).generate_all()
    doomed_name = reference["user"][0]["full_name"]
    doomed_ids = {u["user_id"] for u in reference["user"] if u["full_name"] == doomed_name}
    doomed_posts = sum(1 for p in reference["post"] if p["author"] in doomed_ids)
    assert doomed_posts >= 1, "fixture must produce at least one doomed post"

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(max_retries=1),
        provider=_FailForOneNameProvider(doomed_name),
        batch_size=3,
        **_curation_kwargs(model),
    )

    # Generation failure is surfaced, and the unrecoverable rows are discarded, so the
    # delivered count is below the requested count — never a placeholder-filled row.
    assert summary.failure_count >= 1
    assert summary.rows_per_entity["post"] == 8 - doomed_posts
    assert summary.discards_by_check("post") == {"validation": doomed_posts}

    post_rows = _read_jsonl(out_dir / "post.jsonl")
    assert len(post_rows) == 8 - doomed_posts
    exported_authors = {p["author"] for p in post_rows}
    assert exported_authors.isdisjoint(doomed_ids)


class _FailForOneNameProvider:
    """Fails whenever the prompt mentions one specific person, succeeds otherwise."""

    def __init__(self, doomed_name: str) -> None:
        self._doomed = doomed_name

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        if self._doomed in prompt:
            raise RuntimeError("provider refused this prompt")
        return prompt


class _AlwaysFailConsistency(ConsistencyChecker):
    """Consistency gate that rejects every value, so no retry count can recover a row."""

    def check(self, field_def: Any, value: str, row: Any, related_rows: Any) -> ConsistencyResult:
        return ConsistencyResult(ok=False, reason="forced consistency failure for test")


def _write_single_post_schema(tmp_path: Path) -> Path:
    """Write a one-user, one-post variant of the fixture schema (unambiguous counts)."""
    schema = json.loads(json.dumps(_SCHEMA))  # deep copy
    schema["entities"]["user"]["count"] = 1
    schema["entities"]["post"]["count"] = 1
    path = tmp_path / "single_schema.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    return path


def test_permanent_consistency_failure_discards_after_exactly_max_retries(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """A gate that always fails must regenerate exactly ``max_retries`` times, then stop.

    The value passes validation and dedup (EchoProvider returns clean, distinct text)
    but a forced-failing consistency gate rejects it every time, so the retry budget is
    the only thing that bounds the loop. With a single post and ``max_retries=2`` the
    spy count is unambiguous: 2 regenerations (not 3, not unbounded), then discard.
    """
    schema_path = _write_single_post_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()
    max_retries = 2

    calls = {"regenerations": 0}
    original = llm_module.SemanticGenerator.regenerate_field

    async def _counting_regenerate(self: Any, *args: Any, **kwargs: Any) -> str:
        calls["regenerations"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(
        llm_module.SemanticGenerator, "regenerate_field", _counting_regenerate
    )

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(max_retries=max_retries),
        provider=EchoProvider(),
        consistency_checker=_AlwaysFailConsistency(),
        **_curation_kwargs(model),
    )

    # (a) The row is discarded on the consistency gate, never exported.
    assert summary.rows_per_entity["post"] == 0
    assert summary.discard_count == 1
    assert summary.discards_by_check("post") == {"consistency": 1}
    assert not (out_dir / "post.jsonl").exists()

    # (b) regenerate_field ran exactly max_retries times: the loop is hard-bounded.
    assert calls["regenerations"] == max_retries

    # The instrumented first-attempt consistency counters reflect the single failure.
    assert summary.consistency_first_attempt_evaluated == 1
    assert summary.consistency_first_attempt_failures == 1
    assert summary.consistency_first_attempt_failure_rate == 1.0
