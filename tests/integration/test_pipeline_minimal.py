"""End-to-end tests for the full pipeline, including curation.

Both the LLM provider and the embedding model are stubbed (the latter to exact-match
one-hot vectors), so the real curation control flow runs deterministically and offline.
The fixture schema is a structural-only ``user`` and an ``llm``-bearing ``post`` that
relates into it, with ``post_id`` in the prompt so distinct posts produce distinct text.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import yaml

from schemaloom.curation.consistency import ConsistencyChecker, ConsistencyResult
from schemaloom.curation.dedup import SemanticDeduplicator
from schemaloom.curation.diversity import DiversityAnalyzer
from schemaloom.curation.plausibility import PlausibilityChecker, PlausibilityFinding
from schemaloom.generators import llm as llm_module
from schemaloom.generators.llm import LLMGenerationConfig
from schemaloom.generators.structural import NoParentRowsError, StructuralGenerator
from schemaloom.pipeline import (
    EVENT_CURATION_DEGRADED,
    GenerationSummary,
    ProgressEvent,
    generate_dataset,
)
from schemaloom.schema.loader import load_schema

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
                    # The id leads so each body opens differently: a fixture where every
                    # value began "Post ..." is itself the repeated opening curation now
                    # rejects, and would fail these tests for the wrong reason.
                    "prompt": "{post_id} posted by {author.full_name}.",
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
    """Maps each distinct string to its own orthogonal one-hot vector (exact-match curation)."""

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


class LabelledProvider:
    """Labels every value with the name of the field it fills (``body``)."""

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        return f"Body: {prompt}"


class MetaThenCleanProvider:
    """Leaks meta-commentary on the initial fill, then answers clean on regeneration.

    Regeneration is detected by the ``"Rejected attempt"`` negative-context block; the clean
    answer echoes only the original interpolated template, so it stays distinct per post.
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
    # sort_keys=False preserves field declaration order, which the FK convention depends on.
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
        assert post["body"].startswith(f"{post['post_id']} posted by {author['full_name']}.")

    # Diversity is always reported, even though nothing was rejected.
    assert any(m.entity == "post" and m.field == "body" for m in summary.diversity)
    assert "delivered" in summary.format_summary()


class _FavouriteNamesProvider:
    """Writes every body about the same invented people, and records each prompt it gets."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        base = prompt.split("\n\nOther texts", 1)[0]
        return f"{base} Then ask Priya about Atlas."


def test_names_other_rows_invented_are_kept_out_of_later_prompts(tmp_path: Path) -> None:
    provider = _FavouriteNamesProvider()

    summary = generate_dataset(
        _write_schema(tmp_path),
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(),
        provider=provider,
        batch_size=2,
        **_curation_kwargs(_HashEmbeddingModel()),
    )

    marker = "already use these invented names: "
    assert summary.discard_count == 0
    # Nothing is known while the first batch is written; every later row is told.
    assert not any(marker in prompt for prompt in provider.prompts[:2])
    for prompt in provider.prompts[2:]:
        listed = prompt.split(marker, 1)[1].split(". Do not reuse", 1)[0]
        assert listed == "Atlas, Priya"
    # The same recurrence is in the summary, so the user sees what the prompts were told.
    body = next(m for m in summary.diversity if m.entity == "post" and m.field == "body")
    assert {n.name for n in body.recurring_names} == {"Atlas", "Priya"}


def test_the_name_a_row_is_about_is_never_listed_as_one_to_avoid(tmp_path: Path) -> None:
    provider = _FavouriteNamesProvider()

    generate_dataset(
        _write_schema(tmp_path),
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(),
        provider=provider,
        batch_size=2,
        **_curation_kwargs(_HashEmbeddingModel()),
    )

    marker = "already use these invented names: "
    for prompt in provider.prompts:
        if marker not in prompt:
            continue
        author = prompt.split(" posted by ", 1)[1].split(".", 1)[0]
        listed = prompt.split(marker, 1)[1].split(". Do not reuse", 1)[0].split(", ")
        assert not set(author.split()) & set(listed)


def test_a_name_in_the_prompt_template_is_never_listed_as_one_to_avoid(tmp_path: Path) -> None:
    provider = _FavouriteNamesProvider()
    schema_path = _write_schema(tmp_path)
    text = schema_path.read_text(encoding="utf-8")
    assert "posted by {author.full_name}." in text
    schema_path.write_text(
        text.replace("posted by {author.full_name}.", "posted by {author.full_name}. Name Atlas."),
        encoding="utf-8",
    )

    summary = generate_dataset(
        schema_path,
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(),
        provider=provider,
        batch_size=2,
        **_curation_kwargs(_HashEmbeddingModel()),
    )

    marker = "already use these invented names: "
    listed = [p.split(marker, 1)[1].split(". Do not")[0] for p in provider.prompts if marker in p]
    assert listed and set(listed) == {"Priya"}
    body = next(m for m in summary.diversity if m.entity == "post" and m.field == "body")
    assert [n.name for n in body.recurring_names] == ["Priya"]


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

    # Discarded rows are never exported, but the entity still gets a file: an absent one
    # is indistinguishable from an entity the schema never declared.
    assert (out_dir / "post.jsonl").read_text(encoding="utf-8") == ""
    assert len(_read_jsonl(out_dir / "user.jsonl")) == 5


def test_a_value_labelled_with_its_field_name_is_discarded(tmp_path: Path) -> None:
    summary = generate_dataset(
        _write_schema(tmp_path),
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(max_retries=0),
        provider=LabelledProvider(),
        **_curation_kwargs(_HashEmbeddingModel()),
    )

    assert summary.discards_by_check("post") == {"validation": 8}
    assert all("echoes the field name 'body'" in d.reason for d in summary.discards)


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
    assert (out_dir / "post.jsonl").read_text(encoding="utf-8") == ""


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
    """A gate that always fails must regenerate exactly ``max_retries`` times, then stop."""
    schema_path = _write_single_post_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()
    max_retries = 2

    calls = {"regenerations": 0}
    original = llm_module.SemanticGenerator.regenerate_field

    async def _counting_regenerate(self: Any, *args: Any, **kwargs: Any) -> str:
        calls["regenerations"] += 1
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(llm_module.SemanticGenerator, "regenerate_field", _counting_regenerate)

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
    assert (out_dir / "post.jsonl").read_text(encoding="utf-8") == ""

    # (b) regenerate_field ran exactly max_retries times: the loop is hard-bounded.
    assert calls["regenerations"] == max_retries

    # The instrumented first-attempt consistency counters reflect the single failure.
    assert summary.consistency_first_attempt_evaluated == 1
    assert summary.consistency_first_attempt_failures == 1
    assert summary.consistency_first_attempt_failure_rate == 1.0


# ---------------------------------------------------------------------------
# Plausibility gate (report-only, batch-level)
# ---------------------------------------------------------------------------


class _RecordingPlausibilityChecker:
    """Flags the first row of every batch and records what it was shown."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, int, tuple[str, ...]]] = []
        self.bodies: list[Any] = []

    async def check(self, entity, rows, *, start_index: int = 0):
        from schemaloom.curation.plausibility import PlausibilityFinding

        self.seen.append((entity, start_index, tuple(rows[0]) if rows else ()))
        if entity == "post":
            self.bodies.extend(row["body"] for row in rows)
        return [PlausibilityFinding(entity, (start_index,), ("post_id",), "flagged by stub")]


def test_plausibility_findings_are_reported_without_discarding_rows(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()
    checker = _RecordingPlausibilityChecker()

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(),
        provider=EchoProvider(),
        batch_size=3,
        plausibility_checker=checker,
        **_curation_kwargs(model),
    )

    # Every row still ships: the gate reports, it never rejects.
    assert summary.rows_per_entity == {"user": 5, "post": 8}
    assert summary.discard_count == 0
    assert len(_read_jsonl(out_dir / "post.jsonl")) == 8

    # One audit per batch (5 user rows + 8 post rows at batch_size 3 = 2 + 3 batches).
    assert len(checker.seen) == 5
    assert [entity for entity, _, _ in checker.seen] == ["user", "user", "post", "post", "post"]
    # Positions are run-wide, so a finding points at the right row of the whole entity.
    assert [start for entity, start, _ in checker.seen if entity == "post"] == [0, 3, 6]
    assert {finding.rows[0] for finding in summary.plausibility if finding.entity == "post"} == {
        0,
        3,
        6,
    }

    # The gate audits shipping rows, so the generated text is there to be contradicted.
    assert checker.bodies and all(body is not None for body in checker.bodies)
    assert "flagged by stub" in summary.format_summary()


def test_plausibility_gate_is_off_unless_asked_for(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(),
        provider=EchoProvider(),
        **_curation_kwargs(model),
    )

    assert summary.plausibility == []
    # (the output dir path is the test name, so match on the section's own wording)
    assert "row(s) flagged" not in summary.format_summary()


# ---------------------------------------------------------------------------
# `when`: a field that only applies to some rows
# ---------------------------------------------------------------------------


_CONDITIONAL_SCHEMA: dict[str, Any] = {
    "name": "issues",
    "seed": _SEED,
    "entities": {
        "issue": {
            "count": 10,
            "fields": {
                "issue_id": {"generation_type": "faker", "provider": "uuid4"},
                "status": {
                    "generation_type": "rule",
                    "rule": "categorical",
                    "choices": ["open", "closed"],
                    "weights": [0.5, 0.5],
                },
                "description": {
                    "generation_type": "llm",
                    "prompt": "{issue_id} described.",
                    "context": ["issue_id"],
                },
                "resolution_note": {
                    "generation_type": "llm",
                    "prompt": "{issue_id} was fixed thus.",
                    "context": ["issue_id"],
                    "when": {"field": "status", "in": ["closed"]},
                },
            },
        }
    },
}


def _write_conditional_schema(tmp_path: Path) -> Path:
    path = tmp_path / "conditional.yaml"
    path.write_text(yaml.safe_dump(_CONDITIONAL_SCHEMA, sort_keys=False), encoding="utf-8")
    return path


def test_conditional_field_ships_null_without_discarding_or_curating_the_row(
    tmp_path: Path,
) -> None:
    schema_path = _write_conditional_schema(tmp_path)
    out_dir = tmp_path / "out"
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=_SEED,
        provider_config=_config(),
        provider=EchoProvider(),
        batch_size=4,
        **_curation_kwargs(model),
    )

    rows = _read_jsonl(out_dir / "issue.jsonl")
    open_rows = [row for row in rows if row["status"] == "open"]
    closed_rows = [row for row in rows if row["status"] == "closed"]
    assert open_rows and closed_rows  # both branches exercised

    # Every row ships: an inapplicable field is not a curation failure.
    assert summary.rows_per_entity == {"issue": 10}
    assert summary.discard_count == 0
    assert all(row["resolution_note"] is None for row in open_rows)
    assert all(row["resolution_note"] is not None for row in closed_rows)
    assert all(row["description"] is not None for row in rows)

    # The run says how many did not apply, so a half-empty column reads as intent.
    assert summary.skipped_by_condition == {"issue": {"resolution_note": len(open_rows)}}
    assert "did not apply" in summary.format_summary()

    # Diversity is measured over the values that exist, not over the holes.
    note_metric = next(
        m for m in summary.diversity if m.entity == "issue" and m.field == "resolution_note"
    )
    assert note_metric.count == len(closed_rows)


def test_a_failing_provider_cannot_discard_a_row_whose_field_does_not_apply(
    tmp_path: Path,
) -> None:
    """EmptyProvider fails validation for every generated value; skipped fields are immune."""
    schema = copy.deepcopy(_CONDITIONAL_SCHEMA)
    del schema["entities"]["issue"]["fields"]["description"]  # leave only the conditional field
    path = tmp_path / "only-conditional.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        path,
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(max_retries=0),
        provider=EmptyProvider(),
        **_curation_kwargs(model),
    )

    rows = _read_jsonl(tmp_path / "out" / "issue.jsonl")
    # Only the rows the condition switched on could be discarded; the rest survive untouched.
    assert {row["status"] for row in rows} == {"open"}
    assert summary.discards_by_check("issue") == {"validation": summary.discard_count}
    assert summary.discard_count == 10 - len(rows)


class BoilerplateProvider:
    """Every post opens with the same clause, then names its own author.

    The shape the metric exists for: texts that are individually distinct (each names a
    different person) but share a clause the schema never asked for.
    """

    _CLAUSE = "We regret to inform our valued readers that"

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        author = prompt.rsplit(" by ", 1)[-1].rstrip(".")
        return f"{self._CLAUSE} {author} could not attend the scheduled session."


def test_a_clause_reused_across_rows_reaches_the_summary(tmp_path: Path) -> None:
    schema_path = _write_schema(tmp_path)
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(),
        provider=BoilerplateProvider(),
        **_curation_kwargs(model),
    )

    metric = next(m for m in summary.diversity if m.entity == "post" and m.field == "body")
    # Each body is a distinct string, so the one-hot model reports no similarity at all.
    assert not metric.low_diversity
    assert metric.repetitive
    # The whole boilerplate sentence appears in the same rows, so it collapses to one
    # finding rather than one per sliding window.
    assert len(metric.repeated_phrases) == 1
    reported = metric.repeated_phrases[0]
    # Whichever window is reported, it is part of the template and not of the author name.
    boilerplate = (
        "we regret to inform our valued readers that could not attend the scheduled session"
    )
    assert reported.phrase in boilerplate
    assert reported.values == metric.count
    assert "repeated in" in summary.format_summary()


def test_author_names_the_rows_supply_are_not_counted_as_repetition(tmp_path: Path) -> None:
    """The author's name is in every body by design — the anchor demands it."""
    schema_path = _write_schema(tmp_path)
    model = _HashEmbeddingModel()

    summary = generate_dataset(
        schema_path,
        tmp_path / "out",
        seed=_SEED,
        provider_config=_config(),
        provider=EchoProvider(),
        **_curation_kwargs(model),
    )

    metric = next(m for m in summary.diversity if m.entity == "post" and m.field == "body")
    assert not metric.repetitive


def test_a_rejected_value_is_logged_at_info_with_its_reason(tmp_path: Path, caplog) -> None:
    """A run that discards rows must say why; passes stay at DEBUG so INFO stays readable."""
    schema_path = _write_schema(tmp_path)

    with caplog.at_level(logging.INFO, logger="schemaloom.pipeline"):
        generate_dataset(
            schema_path,
            tmp_path / "out",
            seed=_SEED,
            provider_config=_config(),
            provider=EmptyProvider(),
            **_curation_kwargs(_HashEmbeddingModel()),
        )

    assert "check failed" in caplog.text
    assert "check=validation" in caplog.text
    assert "value is empty or blank" in caplog.text
    assert "check passed" not in caplog.text


def test_a_condition_that_matches_no_row_is_named_not_left_as_a_zero(
    tmp_path: Path, caplog
) -> None:
    """A correct condition can still never fire in a short run; the empty column must say so."""
    schema = copy.deepcopy(_CONDITIONAL_SCHEMA)
    # Only "open" is ever drawn, so the resolution note applies to nothing.
    schema["entities"]["issue"]["fields"]["status"]["weights"] = [1.0, 0.0]
    path = tmp_path / "never.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="schemaloom.pipeline"):
        summary = generate_dataset(
            path,
            tmp_path / "out",
            seed=_SEED,
            provider_config=_config(),
            provider=EchoProvider(),
            **_curation_kwargs(_HashEmbeddingModel()),
        )

    assert summary.never_applicable_fields() == [("issue", "resolution_note")]
    assert "condition never met" in caplog.text
    assert "no row met the condition" in summary.format_summary()
    # A field that does apply to some rows is not swept up in the warning.
    assert "description" not in caplog.text


# ---------------------------------------------------------------------------
# With and without the embeddings extra
# ---------------------------------------------------------------------------


def _run_with_default_curation(
    tmp_path: Path, provider: Any, schema_path: Path | None = None
) -> tuple[GenerationSummary, list[ProgressEvent]]:
    """Run with the curation components the installation picks, recording progress events."""
    events: list[ProgressEvent] = []
    summary = generate_dataset(
        schema_path or _write_schema(tmp_path),
        tmp_path / "out",
        provider_config=_config(),
        provider=provider,
        progress=events.append,
    )
    return summary, events


def test_without_the_extra_a_run_works_and_says_it_is_degraded(
    tmp_path: Path, without_embeddings: None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="schemaloom.pipeline"):
        summary, events = _run_with_default_curation(tmp_path, EchoProvider())

    assert summary.rows_per_entity == {"user": 5, "post": 8}
    assert summary.similarity_method == "lexical"
    assert "WARNING: degraded curation" in summary.format_summary()
    assert "schemaloom[embeddings]" in summary.format_summary()
    assert "degraded curation" in caplog.text
    # First event of the run, so a client knows before it sees any row.
    assert events[0].event_type == EVENT_CURATION_DEGRADED
    assert events[0].payload["similarity_method"] == "lexical"
    assert events[0].payload["gates"] == ["dedup", "diversity"]


def test_without_the_extra_repeated_text_is_still_discarded(
    tmp_path: Path, without_embeddings: None
) -> None:
    class RepeatingProvider:
        """Names the author, as consistency asks, in otherwise identical long text."""

        async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
            author = prompt.rsplit("posted by ", 1)[1].rstrip(".")
            return f"{author} wrote in to say that {'the delivery was late and ' * 8}nobody called."

    summary, _ = _run_with_default_curation(tmp_path, RepeatingProvider())

    assert summary.rows_per_entity["post"] == 1
    assert summary.discards_by_check() == {"dedup": 7}


def test_with_the_extra_nothing_is_reported_as_degraded(
    tmp_path: Path, with_embeddings: list[str]
) -> None:
    summary, events = _run_with_default_curation(tmp_path, EchoProvider())

    assert summary.rows_per_entity == {"user": 5, "post": 8}
    assert summary.similarity_method == "embeddings"
    assert "degraded" not in summary.format_summary()
    assert all(event.event_type != EVENT_CURATION_DEGRADED for event in events)


def test_a_default_run_loads_the_embedding_model_once(
    tmp_path: Path, with_embeddings: list[str]
) -> None:
    """Dedup and diversity both need it, and each copy costs about 100 MB."""
    summary, _ = _run_with_default_curation(tmp_path, EchoProvider())

    assert summary.diversity  # both components did use the model
    assert with_embeddings == ["all-MiniLM-L6-v2"]


def test_a_structural_run_never_loads_the_embedding_model(
    tmp_path: Path, with_embeddings: list[str]
) -> None:
    schema = copy.deepcopy(_SCHEMA)
    del schema["entities"]["post"]
    path = tmp_path / "structural.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")

    _run_with_default_curation(tmp_path, EchoProvider(), path)

    assert with_embeddings == []


def test_a_structural_schema_is_never_degraded(tmp_path: Path, without_embeddings: None) -> None:
    """Nothing is compared without llm fields, so a warning would be noise."""
    schema = copy.deepcopy(_SCHEMA)
    del schema["entities"]["post"]
    path = tmp_path / "structural.yaml"
    path.write_text(yaml.safe_dump(schema, sort_keys=False), encoding="utf-8")

    summary, events = _run_with_default_curation(tmp_path, EchoProvider(), path)

    assert summary.similarity_method is None
    assert "degraded" not in summary.format_summary()
    assert all(event.event_type != EVENT_CURATION_DEGRADED for event in events)


# ---------------------------------------------------------------------------
# Work that must not be repeated
# ---------------------------------------------------------------------------


def _write(tmp_path: Path, raw: dict[str, Any]) -> Path:
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


class _FailingProvider:
    """Echoes the prompt, or raises ``error`` for the calls ``fails`` picks; records calls."""

    def __init__(self, error: Exception, fails: Any) -> None:
        self._error, self._fails = error, fails
        self.prompts: list[str] = []

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        if self._fails(len(self.prompts)):
            raise self._error
        await asyncio.sleep(0.01)
        return prompt


def _quick_config(**kwargs: Any) -> LLMGenerationConfig:
    return LLMGenerationConfig(provider="p", model="m", retry_base_delay_seconds=0, **kwargs)


def test_parents_with_text_are_counted_once_however_many_child_batches_follow(
    tmp_path: Path,
) -> None:
    raw = copy.deepcopy(_SCHEMA)
    raw["entities"]["user"]["fields"] |= {
        "state": {
            "generation_type": "rule",
            "rule": "categorical",
            "choices": ["on", "off"],
            "weights": [0.5, 0.5],
        },
        "bio": {
            "generation_type": "llm",
            "prompt": "{user_id} biography",
            "context": ["user_id"],
            "when": {"field": "state", "in": ["on"]},
        },
    }
    events: list[ProgressEvent] = []
    summary = generate_dataset(
        _write(tmp_path, raw),
        tmp_path / "out",
        provider_config=_quick_config(),
        provider=EchoProvider(),
        embedding_model=_HashEmbeddingModel(),
        batch_size=2,
        progress=events.append,
    )

    users = [
        json.loads(line)
        for line in (tmp_path / "out" / "user.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    off = sum(user["state"] == "off" for user in users)
    assert 0 < off < len(users)
    assert summary.skipped_by_condition == {"user": {"bio": off}}
    assert summary.never_applicable_fields() == []
    generated = [e for e in events if e.event_type == "row_generated"]
    assert sum(e.payload["entity"] == "user" for e in generated) == len(users)


def test_one_refused_field_does_not_make_the_other_rows_generate_twice(tmp_path: Path) -> None:
    provider = _FailingProvider(
        llm_module.ProviderRequestError("refused", status=400), lambda call: call == 1
    )
    summary = generate_dataset(
        _write(tmp_path, _SCHEMA),
        tmp_path / "out",
        provider_config=_quick_config(),
        provider=provider,
        embedding_model=_HashEmbeddingModel(),
    )

    assert summary.rows_per_entity["post"] == 8
    assert [(f.entity, f.row_index, f.field) for f in summary.failures] == [("post", 0, "body")]
    # Eight rows, plus one more attempt for the refused one.
    assert len(provider.prompts) == 9


def test_the_run_stops_when_the_server_is_down_and_keeps_exported_batches(tmp_path: Path) -> None:
    raw = copy.deepcopy(_SCHEMA)
    raw["entities"]["post"]["count"] = 500
    provider = _FailingProvider(llm_module.ProviderRequestError("down"), lambda call: call > 20)
    with pytest.raises(llm_module.ProvidersUnavailableError, match="down"):
        generate_dataset(
            _write(tmp_path, raw),
            tmp_path / "out",
            provider_config=_quick_config(max_retries=0),
            provider=provider,
            embedding_model=_HashEmbeddingModel(),
            batch_size=10,
        )

    lines = (tmp_path / "out" / "post.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20
    assert len(provider.prompts) < 60


def test_refused_prompts_never_stop_a_run(tmp_path: Path) -> None:
    raw = copy.deepcopy(_SCHEMA)
    raw["entities"]["post"]["count"] = 60
    provider = _FailingProvider(
        llm_module.ProviderRequestError("refused", status=400), lambda call: True
    )
    summary = generate_dataset(
        _write(tmp_path, raw),
        tmp_path / "out",
        provider_config=_quick_config(),
        provider=provider,
        embedding_model=_HashEmbeddingModel(),
    )

    assert summary.rows_per_entity["post"] == 0
    assert summary.failure_count == 60


def test_diversity_reuses_the_embeddings_dedup_computed(tmp_path: Path) -> None:
    class CountingModel(_HashEmbeddingModel):
        encoded = 0

        def encode(self, texts: list[str]) -> np.ndarray:
            self.encoded += len(texts)
            return super().encode(texts)

    model = CountingModel()
    summary = generate_dataset(
        _write(tmp_path, _SCHEMA),
        tmp_path / "out",
        provider_config=_quick_config(),
        provider=EchoProvider(),
        embedding_model=model,
    )

    assert model.encoded == 8
    assert summary.diversity[0].mean_similarity == 0.0


def test_one_connection_pool_serves_the_run_and_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clients: list[httpx.AsyncClient] = []

    def answer(request: httpx.Request) -> httpx.Response:
        prompt = json.loads(request.content)["messages"][-1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": prompt}}]})

    def new_client(self: llm_module.HTTPProvider) -> httpx.AsyncClient:
        clients.append(httpx.AsyncClient(transport=httpx.MockTransport(answer)))
        return clients[-1]

    monkeypatch.setattr(llm_module.HTTPProvider, "_new_client", new_client)
    summary = generate_dataset(
        _write(tmp_path, _SCHEMA),
        tmp_path / "out",
        provider_config=LLMGenerationConfig(
            provider="openai", model="m", api_base="http://localhost:1/v1"
        ),
        embedding_model=_HashEmbeddingModel(),
    )

    assert summary.rows_per_entity["post"] == 8
    assert [client.is_closed for client in clients] == [True]


# ---------------------------------------------------------------------------
# Rows completed together, each field curated as it is written
# ---------------------------------------------------------------------------


class _ScriptedProvider:
    """Answers with ``script(prompt)`` after a pause, tracking how many calls overlap."""

    def __init__(self, script: Any, delay: float = 0.01) -> None:
        self._script, self._delay = script, delay
        self.prompts: list[str] = []
        self.in_flight = self.peak = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            await asyncio.sleep(self._delay)
            return self._script(prompt)
        finally:
            self.in_flight -= 1


def _post_schema(count: int, **fields: tuple[str, list[str]]) -> dict[str, Any]:
    """The fixture schema with ``post`` holding these ``name=(prompt, context)`` fields."""
    raw = copy.deepcopy(_SCHEMA)
    raw["entities"]["post"]["count"] = count
    raw["entities"]["post"]["fields"] = {
        "post_id": {"generation_type": "faker", "provider": "uuid4"},
        **{
            name: {"generation_type": "llm", "prompt": prompt, "context": context}
            for name, (prompt, context) in fields.items()
        },
    }
    return raw


def _generate(tmp_path: Path, raw: dict[str, Any], provider: Any, **kwargs: Any) -> Any:
    summary = generate_dataset(
        _write(tmp_path, raw),
        tmp_path / "out",
        provider_config=kwargs.pop("provider_config", _quick_config()),
        provider=provider,
        embedding_model=_HashEmbeddingModel(),
        **kwargs,
    )
    lines = (tmp_path / "out" / "post.jsonl").read_text(encoding="utf-8").splitlines()
    return summary, [json.loads(line) for line in lines]


_TITLE_AND_BODY = {
    "title": ("{post_id} title", ["post_id"]),
    "body": ("{post_id} body for <{title}>", ["post_id", "title"]),
}


def test_a_field_is_written_from_the_final_version_of_the_one_it_quotes(tmp_path: Path) -> None:
    def script(prompt: str) -> str:
        if " body for " in prompt:
            return prompt
        rejected = "Rejected attempt" in prompt
        return f"{prompt.split()[0]} final" if rejected else "Dear [Name]"

    summary, rows = _generate(
        tmp_path, _post_schema(6, **_TITLE_AND_BODY), _ScriptedProvider(script)
    )
    assert summary.discard_count == 0
    for row in rows:
        assert row["title"] == f"{row['post_id']} final"
        assert f"<{row['title']}>" in row["body"]


def test_nothing_is_written_from_a_field_that_discards_its_row(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda prompt: "Dear [Name]")
    summary, rows = _generate(tmp_path, _post_schema(3, **_TITLE_AND_BODY), provider)

    assert rows == []
    assert [d.field for d in summary.discards] == ["title"] * 3
    assert not any(" body for " in prompt for prompt in provider.prompts)


def test_two_rows_written_together_cannot_keep_the_same_text(tmp_path: Path) -> None:
    def script(prompt: str) -> str:
        return prompt.split()[0] if "Rejected attempt" in prompt else "The very same text"

    summary, rows = _generate(
        tmp_path, _post_schema(8, body=("{post_id} body", ["post_id"])), _ScriptedProvider(script)
    )
    assert summary.rows_per_entity["post"] == 8
    assert len({row["body"] for row in rows}) == 8


def test_regenerations_overlap_but_never_pass_the_concurrency_limit(tmp_path: Path) -> None:
    overlap: list[int] = []

    def script(prompt: str) -> str:
        if "Rejected attempt" in prompt:
            overlap.append(provider.in_flight)
            return prompt.split()[0]
        return "Dear [Name]"

    provider = _ScriptedProvider(script)
    _generate(
        tmp_path,
        _post_schema(12, body=("{post_id} body", ["post_id"])),
        provider,
        provider_config=_quick_config(max_concurrency=4),
    )
    assert max(overlap) > 1
    assert provider.peak == 4


def test_fields_that_do_not_depend_on_each_other_are_written_together(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda prompt: prompt)
    fields = {name: (f"{{post_id}} {name}", ["post_id"]) for name in ("one", "two", "three")}
    _generate(tmp_path, _post_schema(1, **fields), provider)
    assert provider.peak == 3


def test_rows_are_exported_in_order_whatever_finishes_first(tmp_path: Path) -> None:
    class Uneven:
        calls = 0

        async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
            self.calls += 1
            await asyncio.sleep(0.02 if self.calls % 2 else 0)
            return prompt

    raw = _post_schema(8, body=("{post_id} body", ["post_id"]))
    _, rows = _generate(tmp_path, raw, Uneven())
    reference = StructuralGenerator(load_schema(_write(tmp_path, raw))).generate_all()
    assert [row["post_id"] for row in rows] == [row["post_id"] for row in reference["post"]]


def test_audits_do_not_hold_the_next_batch_and_are_all_reported_in_order(tmp_path: Path) -> None:
    log: list[str] = []

    class SlowChecker(PlausibilityChecker):
        async def check(
            self, entity: str, rows: Any, *, start_index: int = 0
        ) -> list[PlausibilityFinding]:
            await asyncio.sleep(0.2 if start_index == 0 else 0)
            log.append(f"audited {entity} {start_index}")
            return [PlausibilityFinding(entity, (start_index,), (), "odd")]

    def progress(event: ProgressEvent) -> None:
        if event.event_type == "batch_progress":
            log.append("batch")

    summary, _ = _generate(
        tmp_path,
        _post_schema(6, body=("{post_id} body", ["post_id"])),
        EchoProvider(),
        batch_size=3,
        plausibility_checker=SlowChecker(),
        progress=progress,
    )
    assert log.index("audited user 0") > max(i for i, entry in enumerate(log) if entry == "batch")
    assert [(f.entity, f.rows) for f in summary.plausibility] == [
        ("user", (0,)),
        ("user", (3,)),
        ("post", (0,)),
        ("post", (3,)),
    ]


def _bio_schema(body: tuple[str, list[str]]) -> dict[str, Any]:
    """Twelve users with a generated ``bio`` and thirty posts that relate to them."""
    raw = _post_schema(30, body=body)
    raw["entities"]["user"]["count"] = 12
    raw["entities"]["user"]["fields"]["bio"] = {
        "generation_type": "llm",
        "prompt": "{user_id} bio",
        "context": ["user_id"],
    }
    return raw


@pytest.mark.parametrize(
    "body",
    [
        ("{post_id} by {author.full_name}", ["post_id", "author.full_name"]),
        ("{post_id} body", ["post_id"]),
    ],
    ids=["prompt quotes the parent", "prompt does not"],
)
def test_no_child_points_at_a_discarded_parent(tmp_path: Path, body: Any) -> None:
    def script(prompt: str) -> str:
        discarded = " bio" in prompt and prompt[0] in "01234567"
        return "Dear [Name]" if discarded else prompt

    summary, posts = _generate(tmp_path, _bio_schema(body), _ScriptedProvider(script), batch_size=5)
    users = {row["user_id"] for row in _read_jsonl(tmp_path / "out" / "user.jsonl")}
    assert 0 < len(users) < 12
    assert summary.rows_per_entity == {"user": len(users), "post": 30}
    assert {post["author"] for post in posts} <= users


def test_the_run_stops_when_every_parent_is_discarded(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda prompt: "Dear [Name]")
    with pytest.raises(NoParentRowsError, match="all 12 of them were discarded"):
        _generate(tmp_path, _bio_schema(("{post_id} body", ["post_id"])), provider)
    assert not any(" body" in prompt for prompt in provider.prompts)
