"""Tests for the regeneration path: temperature escalation + rejected-attempt context.

A low-temperature local model can regenerate byte-identical output on every retry and
burn the whole retry budget. The regeneration path counters this by (a) escalating the
sampling temperature per retry (capped) and (b) feeding the actual rejected text back
into the prompt as negative context. These tests pin both behaviours down through a
capturing mock provider (no network, no API keys), plus a full-pipeline regression that
reproduces the observed "identical output every attempt" symptom.

Coroutines are driven with ``asyncio.run`` (the project depends on no pytest-asyncio
plugin), matching the other generator tests.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from sdg.curation.dedup import SemanticDeduplicator
from sdg.curation.diversity import DiversityAnalyzer
from sdg.generators.llm import LLMGenerationConfig, SemanticGenerator
from sdg.generators.structural import StructuralGenerator
from sdg.pipeline import generate_dataset
from sdg.schema import load_schema_from_dict


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class CapturingProvider:
    """Records every call's prompt and keyword args (temperature, provider, model)."""

    def __init__(self, reply: str = "regenerated text") -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.calls.append({"prompt": prompt, "model": model, **kwargs})
        return self.reply

    @property
    def temperatures(self) -> list[float]:
        return [call["temperature"] for call in self.calls]


class LowDiversityProvider:
    """Simulates a low-temperature model: identical output until temperature escalates.

    Below ``threshold`` every call returns the same string regardless of the prompt, so
    the second row is guaranteed to collide with the first under dedup. Once regeneration
    pushes the temperature past ``threshold`` the model finally emits distinct text. This
    is the exact failure the escalation is meant to break out of.
    """

    def __init__(self, threshold: float = 0.95) -> None:
        self._threshold = threshold
        self._distinct = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        temperature = kwargs.get("temperature", 0.0)
        if temperature > self._threshold:
            self._distinct += 1
            return f"Distinct escalated body number {self._distinct}."
        return "Identical low-diversity body."


class HashEmbeddingModel:
    """Maps each distinct string to its own orthogonal one-hot vector (exact-match dedup)."""

    _DIM = 256

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._DIM), dtype=np.float64)
        for row, text in enumerate(texts):
            idx = self._index.setdefault(text, len(self._index))
            matrix[row, idx % self._DIM] = 1.0
        return matrix


# ---------------------------------------------------------------------------
# Schema/config helpers
# ---------------------------------------------------------------------------


def _single_field_schema(count: int = 1) -> dict:
    return {
        "name": "notes",
        "seed": 5,
        "entities": {
            "item": {
                "count": count,
                "fields": {
                    "item_id": {"generation_type": "faker", "provider": "uuid4"},
                    "text": {
                        "generation_type": "llm",
                        "prompt": "Describe {item_id}.",
                        "context": ["item_id"],
                    },
                },
            }
        },
    }


def _config(**overrides: Any) -> LLMGenerationConfig:
    base: dict[str, Any] = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "max_retries": 0,
        "retry_base_delay_seconds": 0.0,
    }
    base.update(overrides)
    return LLMGenerationConfig(**base)


def _first_item_row(schema_dict: dict) -> tuple[Any, dict[str, Any]]:
    schema = load_schema_from_dict(schema_dict)
    structural = StructuralGenerator(schema).generate_all()
    return schema, structural["item"][0]


# ---------------------------------------------------------------------------
# temperature_for_retry: the escalation arithmetic
# ---------------------------------------------------------------------------


def test_temperature_for_retry_is_baseline_for_the_first_attempt() -> None:
    config = _config(temperature=0.2, retry_temperature_increment=0.3, max_temperature=0.9)
    # 0 (initial generation) and negatives are all the untouched baseline.
    assert config.temperature_for_retry(0) == 0.2
    assert config.temperature_for_retry(-1) == 0.2


def test_temperature_for_retry_increases_then_caps_at_max() -> None:
    config = _config(temperature=0.2, retry_temperature_increment=0.3, max_temperature=0.9)
    # 0.2+0.3, 0.2+0.6, 0.2+0.9->cap, 0.2+1.2->cap
    assert config.temperature_for_retry(1) == 0.5
    assert config.temperature_for_retry(2) == 0.8
    assert config.temperature_for_retry(3) == 0.9  # clamped (would be 1.1)
    assert config.temperature_for_retry(4) == 0.9  # still clamped


# ---------------------------------------------------------------------------
# Baseline (first attempt) is unchanged
# ---------------------------------------------------------------------------


def test_first_generation_uses_baseline_temperature_unchanged() -> None:
    schema, _ = _first_item_row(_single_field_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    provider = CapturingProvider()
    config = _config(temperature=0.55, retry_temperature_increment=0.3, max_temperature=1.5)

    asyncio.run(SemanticGenerator(schema, config, provider).generate_all(structural))

    # The initial fill (attempt 1) never escalates and never appends negative context.
    assert provider.temperatures == [0.55]
    assert "Rejected attempt" not in provider.calls[0]["prompt"]


# ---------------------------------------------------------------------------
# Regeneration escalates temperature and is capped
# ---------------------------------------------------------------------------


def test_regeneration_escalates_temperature_across_attempts_and_caps() -> None:
    schema, row = _first_item_row(_single_field_schema(count=1))
    provider = CapturingProvider()
    config = _config(temperature=0.2, retry_temperature_increment=0.3, max_temperature=0.9)
    gen = SemanticGenerator(schema, config, provider)

    async def run() -> None:
        for attempt in range(1, 5):
            await gen.regenerate_field(
                "item", row, "text", {}, attempt=attempt, rejected_values=["old"]
            )

    asyncio.run(run())

    # Strictly increasing until the cap binds, then pinned at max_temperature.
    assert provider.temperatures == [0.5, 0.8, 0.9, 0.9]
    assert max(provider.temperatures) == config.max_temperature


# ---------------------------------------------------------------------------
# Regeneration prompt carries the actual rejected value(s), not "try again"
# ---------------------------------------------------------------------------


def test_regeneration_prompt_includes_previous_rejected_values() -> None:
    schema, row = _first_item_row(_single_field_schema(count=1))
    provider = CapturingProvider()
    gen = SemanticGenerator(schema, _config(), provider)

    asyncio.run(
        gen.regenerate_field(
            "item",
            row,
            "text",
            {},
            attempt=2,
            rejected_values=["FIRST REJECTED TEXT", "SECOND REJECTED TEXT"],
            rejection_reason="near-duplicate of an earlier accepted value",
        )
    )

    prompt = provider.calls[-1]["prompt"]
    # The original template is preserved and both concrete rejected values are named.
    assert "Describe " in prompt
    assert "FIRST REJECTED TEXT" in prompt
    assert "SECOND REJECTED TEXT" in prompt
    assert "near-duplicate of an earlier accepted value" in prompt


# ---------------------------------------------------------------------------
# Pipeline regression: escalation breaks a low-diversity model out of a loop
# ---------------------------------------------------------------------------


def _write_schema(tmp_path: Path, schema_dict: dict) -> Path:
    path = tmp_path / "schema.yaml"
    path.write_text(yaml.safe_dump(schema_dict, sort_keys=False), encoding="utf-8")
    return path


def _curation_kwargs(model: HashEmbeddingModel) -> dict[str, Any]:
    return {
        "deduplicator": SemanticDeduplicator(model=model),
        "diversity_analyzer": DiversityAnalyzer(model=model),
    }


def test_escalation_recovers_low_diversity_output_within_retries(tmp_path: Path) -> None:
    """The second row's identical output is broken by temperature escalation, not luck.

    Row 1 is accepted and registered. Row 2's initial fill (baseline temperature) returns
    byte-identical text and is rejected by dedup; the fixed prompt would reproduce it
    forever. Because each regeneration nudges the temperature up, the model eventually
    crosses its own diversity threshold and emits distinct, accepted text.
    """
    schema_path = _write_schema(tmp_path, _single_field_schema(count=2))
    out_dir = tmp_path / "out"
    model = HashEmbeddingModel()
    # threshold 0.95 with base 0.7 + 0.2/retry: retry 1 -> 0.9 (still identical),
    # retry 2 -> 1.1 (> threshold) -> distinct. So recovery needs > 1 retry.
    config = _config(
        temperature=0.7,
        retry_temperature_increment=0.2,
        max_temperature=1.5,
        max_retries=3,
    )

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=5,
        provider_config=config,
        provider=LowDiversityProvider(threshold=0.95),
        **_curation_kwargs(model),
    )

    assert summary.rows_per_entity["item"] == 2
    assert summary.discard_count == 0
    bodies = [row["text"] for row in _read_jsonl(out_dir / "item.jsonl")]
    assert len(set(bodies)) == 2  # the two accepted rows are genuinely distinct


def test_without_escalation_low_diversity_burns_the_retry_budget(tmp_path: Path) -> None:
    """Control: with the increment disabled the same model loops and the row is discarded.

    This is the pre-fix behaviour — identical prompt, identical (low) temperature, so the
    model repeats itself every attempt and dedup rejects all of them.
    """
    schema_path = _write_schema(tmp_path, _single_field_schema(count=2))
    out_dir = tmp_path / "out"
    model = HashEmbeddingModel()
    config = _config(
        temperature=0.7,
        retry_temperature_increment=0.0,  # escalation disabled
        max_temperature=1.5,
        max_retries=3,
    )

    summary = generate_dataset(
        schema_path,
        out_dir,
        seed=5,
        provider_config=config,
        provider=LowDiversityProvider(threshold=0.95),
        **_curation_kwargs(model),
    )

    assert summary.rows_per_entity["item"] == 1  # only the first row survives
    assert summary.discards_by_check("item") == {"dedup": 1}


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
