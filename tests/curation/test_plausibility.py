"""Tests for the plausibility gate: prompt shape, defensive parsing, and reporting."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import pytest

from schemaloom.curation.plausibility import (
    LLMPlausibilityChecker,
    PlausibilityFinding,
    build_prompt,
    parse_findings,
)
from schemaloom.generators.llm import LLMGenerationConfig

_ROWS = [
    {
        "flat_id": "6f1a1d0e-6f9e-4a3a-9a5b-2f7c1c1b0aa1",
        "type": "studio",
        "square_metres": 236,
        "rooms": 4,
        "listed_at": datetime(2025, 3, 1, 14, 30),
        "advert": None,
    },
    {
        "flat_id": "0a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d",
        "type": "flat",
        "square_metres": 70,
        "rooms": 2,
        "listed_at": datetime(2025, 4, 2, 9, 0),
        "advert": None,
    },
]

_CONFIG = LLMGenerationConfig(provider="openai", model="gpt-4o-mini")


class _StubProvider:
    """Records the prompt it was given and replies with a canned answer."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.prompts: list[str] = []
        self.systems: list[Any] = []

    async def generate(self, prompt: str, *, model: str, system: Any = None, **kw: Any) -> str:
        self.prompts.append(prompt)
        self.systems.append(system)
        return self.answer


class _BoomProvider:
    async def generate(self, prompt: str, *, model: str, **kw: Any) -> str:
        raise RuntimeError("provider exploded")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------


def test_prompt_carries_every_meaningful_column_and_numbers_rows() -> None:
    prompt = build_prompt("flats", _ROWS, schema_name="listings")

    assert "type | square_metres | rooms | listed_at" in prompt
    assert "  1 | studio | 236 | 4 | 2025-03-01" in prompt
    assert "  2 | flat | 70 | 2 | 2025-04-02" in prompt
    assert 'named "listings"' in prompt


def test_prompt_drops_opaque_ids_and_ungenerated_llm_fields() -> None:
    prompt = build_prompt("flats", _ROWS)

    # The uuid column is pure token cost with no domain meaning; `advert` is still None.
    assert "flat_id" not in prompt
    assert "6f1a1d0e" not in prompt
    assert "advert" not in prompt


# ---------------------------------------------------------------------------
# Parsing (defensive: a report-only gate must never fail a run)
# ---------------------------------------------------------------------------


def test_parses_findings_and_maps_row_numbers_to_run_positions() -> None:
    answer = '[{"rows": [1, 2], "columns": ["type", "rooms"], "reason": "a studio has one room"}]'

    findings = parse_findings(answer, "flats", batch_size=2, start_index=50)

    assert findings == [
        PlausibilityFinding("flats", (50, 51), ("type", "rooms"), "a studio has one room")
    ]


def test_accepts_an_answer_wrapped_in_a_code_fence() -> None:
    answer = '```json\n[{"rows": [1], "reason": "impossible"}]\n```'

    findings = parse_findings(answer, "flats", batch_size=2)

    assert len(findings) == 1
    assert findings[0].columns == ()


def test_empty_array_means_every_row_is_possible() -> None:
    assert parse_findings("[]", "flats", batch_size=2) == []


@pytest.mark.parametrize(
    "answer",
    [
        "not json at all",
        '{"rows": [1], "reason": "an object, not an array"}',
        '[{"rows": [], "reason": "no rows"}]',
        '[{"rows": [1]}]',  # no reason
        '[{"rows": [7], "reason": "row out of range"}]',
        '["a bare string"]',
    ],
)
def test_malformed_answers_yield_no_findings_instead_of_raising(answer: str) -> None:
    assert parse_findings(answer, "flats", batch_size=2) == []


def test_out_of_range_rows_are_dropped_but_valid_ones_survive() -> None:
    answer = '[{"rows": [1, 99], "reason": "partially invented"}]'

    findings = parse_findings(answer, "flats", batch_size=2)

    assert findings[0].rows == (0,)


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------


def test_checker_audits_a_batch_through_the_provider() -> None:
    provider = _StubProvider('[{"rows": [1], "columns": ["type"], "reason": "studio, 4 rooms"}]')
    checker = LLMPlausibilityChecker(_CONFIG, provider, schema_name="listings")

    findings = asyncio.run(checker.check("flats", _ROWS, start_index=10))

    assert len(provider.prompts) == 1  # one call per batch, not per row
    assert provider.systems[0] is not None
    assert findings[0].rows == (10,)
    assert findings[0].reason == "studio, 4 rooms"


def test_empty_batch_costs_no_call() -> None:
    provider = _StubProvider("[]")
    checker = LLMPlausibilityChecker(_CONFIG, provider)

    assert asyncio.run(checker.check("flats", [])) == []
    assert provider.prompts == []


def test_a_failing_provider_never_fails_the_run() -> None:
    checker = LLMPlausibilityChecker(_CONFIG, _BoomProvider())

    assert asyncio.run(checker.check("flats", _ROWS)) == []
