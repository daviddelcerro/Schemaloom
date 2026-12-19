"""Tests for the semantic (LLM) generation layer; every LLM call is mocked."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from schemaloom.generators.endpoint import API_BASE_ENV_VARS
from schemaloom.generators.llm import (
    _FIELD_GENERATION_SYSTEM_PROMPT,
    FieldGenerationError,
    LiteLLMProvider,
    LLMGenerationConfig,
    ProviderSpec,
    SemanticGenerator,
)
from schemaloom.generators.structural import StructuralGenerator
from schemaloom.schema import load_schema_from_dict

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class EchoProvider:
    """A provider that returns the prompt it received (proves interpolation/order)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.calls.append({"prompt": prompt, "model": model, **kwargs})
        return prompt


class CountingProvider:
    """Echoes the prompt and counts calls, so a re-generated field is visible."""

    def __init__(self) -> None:
        self.call_count = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        # The counter is part of the value so a silent regeneration changes it.
        self.call_count += 1
        return f"{prompt}#{self.call_count}"


class BlankThenCleanProvider:
    """Answers blank the first ``blank_times`` calls, then returns real text."""

    def __init__(self, blank_times: int) -> None:
        self._blank_times = blank_times
        self.call_count = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.call_count += 1
        return "   \n " if self.call_count <= self._blank_times else "real text"


class ConcurrencyProbeProvider:
    """Tracks the maximum number of concurrently in-flight calls."""

    def __init__(self, hold_seconds: float = 0.02) -> None:
        self._hold = hold_seconds
        self._in_flight = 0
        self.max_in_flight = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self._in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            await asyncio.sleep(self._hold)
        finally:
            self._in_flight -= 1
        return "ok"


class FlakyProvider:
    """Fails the first ``fail_times`` calls, then succeeds."""

    def __init__(self, fail_times: int) -> None:
        self._fail_times = fail_times
        self.call_count = 0

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.call_count += 1
        if self.call_count <= self._fail_times:
            raise RuntimeError(f"transient failure {self.call_count}")
        return "recovered"


class ProviderRoutingStub:
    """Fails for one provider name, succeeds for another (drives fallback)."""

    def __init__(self, failing_provider: str) -> None:
        self._failing = failing_provider
        self.calls: list[str] = []

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        provider = kwargs["provider"]
        self.calls.append(provider)
        if provider == self._failing:
            raise RuntimeError(f"{provider} is down")
        return "from-fallback"


class AlwaysFailsProvider:
    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        raise RuntimeError("hard failure")


# ---------------------------------------------------------------------------
# Schema/data helpers
# ---------------------------------------------------------------------------


def _ordered_llm_schema(count: int = 4) -> dict:
    """Single entity with two llm fields, the second referencing the first."""
    return {
        "name": "profiles",
        "seed": 3,
        "entities": {
            "person": {
                "count": count,
                "fields": {
                    "full_name": {"generation_type": "faker", "provider": "name"},
                    "bio": {
                        "generation_type": "llm",
                        "prompt": "Bio for {full_name}.",
                        "context": ["full_name"],
                    },
                    "summary": {
                        "generation_type": "llm",
                        "prompt": "Summary using [{bio}] and {full_name}.",
                        "context": ["bio", "full_name"],
                    },
                },
            }
        },
    }


def _relational_schema(person_count: int = 4, message_count: int = 6) -> dict:
    """Two entities: a message whose note references its sender's name."""
    return {
        "name": "messages",
        "seed": 11,
        "entities": {
            "person": {
                "count": person_count,
                "fields": {
                    "person_id": {"generation_type": "faker", "provider": "uuid4"},
                    "full_name": {"generation_type": "faker", "provider": "name"},
                },
            },
            "message": {
                "count": message_count,
                "relations": {"sender": {"entity": "person"}},
                "fields": {
                    "message_id": {"generation_type": "faker", "provider": "uuid4"},
                    "note": {
                        "generation_type": "llm",
                        "prompt": "Write a note from {sender.full_name}.",
                        "context": ["sender.full_name"],
                    },
                },
            },
        },
    }


def _single_field_schema(count: int) -> dict:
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
        "max_concurrency": 8,
    }
    base.update(overrides)
    return LLMGenerationConfig(**base)


# ---------------------------------------------------------------------------
# LiteLLMProvider
# ---------------------------------------------------------------------------


def test_litellm_provider_passes_model_and_prompt_and_parses_response() -> None:
    recorded: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> Any:
        recorded.update(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="generated text"))]
        )

    provider = LiteLLMProvider(acompletion=fake_acompletion)
    result = asyncio.run(
        provider.generate("Hello there", model="gpt-4o-mini", provider="openai", temperature=0.3)
    )

    assert result == "generated text"
    assert recorded["model"] == "gpt-4o-mini"
    assert recorded["custom_llm_provider"] == "openai"
    assert recorded["temperature"] == 0.3
    assert recorded["messages"] == [{"role": "user", "content": "Hello there"}]


def test_litellm_provider_parses_dict_response() -> None:
    async def fake_acompletion(**kwargs: Any) -> Any:
        return {"choices": [{"message": {"content": "dict text"}}]}

    provider = LiteLLMProvider(acompletion=fake_acompletion)
    result = asyncio.run(provider.generate("hi", model="m"))

    assert result == "dict text"


# ---------------------------------------------------------------------------
# Endpoint, reasoning switch and reasoning clean-up
# ---------------------------------------------------------------------------


def _recorded_call(answer: str = "ok", **kwargs: Any) -> tuple[str, dict[str, Any]]:
    """Run one LiteLLMProvider call against a stub and return (text, params sent)."""
    recorded: dict[str, Any] = {}

    async def fake_acompletion(**params: Any) -> Any:
        recorded.update(params)
        return {"choices": [{"message": {"content": answer}}]}

    provider = LiteLLMProvider(acompletion=fake_acompletion)
    return asyncio.run(provider.generate("hi", model="m", **kwargs)), recorded


@pytest.fixture
def no_base_url_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in API_BASE_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


_LOCAL = "http://localhost:8080/v1"


def test_reasoning_is_switched_off_on_a_self_hosted_endpoint(no_base_url_env: None) -> None:
    _, params = _recorded_call(provider="openai", api_base=_LOCAL, reasoning=False)

    assert params["api_base"] == _LOCAL
    assert params["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "reasoning" not in params


def test_base_url_from_the_environment_also_gets_the_switch(
    no_base_url_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", _LOCAL)
    _, params = _recorded_call(provider="openai", reasoning=False)

    assert params["api_base"] == _LOCAL
    assert "extra_body" in params


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider": "openai", "api_base": _LOCAL, "reasoning": True},
        {"provider": "openai", "api_base": _LOCAL},
        {"provider": "openai", "reasoning": False},
        {"provider": "openai", "api_base": "https://api.openai.com/v1", "reasoning": False},
        {"provider": "anthropic", "reasoning": False},
    ],
)
def test_the_switch_is_never_sent_where_it_does_not_belong(
    no_base_url_env: None, kwargs: dict[str, Any]
) -> None:
    """Hosted providers reject unknown parameters, so a stray switch would fail every row."""
    _, params = _recorded_call(**kwargs)

    assert "extra_body" not in params


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>plan it</think>\n\nThe answer.", "The answer."),
        ("<Thinking>\nline one\nline two\n</Thinking>The answer.", "The answer."),
        ("plan it\n</think>\n\nThe answer.", "The answer."),
        ("<think>ran out of tokens", ""),
        ("  No reasoning here.\n", "  No reasoning here.\n"),
        ("I think < 3 options remain.", "I think < 3 options remain."),
    ],
)
def test_reasoning_blocks_are_removed_from_the_answer(raw: str, expected: str) -> None:
    text, _ = _recorded_call(raw)

    assert text == expected


def test_an_answer_that_is_only_reasoning_is_retried() -> None:
    """Nothing left after clean-up is a blank completion, so the retry path handles it."""
    answers = iter(["<think>never finished", "<think>ok</think>A clean value."])

    async def fake_acompletion(**params: Any) -> Any:
        return {"choices": [{"message": {"content": next(answers)}}]}

    schema = load_schema_from_dict(_single_field_schema(count=1))
    generator = SemanticGenerator(
        schema, _config(max_retries=1), LiteLLMProvider(acompletion=fake_acompletion)
    )
    rows = asyncio.run(generator.generate_all(StructuralGenerator(schema).generate_all()))

    entity = next(iter(rows))
    assert "A clean value." in rows[entity][0].values()


def test_a_fallback_never_inherits_the_primary_base_url() -> None:
    config = _config(
        api_base=_LOCAL, fallback_providers=[{"provider": "openai", "model": "gpt-4o-mini"}]
    )

    assert [spec.api_base for spec in config.provider_chain()] == [_LOCAL, None]


def test_field_generation_disables_reasoning_by_default() -> None:
    seen: list[dict[str, Any]] = []

    class Recorder:
        async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
            seen.append(kwargs)
            return "value"

    schema = load_schema_from_dict(_single_field_schema(count=1))
    generator = SemanticGenerator(schema, _config(api_base=_LOCAL), Recorder())
    asyncio.run(generator.generate_all(StructuralGenerator(schema).generate_all()))

    assert seen[0]["reasoning"] is False
    assert seen[0]["api_base"] == _LOCAL


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------


def test_litellm_provider_prepends_system_message_when_given() -> None:
    recorded: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> Any:
        recorded.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    provider = LiteLLMProvider(acompletion=fake_acompletion)
    asyncio.run(provider.generate("Write a bio.", model="m", system="Be terse."))

    assert recorded["messages"] == [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "Write a bio."},
    ]


def test_litellm_provider_omits_system_message_by_default() -> None:
    """No ``system`` argument means no system message: the interface stays generic."""
    recorded: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> Any:
        recorded.update(kwargs)
        return {"choices": [{"message": {"content": "ok"}}]}

    provider = LiteLLMProvider(acompletion=fake_acompletion)
    asyncio.run(provider.generate("Write a bio.", model="m"))

    assert recorded["messages"] == [{"role": "user", "content": "Write a bio."}]
    assert all(message["role"] != "system" for message in recorded["messages"])


def test_bulk_generation_sends_the_field_generation_system_prompt() -> None:
    schema = load_schema_from_dict(_ordered_llm_schema(count=2))
    structural = StructuralGenerator(schema).generate_all()
    provider = EchoProvider()

    asyncio.run(SemanticGenerator(schema, _config(), provider).generate_all(structural))

    assert provider.calls  # 2 rows x 2 llm fields
    assert all(call["system"] == _FIELD_GENERATION_SYSTEM_PROMPT for call in provider.calls)


def test_regeneration_sends_the_field_generation_system_prompt() -> None:
    """The curation retry path shares the call site, so it gets the framing too."""
    schema = load_schema_from_dict(_ordered_llm_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    row = structural["person"][0]
    provider = EchoProvider()
    gen = SemanticGenerator(schema, _config(), provider)

    asyncio.run(gen.regenerate_field("person", row, "bio", {}, rejected_values=["old bio"]))

    assert len(provider.calls) == 1
    assert provider.calls[0]["system"] == _FIELD_GENERATION_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# SemanticGenerator: successful ordered fill
# ---------------------------------------------------------------------------


def test_generate_all_fills_all_llm_fields_in_order() -> None:
    schema = load_schema_from_dict(_ordered_llm_schema(count=3))
    structural = StructuralGenerator(schema).generate_all()
    provider = EchoProvider()

    result = asyncio.run(SemanticGenerator(schema, _config(), provider).generate_all(structural))

    for row in result["person"]:
        assert row["bio"] == f"Bio for {row['full_name']}."
        # The summary was generated after the bio and interpolated the bio's value,
        # proving llm fields are filled in field order.
        assert row["summary"] == f"Summary using [{row['bio']}] and {row['full_name']}."


def _parent_llm_schema() -> dict:
    """A parent whose own name is llm-generated, plus a child quoting it."""
    return {
        "name": "repos",
        "seed": 5,
        "entities": {
            "repo": {
                "count": 3,
                "fields": {
                    "repo_id": {"generation_type": "faker", "provider": "uuid4"},
                    "name": {
                        "generation_type": "llm",
                        "prompt": "Name a repository.",
                        "context": ["repo_id"],
                    },
                },
            },
            "issue": {
                "count": 4,
                "relations": {"repo": {"entity": "repo"}},
                "fields": {
                    "issue_id": {"generation_type": "faker", "provider": "uuid4"},
                    "body": {
                        "generation_type": "llm",
                        "prompt": "Issue for {repo.name}.",
                        "context": ["repo.name"],
                    },
                },
            },
        },
    }


def test_already_filled_parent_fields_are_not_regenerated() -> None:
    """A parent passed as a relation target is context, not work.

    The pipeline fills a child batch by handing the generator its already-curated and
    already-exported parents alongside it. Regenerating a parent's llm field there
    rewrote it in memory after export, so the child's text quoted a name its foreign key
    no longer resolved to — the row shipped describing the wrong parent.
    """
    schema = load_schema_from_dict(_parent_llm_schema())
    structural = StructuralGenerator(schema).generate_all()
    provider = CountingProvider()
    generator = SemanticGenerator(schema, _config(), provider)

    repos = structural["repo"]
    asyncio.run(generator.generate_all({"repo": repos}))
    names_after_export = [row["name"] for row in repos]
    calls_after_export = provider.call_count

    asyncio.run(generator.generate_all({"repo": repos, "issue": structural["issue"]}))

    assert [row["name"] for row in repos] == names_after_export
    assert provider.call_count == calls_after_export + len(structural["issue"])
    for issue in structural["issue"]:
        expected = next(r["name"] for r in repos if r["repo_id"] == issue["repo"])
        assert issue["body"].startswith(f"Issue for {expected}.")


def test_a_blank_completion_is_retried_as_a_provider_failure() -> None:
    """Blank text is the provider failing to answer, not the model answering badly.

    Returned as a value it reached curation, which rewrote the prompt and escalated
    temperature against a provider that had produced nothing — spending the row's whole
    regeneration budget on something no prompt can fix.
    """
    schema = load_schema_from_dict(_single_field_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    provider = BlankThenCleanProvider(blank_times=2)
    config = _config(max_retries=3, retry_base_delay_seconds=0.0)

    result = asyncio.run(SemanticGenerator(schema, config, provider).generate_all(structural))

    assert provider.call_count == 3  # two blanks retried, third accepted
    assert all(row["text"] == "real text" for row in result["item"])


def test_a_provider_that_only_ever_answers_blank_fails_the_field() -> None:
    """Exhausting retries on blank text must surface as a failure, not an empty value."""
    schema = load_schema_from_dict(_single_field_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    config = _config(max_retries=1, retry_base_delay_seconds=0.0)

    with pytest.raises(FieldGenerationError) as caught:
        asyncio.run(
            SemanticGenerator(schema, config, BlankThenCleanProvider(blank_times=99)).generate_all(
                structural
            )
        )

    assert "empty completion" in str(caught.value)


def test_cross_relation_context_is_resolved() -> None:
    schema = load_schema_from_dict(_relational_schema())
    structural = StructuralGenerator(schema).generate_all()
    provider = EchoProvider()

    result = asyncio.run(SemanticGenerator(schema, _config(), provider).generate_all(structural))

    people_by_name = {p["full_name"] for p in result["person"]}
    for msg in result["message"]:
        assert msg["note"].startswith("Write a note from ")
        sender_name = msg["note"][len("Write a note from ") : -1]
        assert sender_name in people_by_name


# ---------------------------------------------------------------------------
# SemanticGenerator: concurrency bound
# ---------------------------------------------------------------------------


def test_concurrency_never_exceeds_max_concurrency() -> None:
    schema = load_schema_from_dict(_single_field_schema(count=12))
    structural = StructuralGenerator(schema).generate_all()
    provider = ConcurrencyProbeProvider(hold_seconds=0.02)
    config = _config(max_concurrency=3)

    asyncio.run(SemanticGenerator(schema, config, provider).generate_all(structural))

    assert provider.max_in_flight <= 3
    assert provider.max_in_flight > 1  # confirms calls actually run concurrently


# ---------------------------------------------------------------------------
# SemanticGenerator: retry with backoff
# ---------------------------------------------------------------------------


def test_retries_with_backoff_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    schema = load_schema_from_dict(_single_field_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    provider = FlakyProvider(fail_times=2)
    config = _config(max_retries=5, retry_base_delay_seconds=0.5)

    result = asyncio.run(SemanticGenerator(schema, config, provider).generate_all(structural))

    assert result["item"][0]["text"] == "recovered"
    assert provider.call_count == 3  # two failures + one success
    assert delays == [0.5, 1.0]  # exponential backoff between the retries


# ---------------------------------------------------------------------------
# SemanticGenerator: provider fallback
# ---------------------------------------------------------------------------


def test_falls_back_to_next_provider_when_primary_exhausted() -> None:
    schema = load_schema_from_dict(_single_field_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    provider = ProviderRoutingStub(failing_provider="openai")
    config = _config(
        provider="openai",
        model="gpt-4o-mini",
        fallback_providers=[ProviderSpec(provider="anthropic", model="claude-3-5")],
        max_retries=2,
    )

    result = asyncio.run(SemanticGenerator(schema, config, provider).generate_all(structural))

    assert result["item"][0]["text"] == "from-fallback"
    # Primary attempted max_retries + 1 times, then the fallback once.
    assert provider.calls == ["openai", "openai", "openai", "anthropic"]


# ---------------------------------------------------------------------------
# SemanticGenerator: total failure is structured, not a silent placeholder
# ---------------------------------------------------------------------------


def test_total_failure_raises_structured_error_without_placeholder() -> None:
    schema = load_schema_from_dict(_single_field_schema(count=1))
    structural = StructuralGenerator(schema).generate_all()
    provider = AlwaysFailsProvider()
    config = _config(
        provider="openai",
        model="gpt-4o-mini",
        fallback_providers=[ProviderSpec(provider="anthropic", model="claude-3-5")],
        max_retries=1,
    )

    with pytest.raises(FieldGenerationError) as exc:
        asyncio.run(SemanticGenerator(schema, config, provider).generate_all(structural))

    failure = exc.value.failure
    assert failure.entity == "item"
    assert failure.field == "text"
    assert failure.row_index == 0
    # Both providers were tried and recorded; the field was never silently filled.
    assert [a.provider for a in failure.attempts] == ["openai", "anthropic"]
    assert structural["item"][0]["text"] is None


# ---------------------------------------------------------------------------
# SemanticGenerator: streaming batch iterator
# ---------------------------------------------------------------------------


def test_iter_batches_yields_all_rows_preserving_identity() -> None:
    schema = load_schema_from_dict(_single_field_schema(count=7))
    structural = StructuralGenerator(schema).generate_all()
    original_rows = list(structural["item"])  # same objects, for identity checks
    provider = EchoProvider()

    async def collect() -> list[tuple[str, list[dict[str, Any]]]]:
        gen = SemanticGenerator(schema, _config(), provider)
        return [batch async for batch in gen.iter_batches(structural, batch_size=3)]

    batches = asyncio.run(collect())

    assert [len(rows) for _, rows in batches] == [3, 3, 1]
    yielded = [row for _, rows in batches for row in rows]
    assert len(yielded) == 7
    # Row identity is preserved: the yielded objects are the very same structural rows.
    for produced, original in zip(yielded, original_rows):
        assert produced is original
        assert produced["text"] == f"Describe {produced['item_id']}."


def test_iter_batches_rejects_non_positive_batch_size() -> None:
    schema = load_schema_from_dict(_single_field_schema(count=2))
    structural = StructuralGenerator(schema).generate_all()

    async def run() -> None:
        gen = SemanticGenerator(schema, _config(), EchoProvider())
        async for _ in gen.iter_batches(structural, batch_size=0):
            pass

    with pytest.raises(ValueError, match="batch_size must be positive"):
        asyncio.run(run())


# ---------------------------------------------------------------------------
# `when`: a field that only applies to some rows
# ---------------------------------------------------------------------------


def _conditional_schema(count: int = 8) -> dict:
    """One entity whose note only applies to rows whose status is 'closed'."""
    return {
        "name": "issues",
        "seed": 5,
        "entities": {
            "issue": {
                "count": count,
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
                        "prompt": "Describe {issue_id}.",
                        "context": ["issue_id"],
                    },
                    "resolution_note": {
                        "generation_type": "llm",
                        "prompt": "How {issue_id} was fixed.",
                        "context": ["issue_id"],
                        "when": {"field": "status", "in": ["closed"]},
                    },
                },
            }
        },
    }


def test_conditional_field_is_filled_only_on_matching_rows() -> None:
    schema = load_schema_from_dict(_conditional_schema())
    structural = StructuralGenerator(schema).generate_all()
    provider = EchoProvider()

    result = asyncio.run(SemanticGenerator(schema, _config(), provider).generate_all(structural))

    rows = result["issue"]
    assert {row["status"] for row in rows} == {"open", "closed"}  # both cases present
    for row in rows:
        assert row["description"] is not None  # unconditional field: always filled
        if row["status"] == "closed":
            assert row["resolution_note"] is not None
        else:
            assert row["resolution_note"] is None


def test_a_skipped_field_costs_no_provider_call_and_is_counted() -> None:
    schema = load_schema_from_dict(_conditional_schema())
    structural = StructuralGenerator(schema).generate_all()
    provider = EchoProvider()
    generator = SemanticGenerator(schema, _config(), provider)

    result = asyncio.run(generator.generate_all(structural))

    rows = result["issue"]
    open_rows = sum(1 for row in rows if row["status"] == "open")
    # One call per row for `description`, plus one only for the closed rows.
    assert len(provider.calls) == len(rows) + (len(rows) - open_rows)
    assert generator.skipped == {("issue", "resolution_note"): open_rows}


def test_no_condition_means_no_skips() -> None:
    schema = load_schema_from_dict(_ordered_llm_schema())
    structural = StructuralGenerator(schema).generate_all()
    generator = SemanticGenerator(schema, _config(), EchoProvider())

    asyncio.run(generator.generate_all(structural))

    assert generator.skipped == {}
