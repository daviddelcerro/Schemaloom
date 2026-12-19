"""Tests for the schema self-correction loop (:mod:`schemaloom.schema_init`).

No network and no provider: a stub :class:`~schemaloom.generators.llm.LLMProvider` returns canned
drafts and records the prompts it was given, so the tests can assert on *what the loop said
to the model* — which is the whole substance of the feature. Coroutines are driven with
:func:`asyncio.run` (the project depends on no pytest-asyncio plugin), matching the
generator and run-lifecycle tests.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from schemaloom._events import ProgressEvent
from schemaloom.schema.formula import FUNCTIONS
from schemaloom.schema_init import (
    EVENT_ATTEMPT_RESULT,
    EVENT_ATTEMPT_STARTED,
    SchemaDraftResult,
    SchemaInitConfig,
    build_prompt,
    draft_schema,
)

_VALID_SCHEMA = """\
name: books
seed: 3
entities:
  book:
    count: 5
    fields:
      book_id:
        generation_type: faker
        provider: uuid4
      title:
        generation_type: faker
        provider: sentence
"""

# Parses as YAML, but is not a valid schema: 'bogus' is not a generation_type the
# discriminated union accepts, so the loader rejects it with a structured error.
_INVALID_SCHEMA = """\
name: books
entities:
  book:
    count: 5
    fields:
      book_id:
        generation_type: bogus
"""

# Not even YAML: an unclosed flow mapping. This must be reported, not crash the loop.
_UNPARSABLE = "name: books\nentities: {book: "


class _StubProvider:
    """An :class:`LLMProvider` that returns canned completions and records its prompts."""

    def __init__(self, *completions: str) -> None:
        self.completions = list(completions)
        self.prompts: list[str] = []
        self.kwargs: list[dict[str, Any]] = []

    async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        self.kwargs.append({"model": model, **kwargs})
        # The last completion repeats, so a "never valid" stub needs only one entry.
        index = min(len(self.prompts) - 1, len(self.completions) - 1)
        return self.completions[index]


def _config(**overrides: Any) -> SchemaInitConfig:
    params: dict[str, Any] = {"provider": "ollama", "model": "llama3"}
    params.update(overrides)
    return SchemaInitConfig(**params)


def _run(
    provider: _StubProvider, **overrides: Any
) -> tuple[SchemaDraftResult, list[ProgressEvent]]:
    events: list[ProgressEvent] = []
    result = asyncio.run(
        draft_schema(
            "a dataset of books",
            _config(**overrides),
            provider=provider,
            progress=events.append,
        )
    )
    return result, events


# ---------------------------------------------------------------------------
# The happy path
# ---------------------------------------------------------------------------


def test_first_valid_draft_returns_immediately() -> None:
    provider = _StubProvider(_VALID_SCHEMA)
    result, _events = _run(provider)

    assert result.valid is True
    assert result.attempts_used == 1
    assert result.errors == []
    assert "book_id" in result.schema
    # No retry: the provider was called exactly once.
    assert len(provider.prompts) == 1


def test_code_fenced_output_is_unwrapped_not_wasted() -> None:
    provider = _StubProvider(f"```yaml\n{_VALID_SCHEMA}```")
    result, _events = _run(provider)

    assert result.valid is True
    assert result.attempts_used == 1
    assert not result.schema.startswith("```")


def test_provider_is_called_with_the_configured_model_and_provider() -> None:
    stub = _StubProvider(_VALID_SCHEMA)
    config = _config(provider="openai", model="gpt-4o-mini", temperature=0.1)
    asyncio.run(draft_schema("a dataset of books", config, provider=stub))

    call = stub.kwargs[0]
    assert call["model"] == "gpt-4o-mini"
    assert call["provider"] == "openai"
    assert call["temperature"] == 0.1
    # The timeout is always passed, so a slow local model cannot hang an init run.
    assert call["timeout"] > 0


# ---------------------------------------------------------------------------
# The self-correction loop: the errors are fed back
# ---------------------------------------------------------------------------


def test_retry_prompt_contains_the_previous_draft_and_its_structured_errors() -> None:
    provider = _StubProvider(_INVALID_SCHEMA, _VALID_SCHEMA)
    result, _events = _run(provider)

    assert result.valid is True
    assert result.attempts_used == 2

    first, second = provider.prompts
    # The first prompt knows nothing of any draft or error.
    assert _INVALID_SCHEMA.strip() not in first
    assert "PREVIOUS DRAFT" not in first

    # The second prompt carries the rejected draft verbatim...
    assert _INVALID_SCHEMA.strip() in second
    # ...the entity and field the validator located the problem at...
    assert "'book'" in second
    assert "'book_id'" in second
    # ...and the machine-readable detail from pydantic's own error (the allowed tags).
    assert "bogus" in second
    # The instruction is imperative, not passive context.
    assert "MUST FIX" in second


def test_unparsable_yaml_is_reported_as_an_error_and_costs_an_attempt() -> None:
    provider = _StubProvider(_UNPARSABLE, _VALID_SCHEMA)
    result, events = _run(provider)

    assert result.valid is True
    assert result.attempts_used == 2

    # The parse failure was surfaced as a normal structured error, not a crash...
    first_result = [e for e in events if e.event_type == EVENT_ATTEMPT_RESULT][0]
    assert first_result.payload["valid"] is False
    assert first_result.payload["error_count"] == 1
    error = first_result.payload["errors"][0]
    assert error["entity"] is None and error["field"] is None
    assert "invalid YAML" in error["message"]
    # ...and it was fed back into the retry prompt like any other error.
    assert "invalid YAML" in provider.prompts[1]


def test_exhausted_attempts_return_the_last_draft_and_its_errors() -> None:
    provider = _StubProvider(_INVALID_SCHEMA)  # never valid
    result, _events = _run(provider, max_attempts=3)

    # No exception: the bad draft is returned, never silently discarded.
    assert result.valid is False
    assert result.attempts_used == 3
    assert result.schema.strip() == _INVALID_SCHEMA.strip()
    assert result.errors, "the exhausted result must carry the final draft's errors"
    assert all(set(e) >= {"entity", "field", "key", "message"} for e in result.errors)
    assert len(provider.prompts) == 3


def test_max_attempts_of_one_never_retries() -> None:
    provider = _StubProvider(_INVALID_SCHEMA)
    result, _events = _run(provider, max_attempts=1)

    assert result.valid is False
    assert result.attempts_used == 1
    assert len(provider.prompts) == 1


# ---------------------------------------------------------------------------
# Progress events
# ---------------------------------------------------------------------------


def test_progress_emits_one_start_and_one_result_per_attempt_without_the_draft() -> None:
    provider = _StubProvider(_INVALID_SCHEMA, _VALID_SCHEMA)
    _result, events = _run(provider)

    types = [event.event_type for event in events]
    assert types == [
        EVENT_ATTEMPT_STARTED,
        EVENT_ATTEMPT_RESULT,
        EVENT_ATTEMPT_STARTED,
        EVENT_ATTEMPT_RESULT,
    ]

    started = events[0].payload
    assert started == {"attempt": 1, "max_attempts": 3}

    # The draft itself is never in the stream: it is returned in the result instead.
    for event in events:
        assert "schema" not in event.payload

    last = events[-1].payload
    assert last["attempt"] == 2
    assert last["valid"] is True
    assert last["error_count"] == 0
    assert last["errors"] == []


# ---------------------------------------------------------------------------
# The prompt itself
# ---------------------------------------------------------------------------


def test_prompt_carries_the_real_dsl_catalog_and_few_shot_examples() -> None:
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    # The grammar comes from the live introspection (the same catalog GET /schema/dsl
    # serves), so every discriminator tag is described.
    for tag in ("faker", "llm", "normal", "uniform", "categorical", "datetime_distribution"):
        assert tag in prompt
    assert "!= <relation_name>" in prompt

    # The few-shot examples come from the shipped template catalog.
    assert "emails_between_people" in prompt
    assert "iot_sensors" in prompt
    assert "tech_support" in prompt
    # ecommerce_orders is the parent/child example that teaches relation direction.
    assert "ecommerce_orders" in prompt

    # The user's description is in there, and the model is told to emit YAML only.
    assert "a dataset of books" in prompt
    assert "ONLY the YAML document" in prompt


def test_prompt_states_relation_directionality_rule_once() -> None:
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    # A relation is spelled out as one-way, with the "has many" side and a concrete example.
    assert "one-way" in prompt
    assert 'declaring the relation on the "many" side' in prompt
    assert "each order belongs to one customer" in prompt
    # The cycle rule appears exactly once (folded into the concrete mutual/self wording),
    # not duplicated by a second abstract formulation.
    assert prompt.count("may not form a cycle") == 1


def test_prompt_asks_for_one_schema_wide_locale_not_per_field() -> None:
    """The half-translated dataset (Spanish cities, US phones) is a per-field locale."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "locale: es_ES" in prompt
    assert "ONCE at the top level" in prompt
    assert "Spanish cities next to US phone numbers" in prompt


def test_prompt_forbids_two_hop_references_and_names_the_remedy() -> None:
    """A rejected two-hop reference was re-spelled, not fixed, until it burned every attempt."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "AT MOST ONE relation" in prompt
    assert "`{a.b.c}` is not" in prompt
    # The remedy matters more than the prohibition: the loop kept retrying the same shape.
    assert "do not re-spell it" in prompt
    # Both branches, because a second relation to an entity already reachable through the
    # first draws an unrelated row — a worse defect than the error it was meant to fix.
    assert "Declare a SECOND relation" in prompt
    assert "Do NOT add a second relation" in prompt
    assert "crediting a stranger" in prompt


def test_prompt_rejects_the_filler_faker_providers_by_name() -> None:
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    for filler in ("`word`", "`sentence`", "`catch_phrase`", "`bs`", "`paragraph`"):
        assert filler in prompt
    assert "rule: categorical` listing real values" in prompt


def test_prompt_steers_bounded_quantities_to_uniform_not_to_a_min_key() -> None:
    """`normal` has no `min`/`max`: asking for them produced a schema the loader rejects."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "CANNOT be bounded" in prompt
    assert "there is no `min` or `max` key" in prompt
    assert "use `uniform` with `low` and `high`" in prompt
    assert "dtype: int" in prompt


def test_prompt_says_a_float_cannot_be_rounded_to_decimals() -> None:
    """`round` is a nearest/floor/ceil mode for ints, not a decimal-places setting."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "there is no decimal-places option" in prompt
    assert "only when `dtype` is `int`" in prompt
    assert "grams instead of kilograms" in prompt


def test_prompt_rules_out_the_two_structures_that_silently_contradict_themselves() -> None:
    """Two ordered dates, and a lookup entity named by a categorical: both look fine in YAML."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "two INDEPENDENT date fields whose order matters" in prompt
    assert "order_date + days(delivery_days)" in prompt
    assert "staggering the two ranges does not fix it" in prompt
    assert "do NOT promote it to its own" in prompt
    assert "with replacement" in prompt


def test_prompt_resolves_the_title_corner_it_used_to_paint_the_model_into() -> None:
    """No provider makes a book title, and "names are never llm" left only filler."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "INVENTED NAME OF A THING" in prompt
    assert "no Faker provider produces one" in prompt
    # The old blanket ban must not survive alongside the carve-out.
    assert "NAME OF ANY BEING OR PLACE" in prompt


def test_prompt_covers_a_manufactured_thing_not_just_a_work() -> None:
    """A medicine is neither a work nor a being, and that gap re-opened `catch_phrase`.

    An audited draft named medicines with `catch_phrase`, so a Spanish pharmacy dataset
    advised patients on how to take "Synchronized multimedia software".
    """
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "medicine, a product, a dish, a game, a route" in prompt
    assert "never fall back to a filler provider" in prompt


def test_prompt_bans_anchoring_an_attribution_or_a_title_field() -> None:
    """A misplaced anchor does not fail quietly: curation regenerates until the text obeys.

    A drafted schema anchored the inventor's name on a patent `title`, so every title was
    regenerated until it read "... and Method for Bobby Smith".
    """
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "the inventor of a patent" in prompt
    assert "ATTRIBUTED" in prompt
    assert "field that is itself a NAME OR TITLE" in prompt


def test_prompt_tells_the_model_to_omit_the_locale_for_english() -> None:
    """It was declaring `locale: en_US` on some English schemas and not others."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)

    assert "Omit `locale` entirely for an English-language dataset" in provider.prompts[0]


def test_prompt_requires_the_context_to_carry_the_facts_the_prompt_narrates() -> None:
    """A fact the text must state but the context omits is a fact the model invents."""
    provider = _StubProvider(_VALID_SCHEMA)
    _run(provider)
    prompt = provider.prompts[0]

    assert "must carry EVERY fact its prompt asks the text to state" in prompt
    assert "the date it happened on belongs" in prompt


# ---------------------------------------------------------------------------
# Failure modes that are not draft failures
# ---------------------------------------------------------------------------


def test_provider_exception_propagates_rather_than_being_swallowed() -> None:
    class _Boom:
        async def generate(self, prompt: str, *, model: str, **kwargs: Any) -> str:
            raise RuntimeError("provider is down")

    with pytest.raises(RuntimeError, match="provider is down"):
        asyncio.run(draft_schema("a dataset of books", _config(), provider=_Boom()))


def test_blank_description_is_rejected() -> None:
    with pytest.raises(ValueError, match="description is required"):
        asyncio.run(draft_schema("   ", _config(), provider=_StubProvider(_VALID_SCHEMA)))


def test_a_derivation_nobody_registered_is_an_error_in_a_draft() -> None:
    derived = "      total: {generation_type: rule, rule: derived, from: [title]}\n"
    stub = _StubProvider(_VALID_SCHEMA + derived, _VALID_SCHEMA)

    result = asyncio.run(draft_schema("books", _config(), provider=stub))

    assert result.valid and result.attempts_used == 2
    assert "entity 'book', field 'total'" in stub.prompts[1]


def test_prompt_names_every_formula_function() -> None:
    sentence = build_prompt("orders").split("only the functions ")[1].split(".")[0]
    assert set(sentence.replace(" and ", ", ").split(", ")) == set(FUNCTIONS)
