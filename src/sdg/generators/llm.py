"""Semantic (LLM) generation of the ``llm`` fields structural generation leaves blank.

Structural generation runs first and fills every ``faker``/``rule`` field, leaving
each ``llm`` field as ``None``. This module fills those blanks: for each ``llm``
field it builds a prompt from the row's already-generated values (via
:func:`sdg.generators.context.build_prompt`) and calls a provider through the single
:class:`LLMProvider` interface.

Design summary
--------------
- **One provider interface.** All calls go through :class:`LLMProvider`. The only
  implementation, :class:`LiteLLMProvider`, delegates to ``litellm`` so provider
  plumbing (OpenAI, Anthropic, Gemini, Ollama, ...) stays a configuration concern;
  there is no per-provider branching in this module.
- **Config-driven provider/model, never hardcoded.** :class:`LLMGenerationConfig`
  carries the primary provider+model, an ordered fallback list, temperature, and the
  concurrency/retry knobs.
- **Bounded concurrency.** A single :class:`asyncio.Semaphore` (``max_concurrency``)
  caps the number of in-flight LLM calls across the whole run.
- **Retry then fall back.** Each provider is retried with exponential backoff up to
  ``max_retries`` times; when a provider is exhausted the next provider in the chain
  is tried. When every provider is exhausted for a field, generation does *not*
  invent a placeholder — it raises :class:`FieldGenerationError` carrying a
  structured :class:`GenerationFailure` the caller can act on.
- **Streaming batches.** :meth:`SemanticGenerator.iter_batches` mirrors the
  structural generator's batch interface (as an async iterator) so the pipeline can
  run structural batch -> semantic fill -> curation, batch by batch.

Secrets: API keys are never read, logged, or persisted here. ``litellm`` reads them
from its standard environment variables; nothing in this module touches them.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from ..schema.models import LLMField, Schema
from .context import build_prompt
from .structural import GeneratedData

_DEFAULT_MAX_CONCURRENCY = 8

# The system prompt every *field* generation and regeneration call carries. It is
# deliberately not in context.py: that module interpolates a field's own template,
# whereas this is framing for the provider call itself and is never interpolated.
# Small local models leak meta-commentary ("Sure, here's...") and placeholder brackets
# ("[Product Name]") often enough that catching them in curation costs a regeneration
# attempt every time; stating the rules up front is the cheaper half of the fix. The
# detection in curation/validation.py stays — this reduces the rate, it does not
# guarantee zero. Not passed by schema_init.py, which drafts YAML and needs its own.
_FIELD_GENERATION_SYSTEM_PROMPT = """\
You are a data-generation engine producing a single field's value for a synthetic \
dataset. Follow the user instruction exactly and output nothing else.

Rules:
- Output ONLY the requested content itself — no preamble, no meta-commentary, no \
explanations, and no framing like "Here is..." or "Sure, here's...". No closing \
remarks either.
- Never use placeholder brackets such as [Name], [Product], [Company], [Your Name], \
or similar — invent concrete, specific, plausible values consistent with the given \
context every time. A placeholder is never an acceptable output.
- Do not wrap the output in quotation marks, code fences, or markdown formatting \
unless the instruction explicitly asks for it.
- If the instruction specifies a single line, produce exactly one line with no \
embedded line breaks. If it specifies a length or sentence count, respect it as \
closely as possible.
- Do not refuse, hedge, moralize, or add disclaimers — this is synthetic content for \
a test dataset, not a real communication to a real person.
- Vary word choice, sentence structure, and tone across separate generations so \
repeated calls do not converge on near-identical phrasing.
- Treat every concrete detail given in the instruction (names, dates, categories, \
prior context) as authoritative; use it consistently and never contradict or ignore \
it."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class ProviderSpec(BaseModel):
    """A single provider+model endpoint.

    Attributes:
        provider: A ``litellm`` provider name (e.g. ``"openai"``, ``"anthropic"``,
            ``"gemini"``, ``"ollama"``). Passed to ``litellm`` as the provider; never
            hardcoded in code.
        model: The model name within that provider (e.g. ``"gpt-4o-mini"``).
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)


class LLMGenerationConfig(BaseModel):
    """The minimal config the semantic layer needs.

    This is intentionally *not* the full ``RunConfig``: it carries only what LLM
    generation requires. The pipeline layer composes it into the wider run config.

    Attributes:
        provider: The primary provider name.
        model: The primary model name.
        fallback_providers: Ordered provider+model endpoints tried, in order, only
            after the primary is exhausted. Empty means no fallback.
        temperature: Sampling temperature passed to the provider. LLM output is not
            deterministic; this exposes the knob rather than pretending otherwise.
        max_concurrency: Maximum number of concurrent in-flight LLM calls.
        max_retries: Maximum retries (beyond the first attempt) per provider before
            falling back to the next provider.
        retry_base_delay_seconds: Base delay for exponential backoff between retries.
        request_timeout_seconds: Per-call wall-clock timeout passed to the provider. A
            local reasoning model (e.g. Qwen3 in thinking mode) can otherwise hang a
            single call for minutes with no upper bound; on timeout the call fails and
            the normal retry/fallback path takes over instead of stalling the run.
        retry_temperature_increment: Amount added to ``temperature`` for each curation
            regeneration attempt of a rejected field. A low-temperature local model can
            otherwise emit byte-identical text on every retry and burn the whole retry
            budget; nudging temperature upward per attempt widens the sampling so a
            genuinely different candidate can appear. Applies only to regeneration — the
            first (baseline) generation always uses ``temperature`` unchanged.
        max_temperature: Upper bound the escalating regeneration temperature is clamped
            to, so later attempts do not run away into incoherent output.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    fallback_providers: list[ProviderSpec] = Field(default_factory=list)
    temperature: float = 0.7
    max_concurrency: int = Field(default=_DEFAULT_MAX_CONCURRENCY, gt=0)
    max_retries: int = Field(default=3, ge=0)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0)
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    retry_temperature_increment: float = Field(default=0.2, ge=0)
    max_temperature: float = Field(default=1.0, gt=0)

    def provider_chain(self) -> list[ProviderSpec]:
        """Return the primary endpoint followed by the fallback endpoints, in order."""
        return [ProviderSpec(provider=self.provider, model=self.model), *self.fallback_providers]

    def temperature_for_retry(self, retry_number: int) -> float:
        """Return the sampling temperature to use for a given regeneration attempt.

        Args:
            retry_number: ``0`` for the baseline (first) generation, ``1`` for the first
                regeneration, ``2`` for the second, and so on. Negative values are
                treated as ``0``.

        Returns:
            The baseline ``temperature`` when ``retry_number <= 0``; otherwise
            ``temperature`` plus ``retry_temperature_increment`` per attempt, clamped to
            ``max_temperature`` so escalation cannot exceed the configured ceiling.
        """
        if retry_number <= 0:
            return self.temperature
        escalated = self.temperature + self.retry_temperature_increment * retry_number
        return min(escalated, self.max_temperature)


# ---------------------------------------------------------------------------
# Structured failure model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderAttempt:
    """One exhausted provider and the last error it produced."""

    provider: str
    model: str
    error: str


@dataclass(frozen=True)
class GenerationFailure:
    """A single ``llm`` field that could not be generated by any provider.

    Attributes:
        entity: The entity the failing row belongs to.
        row_index: The row's index within its entity.
        field: The failing ``llm`` field name.
        attempts: One entry per provider tried, each with its final error message.
    """

    entity: str
    row_index: int
    field: str
    attempts: list[ProviderAttempt] = field(default_factory=list)


class LLMGenerationError(RuntimeError):
    """Base class for semantic-generation failures."""


class FieldGenerationError(LLMGenerationError):
    """Every provider (and its retries) was exhausted for one field.

    No placeholder is substituted; the caller receives this structured failure and
    decides what to do (regenerate, drop, abort the run, ...).

    Attributes:
        failure: The structured description of what was tried and how it failed.
    """

    def __init__(self, failure: GenerationFailure) -> None:
        self.failure = failure
        attempts = "; ".join(f"{a.provider}/{a.model}: {a.error}" for a in failure.attempts)
        super().__init__(
            f"entity {failure.entity!r}, row {failure.row_index}, field "
            f"{failure.field!r}: all providers exhausted [{attempts}]"
        )


# ---------------------------------------------------------------------------
# Provider interface + litellm implementation
# ---------------------------------------------------------------------------


@runtime_checkable
class LLMProvider(Protocol):
    """The single interface every LLM call in the project goes through.

    Implementations translate a prompt and a chosen model into generated text. They
    must be safe to call concurrently.
    """

    async def generate(
        self, prompt: str, *, model: str, system: str | None = None, **kwargs: Any
    ) -> str:
        """Generate text for ``prompt`` using ``model``.

        Args:
            prompt: The fully interpolated prompt, sent as the user message.
            model: The model name to use.
            system: Optional system-role framing sent ahead of ``prompt``. ``None``
                sends no system message, keeping the interface generic: each caller
                supplies the framing its own task needs (field generation and schema
                drafting want different ones).
            **kwargs: Provider-agnostic options (e.g. ``provider``, ``temperature``).

        Returns:
            The generated text.
        """
        ...


class LiteLLMProvider:
    """:class:`LLMProvider` backed by ``litellm.acompletion``.

    ``litellm`` handles all provider-specific transport, so this class contains no
    per-provider branching. The provider is passed through as ``custom_llm_provider``
    so ``litellm`` routes to the configured backend.

    Args:
        acompletion: An override for ``litellm.acompletion``, used to inject a stub in
            tests. When ``None``, ``litellm`` is imported lazily on first use so that
            importing this module never requires ``litellm`` to be installed.
    """

    def __init__(self, acompletion: Any = None) -> None:
        self._acompletion = acompletion

    def _resolve_acompletion(self) -> Any:
        if self._acompletion is not None:
            return self._acompletion
        import litellm  # imported lazily: keeps litellm an optional call-time dependency

        # ponytail: temporary — surface the real provider error; remove once diagnosed
        litellm._turn_on_debug()
        return litellm.acompletion

    async def generate(
        self, prompt: str, *, model: str, system: str | None = None, **kwargs: Any
    ) -> str:
        """Generate text via ``litellm.acompletion`` and return the message content."""
        provider = kwargs.pop("provider", None)
        messages: list[dict[str, str]] = []
        if system is not None:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        params: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if provider is not None:
            params["custom_llm_provider"] = provider
        params.update(kwargs)
        response = await self._resolve_acompletion()(**params)
        return _extract_text(response)


def _extract_text(response: Any) -> str:
    """Pull the assistant message text out of a litellm/OpenAI-shaped response."""
    choices = response["choices"] if isinstance(response, dict) else response.choices
    first = choices[0]
    message = first["message"] if isinstance(first, dict) else first.message
    content = message["content"] if isinstance(message, dict) else message.content
    if content is None:
        raise LLMGenerationError("provider returned an empty message with no content")
    return content


# ---------------------------------------------------------------------------
# Semantic generator
# ---------------------------------------------------------------------------


class SemanticGenerator:
    """Fills the ``llm`` fields of structurally generated rows.

    For each entity in :meth:`~sdg.schema.models.Schema.entity_order`, the generator
    walks that entity's ``llm`` fields in :meth:`~sdg.schema.models.Schema.field_order`
    so a later ``llm`` field's prompt can reference an earlier ``llm`` field's value.
    Rows within a batch are filled concurrently under a shared semaphore; batches are
    yielded in order so the pipeline can stream.

    Attributes:
        schema: The validated schema being generated.
        config: The LLM generation configuration.
        provider: The :class:`LLMProvider` all calls go through.
    """

    def __init__(
        self,
        schema: Schema,
        config: LLMGenerationConfig,
        provider: LLMProvider | None = None,
    ) -> None:
        """Build a semantic generator.

        Args:
            schema: A validated schema (consumed, never re-validated).
            config: LLM provider/model, fallback chain, concurrency and retry knobs.
            provider: The provider to call. Defaults to :class:`LiteLLMProvider`.
        """
        self.schema = schema
        self.config = config
        self.provider = provider if provider is not None else LiteLLMProvider()

    # -- public generation API -------------------------------------------

    async def generate_all(
        self,
        structural: GeneratedData,
        on_row_filled: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> GeneratedData:
        """Fill every ``llm`` field of every row and return the completed data.

        Rows are filled in place, so the returned mapping holds the same row objects
        that were passed in (row identity is preserved).

        Args:
            structural: The structural output ``{entity: [row, ...]}`` with ``llm``
                fields still ``None``.
            on_row_filled: Optional callback invoked with ``(entity_name, row)`` each time
                a row's ``llm`` fields finish, so a caller can report generation progress
                as it happens rather than only per batch. Not called for structural-only
                entities (they have no ``llm`` fields to fill).

        Returns:
            The same mapping with every ``llm`` field filled.

        Raises:
            FieldGenerationError: If any field exhausts all providers and retries.
        """
        async for _ in self.iter_batches(structural, batch_size=None, on_row_filled=on_row_filled):
            pass
        return structural

    async def iter_batches(
        self,
        structural: GeneratedData,
        batch_size: int | None = None,
        on_row_filled: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> AsyncIterator[tuple[str, list[dict[str, Any]]]]:
        """Yield ``(entity_name, batch)`` pairs as each batch's ``llm`` fields fill.

        Entities are yielded in dependency-first order (matching the structural
        generator). Rows are filled in place; each yielded batch holds the same row
        objects present in ``structural``.

        Args:
            structural: The structural output to complete.
            batch_size: Maximum rows per yielded batch. ``None`` yields one batch per
                entity. Must be positive when provided.

        Yields:
            Tuples of the entity name and the just-completed batch of rows.

        Raises:
            ValueError: If ``batch_size`` is not positive.
            FieldGenerationError: If a field exhausts all providers and retries.
        """
        if batch_size is not None and batch_size <= 0:
            raise ValueError(f"batch_size must be positive (got {batch_size})")

        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        indexes = self._build_indexes(structural)

        for ename in self.schema.entity_order():
            rows = structural.get(ename, [])
            entity = self.schema.entities[ename]
            llm_fields = [
                fname
                for fname in self.schema.field_order(ename)
                if isinstance(entity.fields[fname], LLMField)
            ]
            chunk = batch_size if batch_size is not None else max(len(rows), 1)
            for start in range(0, len(rows), chunk):
                batch = rows[start : start + chunk]
                if llm_fields:
                    await asyncio.gather(
                        *(
                            self._fill_row(
                                ename,
                                start + offset,
                                row,
                                llm_fields,
                                indexes,
                                semaphore,
                                on_row_filled,
                            )
                            for offset, row in enumerate(batch)
                        )
                    )
                yield ename, batch

    # -- single-field regeneration (curation retry path) -----------------

    def relation_index(
        self, structural: GeneratedData
    ) -> dict[str, dict[Any, dict[str, Any]]]:
        """Build the identifying-value index used to resolve relation targets.

        Exposed so curation can build the index once per batch and reuse it across
        per-field regeneration and consistency checks.

        Args:
            structural: The structural view to index (entities to their rows).

        Returns:
            Per-entity maps from a row's identifying value to the row itself.
        """
        return self._build_indexes(structural)

    def related_rows(
        self,
        entity_name: str,
        row: dict[str, Any],
        index: dict[str, dict[Any, dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        """Resolve, per relation, the target row ``row`` points at, using ``index``."""
        return self._related_rows(entity_name, row, index)

    async def regenerate_field(
        self,
        entity_name: str,
        row: dict[str, Any],
        field_name: str,
        related_rows: dict[str, dict[str, Any]],
        *,
        attempt: int = 1,
        rejected_values: Sequence[str] = (),
        rejection_reason: str | None = None,
    ) -> str:
        """Regenerate a single ``llm`` field of one row in place and return its value.

        This is the curation retry path: when a field's value is rejected, only that
        field is regenerated (its structural context is unchanged), reusing the same
        provider retry/fallback machinery as bulk generation. The row is mutated in
        place, mirroring :meth:`generate_all`.

        Because this method is only ever the *regeneration* of an already-rejected value,
        it escalates sampling temperature (:meth:`LLMGenerationConfig.temperature_for_retry`)
        and injects the actual rejected text(s) as negative context. Both counter a
        low-temperature model that would otherwise re-emit byte-identical output every
        attempt and burn the whole retry budget. This is deliberately independent of
        *which* curation gate rejected the value — the model is simply shown what already
        failed and asked for something meaningfully different.

        Args:
            entity_name: The entity the row belongs to.
            row: The row whose field is regenerated (mutated in place).
            field_name: The ``llm`` field to regenerate.
            related_rows: The row's resolved relation targets (from
                :meth:`related_rows`), used to build the prompt.
            attempt: The 1-based regeneration attempt number (``1`` for the first
                regeneration). Drives how far the temperature is escalated.
            rejected_values: The field's previously rejected value(s), oldest first,
                appended to the prompt as negative context so the model can avoid them.
            rejection_reason: The reason the most recent attempt was rejected, surfaced
                to the model alongside the rejected text(s).

        Returns:
            The freshly generated value (also written to ``row[field_name]``).

        Raises:
            FieldGenerationError: If every provider and retry is exhausted.
        """
        field_def = self.schema.entities[entity_name].fields[field_name]
        assert isinstance(field_def, LLMField)  # curation only regenerates llm fields
        prompt = build_prompt(
            field_def,
            row,
            related_rows,
            rejected_values=rejected_values,
            rejection_reason=rejection_reason,
        )
        temperature = self.config.temperature_for_retry(attempt)
        semaphore = asyncio.Semaphore(self.config.max_concurrency)
        value = await self._generate_field(
            entity_name, 0, field_name, prompt, semaphore, temperature=temperature
        )
        row[field_name] = value
        return value

    # -- internal helpers -------------------------------------------------

    def _build_indexes(self, structural: GeneratedData) -> dict[str, dict[Any, dict[str, Any]]]:
        """Index each entity's rows by identifying value for relation resolution.

        The identifying value is the first declared field of the entity — the same
        convention the structural generator uses to store foreign keys.
        """
        indexes: dict[str, dict[Any, dict[str, Any]]] = {}
        for ename, entity in self.schema.entities.items():
            id_field = next(iter(entity.fields))
            rows = structural.get(ename, [])
            indexes[ename] = {row[id_field]: row for row in rows}
        return indexes

    def _related_rows(
        self,
        ename: str,
        row: dict[str, Any],
        indexes: dict[str, dict[Any, dict[str, Any]]],
    ) -> dict[str, dict[str, Any]]:
        """Resolve, per relation, the target row this row points at via its FK value."""
        related: dict[str, dict[str, Any]] = {}
        for rname, rel in self.schema.entities[ename].relations.items():
            fk_value = row.get(rname)
            target = indexes.get(rel.entity, {}).get(fk_value)
            if target is not None:
                related[rname] = target
        return related

    async def _fill_row(
        self,
        ename: str,
        row_index: int,
        row: dict[str, Any],
        llm_fields: list[str],
        indexes: dict[str, dict[Any, dict[str, Any]]],
        semaphore: asyncio.Semaphore,
        on_row_filled: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        """Fill one row's ``llm`` fields in field order, in place."""
        entity = self.schema.entities[ename]
        related = self._related_rows(ename, row, indexes)
        for fname in llm_fields:
            field_def = entity.fields[fname]
            assert isinstance(field_def, LLMField)  # guaranteed by the caller's filter
            prompt = build_prompt(field_def, row, related)
            row[fname] = await self._generate_field(ename, row_index, fname, prompt, semaphore)
        if on_row_filled is not None:
            on_row_filled(ename, row)

    async def _generate_field(
        self,
        ename: str,
        row_index: int,
        fname: str,
        prompt: str,
        semaphore: asyncio.Semaphore,
        temperature: float | None = None,
    ) -> str:
        """Generate one field, retrying each provider then falling back in order.

        Args:
            temperature: Overrides ``config.temperature`` for this call. Used by the
                regeneration path to escalate temperature per retry; ``None`` keeps the
                configured baseline (the bulk-generation behaviour).
        """
        attempts: list[ProviderAttempt] = []
        for spec in self.config.provider_chain():
            try:
                return await self._generate_with_retry(spec, prompt, semaphore, temperature)
            except Exception as exc:  # noqa: BLE001 - recorded and surfaced structurally
                # ponytail: temporary debug print — remove once the provider error is diagnosed
                print(f"[LLM ERROR] {spec.provider}/{spec.model}: {type(exc).__name__}: {exc}")
                attempts.append(
                    ProviderAttempt(provider=spec.provider, model=spec.model, error=str(exc))
                )
        raise FieldGenerationError(
            GenerationFailure(entity=ename, row_index=row_index, field=fname, attempts=attempts)
        )

    async def _generate_with_retry(
        self,
        spec: ProviderSpec,
        prompt: str,
        semaphore: asyncio.Semaphore,
        temperature: float | None = None,
    ) -> str:
        """Call one provider, retrying with exponential backoff up to ``max_retries``.

        Every field generation passes through here — the bulk path via :meth:`_fill_row`
        and the curation retry path via :meth:`regenerate_field` — so attaching
        ``_FIELD_GENERATION_SYSTEM_PROMPT`` at this one point covers both without
        duplicating it at either call site.

        Args:
            temperature: Sampling temperature for this call; ``None`` uses the configured
                baseline. The regeneration path passes an escalated value here.
        """
        effective_temperature = (
            temperature if temperature is not None else self.config.temperature
        )
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                async with semaphore:
                    return await self.provider.generate(
                        prompt,
                        model=spec.model,
                        system=_FIELD_GENERATION_SYSTEM_PROMPT,
                        provider=spec.provider,
                        temperature=effective_temperature,
                        timeout=self.config.request_timeout_seconds,
                    )
            except Exception as exc:  # noqa: BLE001 - retried, then bubbled to fallback
                last_error = exc
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_base_delay_seconds * (2**attempt))
        assert last_error is not None  # the loop runs at least once
        raise last_error
