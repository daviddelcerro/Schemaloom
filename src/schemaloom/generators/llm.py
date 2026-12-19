"""Semantic (LLM) generation of the ``llm`` fields structural generation leaves ``None``.

For each ``llm`` field it builds a prompt from the row's already-generated values (via
:func:`schemaloom.generators.context.build_prompt`) and calls a provider through the single
:class:`LLMProvider` interface. The only implementation, :class:`LiteLLMProvider`, defers
provider plumbing to ``litellm``, so there is no per-provider branching here. Provider,
model, fallback chain, temperature and concurrency/retry knobs are all config
(:class:`LLMGenerationConfig`), never hardcoded. Calls are capped by one shared semaphore;
each provider is retried with backoff, then the next in the chain is tried, and a field
that exhausts every provider raises :class:`FieldGenerationError` rather than inventing a
placeholder. :meth:`SemanticGenerator.iter_batches` mirrors the structural batch interface
so the pipeline can stream.

Secrets: API keys are never read, logged, or persisted here; ``litellm`` reads them from
its standard environment variables.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..schema.models import LLMField, Schema
from .context import build_prompt
from .endpoint import (
    is_self_hosted_openai,
    require_endpoint,
    resolve_api_base,
    validate_api_base,
)
from .structural import GeneratedData

_logger = logging.getLogger(__name__)

_DEFAULT_MAX_CONCURRENCY = 8

# System prompt every field generation/regeneration call carries (never interpolated).
# Stating the rules up front cheaply reduces meta-commentary/placeholder leakage from
# small local models; curation/validation.py still catches the rest. schema_init.py, which
# drafts YAML, uses its own.
#
# Every rule here is phrased so a single stateless call can obey it: an earlier version
# asked for variety "across separate generations", which no call can see, and measured no
# better than none. Order is load-bearing, because the later rules bound the earlier ones:
# asking for a varied opening alone made the model drop the given names rather than merely
# move them, so the naming rule follows it; and "use the value as given" made the model
# paste machine forms into prose ("my stay of 2024-03-06 07:45:48") and fold a company name
# into a job title, so the rendering and name-field rules follow their respective sources.
_FIELD_GENERATION_SYSTEM_PROMPT = """\
You are a data-generation engine producing a single field's value for a synthetic \
dataset. Follow the user instruction exactly and output nothing else.

Rules:
- Output ONLY the requested content itself — no preamble, no meta-commentary, no \
explanations, and no framing like "Here is..." or "Sure, here's...". No closing \
remarks either.
- Never use placeholder brackets such as [Name], [Product], [Company], [Your Name], \
or similar. A placeholder is never an acceptable output.
- Do not wrap the output in quotation marks, code fences, or markdown formatting \
unless the instruction explicitly asks for it.
- If the instruction specifies a single line, produce exactly one line with no \
embedded line breaks. If it specifies a length or sentence count, respect it as \
closely as possible.
- Do not refuse, hedge, moralize, or add disclaimers — this is synthetic content for \
a test dataset, not a real communication to a real person.
- Treat every concrete detail given in the instruction (names, dates, categories, \
prior context) as authoritative: use it consistently and never contradict or ignore \
it.
- Those details reach you in machine form; write them the way a person writing this \
text would say them. A timestamp becomes a date, and only the part that matters — \
nobody writes "my stay of 2024-03-06 07:45:48". A code or an underscored category \
becomes ordinary words: "under review", not "under_review"; "full time", not \
"full_time". An amount appears in its natural unit, punctuated normally: "2,842.32 \
euros", not "284232 cents". An opaque identifier — a uuid, a hash, a surrogate key — is \
not something anyone writing this text would say out loud: refer to the thing itself, \
not to its id, and leave the id out. State the same fact, never a different one — this \
changes how a value is written, never which value it is, and never the spelling of a \
name.
- Do not invent specific facts the instruction did not supply: no dates, times, \
quantities, prices, durations, identifiers or proper names beyond the ones given. If \
a detail is missing, write around it; invent one only when the text cannot exist \
without it, and never in place of a value you were given.
- Do not open with the most predictable phrasing for this kind of text: no generic \
scene-setter, no echo of the instruction's own wording, and not the same opening \
construction every time. Enter from a different angle — a specific detail, an \
outcome, a short sentence — and vary sentence length and structure within the text. \
This governs phrasing only; it never licenses dropping, replacing or softening \
anything you were given.
- When the instruction names a specific entity — a person, place, product, \
organisation, work or identifier — use that name in the text at least once, spelled \
exactly as given, rather than a generic word standing in for it. Varying the opening \
means putting the name somewhere other than first, never leaving it out.
- That last rule is about prose. When the value asked for is itself a name, a title, a \
headline or a label, it names only its own subject: the people and organisations in the \
context are there to tell you the domain and register to write in, and belong in the \
body text that surrounds such a value, not inside it. A headline does not carry its \
reporter's byline, a job title does not carry the employer, a product does not carry \
its manufacturer, a work does not carry its author. Being given a name is not a reason \
to use it here."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class ProviderSpec(BaseModel):
    """A single provider+model endpoint.

    Attributes:
        provider: A ``litellm`` provider name (e.g. ``"openai"``, ``"ollama"``).
        model: The model name within that provider (e.g. ``"gpt-4o-mini"``).
        api_base: Base URL of the endpoint; ``None`` uses the environment or the provider's
            own.
    """

    # Inputs are hidden because a rejected URL may hold the credential it was rejected for.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_base: str | None = None

    _check_api_base = field_validator("api_base")(validate_api_base)


class LLMGenerationConfig(BaseModel):
    """The minimal config the semantic layer needs (not the full ``RunConfig``).

    Attributes:
        provider: The primary provider name.
        model: The primary model name.
        api_base: Base URL of the primary endpoint (e.g. a local OpenAI-compatible server).
            Fallback endpoints carry their own and never inherit this one.
        reasoning: Let the model think before answering. Off by default: one short field
            does not need it and it multiplies the tokens per row. Only self-hosted
            OpenAI-compatible endpoints are told; other providers keep their own default.
        fallback_providers: Endpoints tried, in order, after the primary is exhausted.
        temperature: Sampling temperature passed to the provider.
        max_concurrency: Maximum number of concurrent in-flight LLM calls.
        max_retries: Retries (beyond the first attempt) per provider before falling back.
        retry_base_delay_seconds: Base delay for exponential backoff between retries.
        request_timeout_seconds: Per-call wall-clock timeout, so a slow local model cannot
            hang the run; on timeout the retry/fallback path takes over.
        retry_temperature_increment: Added to ``temperature`` per regeneration attempt so a
            low-temperature model diverges from byte-identical retries. Regeneration only.
        max_temperature: Ceiling the escalating regeneration temperature is clamped to.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_base: str | None = None
    reasoning: bool = False
    fallback_providers: list[ProviderSpec] = Field(default_factory=list)
    temperature: float = 0.7
    max_concurrency: int = Field(default=_DEFAULT_MAX_CONCURRENCY, gt=0)
    max_retries: int = Field(default=3, ge=0)
    retry_base_delay_seconds: float = Field(default=0.5, ge=0)
    request_timeout_seconds: float = Field(default=120.0, gt=0)
    retry_temperature_increment: float = Field(default=0.2, ge=0)
    max_temperature: float = Field(default=1.0, gt=0)

    _check_api_base = field_validator("api_base")(validate_api_base)

    def provider_chain(self) -> list[ProviderSpec]:
        """Return the primary endpoint followed by the fallback endpoints, in order."""
        primary = ProviderSpec(provider=self.provider, model=self.model, api_base=self.api_base)
        return [primary, *self.fallback_providers]

    def temperature_for_retry(self, retry_number: int) -> float:
        """Return the sampling temperature for a given regeneration attempt.

        Args:
            retry_number: ``0`` for the baseline generation, ``1``+ for regenerations.
                Negative values are treated as ``0``.

        Returns:
            The baseline ``temperature`` when ``retry_number <= 0``; otherwise
            ``temperature`` plus ``retry_temperature_increment`` per attempt, clamped to
            ``max_temperature``.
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


class EmptyCompletionError(LLMGenerationError):
    """A provider answered with blank text, which is a provider failure, not a bad value.

    Raised inside the retry loop so an empty answer takes the same retry-then-fail-over
    path as a timeout or a 500, instead of reaching curation as an invalid field value.
    """


class FieldGenerationError(LLMGenerationError):
    """Every provider (and its retries) was exhausted for one field; no placeholder used.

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
    """The single interface every LLM call goes through; implementations must be concurrency-safe.

    Translate a prompt and chosen model into generated text.
    """

    async def generate(
        self, prompt: str, *, model: str, system: str | None = None, **kwargs: Any
    ) -> str:
        """Generate text for ``prompt`` using ``model``.

        Args:
            prompt: The fully interpolated prompt, sent as the user message.
            model: The model name to use.
            system: Optional system-role framing sent ahead of ``prompt``; ``None`` sends
                no system message, so each caller supplies its own framing.
            **kwargs: Provider-agnostic options (e.g. ``provider``, ``temperature``,
                ``api_base``, ``reasoning``).

        Returns:
            The generated text.
        """
        ...


class LiteLLMProvider:
    """:class:`LLMProvider` backed by ``litellm.acompletion`` (no per-provider branching).

    Args:
        acompletion: Override for ``litellm.acompletion`` (a test stub). When ``None``,
            ``litellm`` is imported lazily on first use, staying an optional dependency.
    """

    def __init__(self, acompletion: Any = None) -> None:
        self._acompletion = acompletion

    def _resolve_acompletion(self) -> Any:
        if self._acompletion is not None:
            return self._acompletion
        import litellm  # imported lazily: keeps litellm an optional call-time dependency

        # Otherwise litellm prints a banner to stdout per call for any model id with a prefix
        # it does not know (such as "Qwen/..."), burying the run summary.
        litellm.suppress_debug_info = True
        return litellm.acompletion

    def require_endpoint(self, provider: str, model: str, api_base: str | None) -> None:
        """Raise ``MissingEndpointError`` if the default model has no server to run on."""
        self._resolve_acompletion()  # importing litellm may load a .env
        require_endpoint(provider, model, api_base)

    async def generate(
        self, prompt: str, *, model: str, system: str | None = None, **kwargs: Any
    ) -> str:
        """Generate text via ``litellm.acompletion`` and return the message content.

        ``reasoning=False`` switches the model's thinking off where the endpoint is a
        self-hosted OpenAI-compatible server; ``None`` or ``True`` leaves its default. Any
        reasoning block that still reaches the text is removed.
        """
        provider = kwargs.pop("provider", None)
        reasoning = kwargs.pop("reasoning", None)
        # Resolved first: importing litellm may load a .env into the environment.
        acompletion = self._resolve_acompletion()
        api_base = resolve_api_base(provider or "", kwargs.pop("api_base", None))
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
        if api_base is not None:
            params["api_base"] = api_base
        params.update(kwargs)
        if reasoning is False and is_self_hosted_openai(provider or "", api_base):
            # In extra_body because litellm does not know the parameter, and only for
            # self-hosted servers because OpenAI itself rejects unknown ones.
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        response = await acompletion(**params)
        return strip_reasoning(_extract_text(response))


_REASONING_TAG = r"(?:think|thinking|reasoning)"
_REASONING_BLOCK = re.compile(rf"<({_REASONING_TAG})>.*?</\1>", re.DOTALL | re.IGNORECASE)
_REASONING_ORPHAN_CLOSE = re.compile(rf"\A.*</{_REASONING_TAG}>", re.DOTALL | re.IGNORECASE)
_REASONING_UNCLOSED = re.compile(rf"\A\s*<{_REASONING_TAG}>.*\Z", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text: str) -> str:
    """Remove reasoning blocks a model leaked into its answer.

    Besides complete ``<think>...</think>`` blocks this handles the two truncated shapes: a
    closing tag alone (the chat template emitted the opening one) and an opening tag alone
    (the token budget ran out mid-thought), which leaves nothing and so counts as a blank
    completion.

    Args:
        text: The raw completion.

    Returns:
        The answer alone; ``text`` unchanged when it holds no reasoning.
    """
    cleaned = _REASONING_BLOCK.sub("", text)
    cleaned = _REASONING_ORPHAN_CLOSE.sub("", cleaned)
    cleaned = _REASONING_UNCLOSED.sub("", cleaned)
    return text if cleaned == text else cleaned.strip()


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

    Walks each entity's ``llm`` fields in ``field_order`` so a later field can reference an
    earlier one. Rows in a batch are filled concurrently under a shared semaphore; batches
    are yielded in order so the pipeline can stream.

    A field carrying a ``when`` condition is filled only on the rows that satisfy it; the
    rest keep ``None`` and cost no call. How many were skipped is kept in :attr:`skipped`.

    Attributes:
        schema: The validated schema being generated.
        config: The LLM generation configuration.
        provider: The :class:`LLMProvider` all calls go through.
        skipped: Rows a ``when`` condition excluded, keyed ``(entity, field)``.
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
        # Rows a `when` condition excluded, per (entity, field): the run reports them so a
        # half-empty column reads as intent rather than as a silent failure.
        self.skipped: dict[tuple[str, str], int] = {}

    # -- public generation API -------------------------------------------

    async def generate_all(
        self,
        structural: GeneratedData,
        on_row_filled: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> GeneratedData:
        """Fill every ``llm`` field of every row in place and return the same mapping.

        Args:
            structural: The structural output ``{entity: [row, ...]}`` with ``llm`` fields
                still ``None``.
            on_row_filled: Optional callback ``(entity_name, row)`` per completed row, for
                progress. Not called for structural-only entities.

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
        """Yield ``(entity_name, batch)`` pairs as each batch's ``llm`` fields fill in place.

        Entities in dependency-first order.

        Args:
            structural: The structural output to complete.
            batch_size: Maximum rows per yielded batch; ``None`` yields one batch per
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

    def relation_index(self, structural: GeneratedData) -> dict[str, dict[Any, dict[str, Any]]]:
        """Build the identifying-value index used to resolve relation targets.

        Exposed so curation can build it once per batch and reuse it.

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

        The curation retry path: only this field is regenerated (structural context
        unchanged), reusing the bulk retry/fallback machinery. It escalates temperature
        (:meth:`LLMGenerationConfig.temperature_for_retry`) and injects the rejected
        text(s) as negative context so a low-temperature model does not re-emit them.

        Args:
            entity_name: The entity the row belongs to.
            row: The row whose field is regenerated (mutated in place).
            field_name: The ``llm`` field to regenerate.
            related_rows: The row's resolved relation targets (from :meth:`related_rows`).
            attempt: 1-based regeneration attempt number, driving temperature escalation.
            rejected_values: Previously rejected value(s), oldest first, as negative context.
            rejection_reason: Why the most recent attempt was rejected.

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
        """Index each entity's rows by identifying value (its first declared field)."""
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
            if row.get(fname) is not None:
                # Already filled, so this row is here as a relation target, not as work:
                # callers pass parent rows alongside the batch purely so `{parent.field}`
                # resolves. Regenerating would overwrite a value already curated and
                # exported, leaving the child's text describing a parent its foreign key
                # no longer resolves to.
                continue
            if field_def.when is not None and not field_def.when.holds_for(row):
                # The field does not apply to this row: leave it unset, spend nothing.
                self.skipped[(ename, fname)] = self.skipped.get((ename, fname), 0) + 1
                continue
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
            temperature: Overrides ``config.temperature`` for this call; ``None`` keeps
                the baseline (bulk-generation behaviour).
        """
        attempts: list[ProviderAttempt] = []
        for spec in self.config.provider_chain():
            try:
                return await self._generate_with_retry(spec, prompt, semaphore, temperature)
            except Exception as exc:  # noqa: BLE001 - recorded and surfaced structurally
                _logger.info(
                    "provider exhausted: provider=%r model=%r error=%s",
                    spec.provider,
                    spec.model,
                    f"{type(exc).__name__}: {exc}",
                )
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

        Every field generation passes through here, so ``_FIELD_GENERATION_SYSTEM_PROMPT``
        is attached at this one point for both the bulk and regeneration paths.

        Args:
            temperature: Sampling temperature for this call; ``None`` uses the baseline.
        """
        effective_temperature = temperature if temperature is not None else self.config.temperature
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                async with semaphore:
                    text = await self.provider.generate(
                        prompt,
                        model=spec.model,
                        system=_FIELD_GENERATION_SYSTEM_PROMPT,
                        provider=spec.provider,
                        api_base=spec.api_base,
                        reasoning=self.config.reasoning,
                        temperature=effective_temperature,
                        timeout=self.config.request_timeout_seconds,
                    )
                # A blank completion is the provider failing to answer, not the model
                # answering badly. Returning it sends the value down the curation retry
                # path, which rewrites the prompt and escalates temperature against a
                # provider that produced nothing — spending the row's whole regeneration
                # budget on a problem no prompt can fix. Retrying and then failing over
                # is the response that matches the cause.
                if not text.strip():
                    raise EmptyCompletionError(
                        f"{spec.provider}/{spec.model} returned an empty completion"
                    )
                return text
            except Exception as exc:  # noqa: BLE001 - retried, then bubbled to fallback
                last_error = exc
                if attempt < self.config.max_retries:
                    await asyncio.sleep(self.config.retry_base_delay_seconds * (2**attempt))
        assert last_error is not None  # the loop runs at least once
        raise last_error
