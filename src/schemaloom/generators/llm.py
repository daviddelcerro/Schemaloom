"""Semantic (LLM) generation of the ``llm`` fields structural generation leaves ``None``.

For each ``llm`` field it builds a prompt from the row's already-generated values (via
:func:`schemaloom.generators.context.build_prompt`) and calls a provider through the single
:class:`LLMProvider` interface. The only implementation, :class:`HTTPProvider`, calls the
providers' HTTP APIs, and nothing outside it branches per provider. Provider, model,
fallback chain, temperature and concurrency/retry knobs are all config
(:class:`LLMGenerationConfig`), never hardcoded. Calls are capped by one shared semaphore;
each provider is retried with backoff, then the next in the chain is tried, and a field
that exhausts every provider raises :class:`FieldGenerationError` rather than inventing a
placeholder. :meth:`SemanticGenerator.iter_batches` mirrors the structural batch interface
so the pipeline can stream.

Secrets: API keys come from the providers' standard environment variables, go into the request
header and nowhere else: not into config, logs, or error messages.
"""

from __future__ import annotations

import asyncio
import logging
import re
import ssl
from collections.abc import AsyncIterator, Callable, Coroutine, Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol, TypeVar, runtime_checkable
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..schema.models import LLMField, Schema
from .context import build_prompt
from .endpoint import (
    DEFAULT_PROVIDER,
    MissingEndpointError,
    is_self_hosted_openai,
    load_env_file,
    provider_info,
    require_endpoint,
    resolve_api_base,
    resolve_api_key,
    validate_api_base,
)
from .structural import GeneratedData

_logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_DEFAULT_MAX_CONCURRENCY = 8

_ANTHROPIC_VERSION = "2026-10-21"
# Required by that API, and it covers the model's thinking as well as the text.
_ANTHROPIC_MAX_TOKENS = 16_000

# Fields in a row that may find every provider down before the run stops. A run makes eight calls
# at a time, so this is three waves of them, each with all its retries: going on past that only
# spends the retries of every remaining row to deliver nothing.
_MAX_CONSECUTIVE_OUTAGES = 20

_MAX_ERROR_LENGTH = 500
# A server may ask for minutes; past this, failing over is better than a stalled run.
_MAX_RETRY_AFTER_SECONDS = 60.0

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
        provider: A provider name (e.g. ``"openai"``, ``"ollama"``).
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


class ProviderRequestError(LLMGenerationError):
    """A request to a provider failed or was answered with an HTTP error.

    Attributes:
        status: The HTTP status, or ``None`` when no answer arrived.
        retry_after_seconds: How long the server asked to wait, if it said so.
    """

    def __init__(
        self, message: str, *, status: int | None = None, retry_after_seconds: float | None = None
    ) -> None:
        self.status = status
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)

    @property
    def is_permanent(self) -> bool:
        """Whether sending the same request again would get the same refusal."""
        return (
            self.status is not None
            and 400 <= self.status < 500
            and self.status not in (408, 409, 425, 429)
        )

    @property
    def is_outage(self) -> bool:
        """Whether any other request would fail too, rather than just this prompt."""
        return self.status == 401 or not self.is_permanent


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


class ProvidersUnavailableError(LLMGenerationError):
    """Too many fields in a row found every provider down, so the run stops.

    The message carries the last field's failure.
    """


# ---------------------------------------------------------------------------
# Provider interface + HTTP implementation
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


class HTTPProvider:
    """:class:`LLMProvider` that calls the providers' HTTP APIs directly.

    OpenAI, Gemini, Ollama and self-hosted servers share the OpenAI chat format; Anthropic
    has its own. Each call makes one request and never retries on its own, so the retry
    count and the timeout mean what the configuration says. The one exception is a model
    that rejects ``temperature``: the request is repeated without it, and later calls to
    that model leave it out.

    ``async with provider:`` keeps connections open between the calls made inside it, which
    must all come from the same event loop. Outside it, each call opens its own.

    Args:
        transport: Override for the HTTP transport (a test stub).
    """

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._no_temperature: set[tuple[str, str]] = set()

    async def __aenter__(self) -> HTTPProvider:
        """Start reusing connections, reading ``.env`` once for every call inside."""
        load_env_file()
        self._client = self._new_client()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        """Close the connections."""
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    def _new_client(self) -> httpx.AsyncClient:
        """Build a client with no timeout of its own: :meth:`_post` limits the whole call."""
        return httpx.AsyncClient(transport=self._transport, verify=_ssl_context(), timeout=None)

    def require_endpoint(self, provider: str, model: str, api_base: str | None) -> None:
        """Raise ``MissingEndpointError`` if a call could not even be attempted.

        That is: the default model has no server, the provider is unknown, or its key is
        not set.
        """
        load_env_file()
        require_endpoint(provider, model, api_base)
        resolve_api_key(provider, resolve_api_base(provider, api_base))

    async def generate(
        self,
        prompt: str,
        *,
        model: str,
        system: str | None = None,
        provider: str = DEFAULT_PROVIDER,
        api_base: str | None = None,
        reasoning: bool | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        """Send one chat request and return the answer's text.

        Args:
            prompt: The user message.
            model: The model name within the provider.
            system: Optional system message.
            provider: A provider name known to :mod:`schemaloom.generators.endpoint`.
            api_base: Base URL; ``None`` uses the environment or the provider's own.
            reasoning: ``False`` switches the model's thinking off where the endpoint is a
                self-hosted OpenAI-compatible server; otherwise its default stays. Any
                reasoning block that still reaches the text is removed.
            temperature: Sampling temperature. Anthropic no longer accepts one, so it is
                never sent there.
            timeout: Seconds allowed for each request, from connecting to the last byte.

        Raises:
            MissingEndpointError: If the provider is unknown or its key is not set.
            ProviderRequestError: If the request fails or is answered with an error.
            LLMGenerationError: If the answer holds no text.
        """
        if self._client is None:
            load_env_file()
        info = provider_info(provider)
        resolved_base = resolve_api_base(provider, api_base)
        key = resolve_api_key(provider, resolved_base)
        base = (resolved_base or info.default_base).rstrip("/")
        messages = [{"role": "user", "content": prompt}]
        body: dict[str, Any] = {"model": model, "messages": messages}
        headers: dict[str, str] = {}

        if provider == "anthropic":
            url = f"{base.removesuffix('/v1')}/v1/messages"
            headers = {"x-api-key": key or "", "anthropic-version": _ANTHROPIC_VERSION}
            body["max_tokens"] = _ANTHROPIC_MAX_TOKENS
            if system is not None:
                body["system"] = system
            return strip_reasoning(_anthropic_text(await self._post(url, headers, body, timeout)))

        if provider == "ollama":  # its variable and its docs name the server without /v1
            base = f"{base.removesuffix('/v1')}/v1"
        url = f"{base}/chat/completions"
        if key is not None:
            headers["authorization"] = f"Bearer {key}"
        if system is not None:
            messages.insert(0, {"role": "system", "content": system})
        if reasoning is False and is_self_hosted_openai(provider, resolved_base):
            # Only for self-hosted servers: OpenAI itself rejects unknown parameters.
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if temperature is not None and (url, model) not in self._no_temperature:
            try:
                answer = await self._post(
                    url, headers, {**body, "temperature": temperature}, timeout
                )
                return strip_reasoning(_openai_text(answer))
            except ProviderRequestError as exc:
                if exc.status not in (400, 422) or "temperature" not in str(exc).lower():
                    raise
            if (url, model) not in self._no_temperature:
                self._no_temperature.add((url, model))
                _logger.warning(
                    "%s/%s does not accept temperature=%s; using the model's own setting",
                    provider,
                    model,
                    temperature,
                )
        return strip_reasoning(_openai_text(await self._post(url, headers, body, timeout)))

    async def _post(
        self, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float | None
    ) -> Any:
        """POST ``body`` and return the decoded JSON, turning any failure into one error type."""
        try:
            # httpx limits each read, not the whole call, so the deadline is enforced here.
            async with asyncio.timeout(timeout):
                if self._client is not None:
                    response = await self._client.post(url, headers=headers, json=body)
                else:
                    async with self._new_client() as client:
                        response = await client.post(url, headers=headers, json=body)
        except TimeoutError:
            raise ProviderRequestError(f"no answer within {timeout:g} seconds") from None
        except httpx.HTTPError as exc:
            raise ProviderRequestError(
                f"could not reach {urlsplit(url).hostname}: {type(exc).__name__}"
            ) from None
        if not response.is_success:
            raise _request_error(response, headers)
        try:
            return response.json()
        except ValueError:
            raise ProviderRequestError("the server's answer is not JSON") from None


@lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    """Return one shared context: building it costs far more than opening a connection."""
    return httpx.create_ssl_context()


def _request_error(response: httpx.Response, headers: dict[str, str]) -> ProviderRequestError:
    """Describe an error answer without ever repeating the key it was sent with."""
    status = response.status_code
    if status in (401, 403):
        # Providers quote part of the rejected key in these, so the text is dropped.
        detail = "the API key was rejected or lacks access to this model"
    else:
        detail = " ".join(response.text.split())
        for value in headers.values():
            secret = value.removeprefix("Bearer ")
            if secret:
                detail = detail.replace(secret, "***")
        detail = detail[:_MAX_ERROR_LENGTH]
    try:
        retry_after = max(0.0, float(response.headers.get("retry-after", "")))
    except ValueError:  # absent, or given as a date
        retry_after = None
    return ProviderRequestError(
        f"HTTP {status}: {detail}", status=status, retry_after_seconds=retry_after
    )


def _openai_text(answer: Any) -> str:
    """Return the message text of an OpenAI-format answer."""
    try:
        content = answer["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise LLMGenerationError("the server's answer is not a chat completion") from None
    if not isinstance(content, str):
        raise LLMGenerationError("provider returned an empty message with no content")
    return content


def _anthropic_text(answer: Any) -> str:
    """Return the text of an Anthropic answer, whose other blocks hold the model's thinking."""
    try:
        blocks = answer["content"]
        text = "".join(block["text"] for block in blocks if block["type"] == "text")
        stop_reason = answer.get("stop_reason")
    except (KeyError, TypeError, AttributeError):
        raise LLMGenerationError("the server's answer is not a message") from None
    if stop_reason in ("refusal", "max_tokens"):
        # Either one can leave half a text behind, which would pass for a whole value.
        raise LLMGenerationError(f"the model stopped early ({stop_reason})")
    return text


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


# ---------------------------------------------------------------------------
# Semantic generator
# ---------------------------------------------------------------------------


async def _gather_or_cancel(coroutines: Iterable[Coroutine[Any, Any, _T]]) -> list[_T]:
    """Run ``coroutines`` together; if one raises, stop the rest before re-raising.

    ``asyncio.gather`` alone leaves the others running, still calling the provider and
    writing to rows the caller has moved on from.
    """
    tasks = [asyncio.ensure_future(coroutine) for coroutine in coroutines]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise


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
            provider: The provider to call. Defaults to :class:`HTTPProvider`.
        """
        self.schema = schema
        self.config = config
        self.provider = provider if provider is not None else HTTPProvider()
        # Rows a `when` condition excluded, per (entity, field): the run reports them so a
        # half-empty column reads as intent rather than as a silent failure.
        self.skipped: dict[tuple[str, str], int] = {}
        self._consecutive_outages = 0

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
                    await _gather_or_cancel(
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
                yield ename, batch

    async def fill_batch(
        self,
        entity_name: str,
        batch: list[dict[str, Any]],
        index: dict[str, dict[Any, dict[str, Any]]],
        *,
        start_index: int = 0,
        on_row_filled: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> list[GenerationFailure]:
        """Fill the ``llm`` fields of one entity's rows in place, reporting failures.

        Unlike :meth:`generate_all`, a field that exhausts every provider does not stop the
        other rows: its row keeps that field and the later ones unset.

        Args:
            entity_name: The entity the rows belong to.
            batch: The rows to fill.
            index: The relation targets by identifying value (see :meth:`relation_index`).
            start_index: Position of ``batch[0]`` within the entity, for the failures.
            on_row_filled: Optional callback ``(entity_name, row)`` per completed row.

        Returns:
            One failure per row that could not be completed, in row order.

        Raises:
            ProvidersUnavailableError: If too many fields in a row find every provider down.
        """
        entity = self.schema.entities[entity_name]
        llm_fields = [
            fname
            for fname in self.schema.field_order(entity_name)
            if isinstance(entity.fields[fname], LLMField)
        ]
        if not llm_fields:
            return []
        semaphore = asyncio.Semaphore(self.config.max_concurrency)

        async def fill(row_index: int, row: dict[str, Any]) -> GenerationFailure | None:
            try:
                await self._fill_row(
                    entity_name, row_index, row, llm_fields, index, semaphore, on_row_filled
                )
            except FieldGenerationError as exc:
                return exc.failure
            return None

        outcomes = await _gather_or_cancel(
            fill(start_index + offset, row) for offset, row in enumerate(batch)
        )
        return [failure for failure in outcomes if failure is not None]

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
            ProvidersUnavailableError: If that has now happened to too many fields in a row.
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
        outage = True
        for spec in self.config.provider_chain():
            try:
                value = await self._generate_with_retry(spec, prompt, semaphore, temperature)
                self._consecutive_outages = 0
                return value
            except Exception as exc:  # noqa: BLE001 - recorded and surfaced structurally
                _logger.info(
                    "provider exhausted: provider=%r model=%r error=%s",
                    spec.provider,
                    spec.model,
                    f"{type(exc).__name__}: {exc}",
                )
                outage = outage and isinstance(exc, ProviderRequestError) and exc.is_outage
                attempts.append(
                    ProviderAttempt(provider=spec.provider, model=spec.model, error=str(exc))
                )
        error = FieldGenerationError(
            GenerationFailure(entity=ename, row_index=row_index, field=fname, attempts=attempts)
        )
        # A refused prompt leaves the count alone: it says nothing about the server.
        if outage:
            self._consecutive_outages += 1
            if self._consecutive_outages >= _MAX_CONSECUTIVE_OUTAGES:
                raise ProvidersUnavailableError(
                    f"stopped: no provider answered for {self._consecutive_outages} fields in a "
                    f"row; the last one: {error}"
                ) from error
        raise error

    async def _generate_with_retry(
        self,
        spec: ProviderSpec,
        prompt: str,
        semaphore: asyncio.Semaphore,
        temperature: float | None = None,
    ) -> str:
        """Call one provider, retrying with exponential backoff up to ``max_retries``.

        A server that says how long to wait is obeyed, within reason. An error that another
        identical request cannot fix (a bad key, an unknown model) is raised at once.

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
            except MissingEndpointError:
                raise
            except Exception as exc:  # noqa: BLE001 - retried, then bubbled to fallback
                last_error = exc
                delay = self.config.retry_base_delay_seconds * (2**attempt)
                if isinstance(exc, ProviderRequestError):
                    if exc.is_permanent:
                        raise
                    asked = min(exc.retry_after_seconds or 0.0, _MAX_RETRY_AFTER_SECONDS)
                    delay = max(delay, asked)
                if attempt < self.config.max_retries:
                    await asyncio.sleep(delay)
        assert last_error is not None  # the loop runs at least once
        raise last_error
