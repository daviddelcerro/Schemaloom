"""Draft a schema from a natural-language description, with a self-correction loop.

This module is to schema authoring what :mod:`schemaloom.pipeline` is to dataset generation: the
whole generate-validate-retry logic, and nothing else. No web framework, no run-lifecycle
concerns, no HTTP — :func:`draft_schema` is callable from a test with a stub provider
exactly as ``generate_dataset`` is, and :mod:`schemaloom.init_runs` wraps it for the API.

The loop, per attempt (up to :attr:`SchemaInitConfig.max_attempts`):

1. Build a prompt: instructions + the **real** DSL catalog
   (:func:`schemaloom.schema.dsl.dsl_catalog`, the same introspection ``GET /schema/dsl`` serves,
   so the grammar shown to the model can never drift from the grammar the loader accepts)
   + a few of the built-in templates (:func:`schemaloom.schema.templates.list_templates`) as
   few-shot examples + the user's description.
2. Call the provider once (a single freeform completion — this is not per-field generation,
   so :class:`~schemaloom.generators.llm.SemanticGenerator`'s row/entity machinery does not apply).
3. Strip any code fence, parse the YAML, and validate the result through
   :func:`~schemaloom.schema.loader.load_schema_from_dict` — validation is *never* reimplemented
   here. An unparsable draft is a failure mode like any other, reported in the same
   structured error shape as a validation failure, and it costs an attempt.
4. If invalid, the next attempt's prompt carries the previous draft **and** its structured
   errors as an explicit, imperative instruction to fix exactly those problems. Passive
   context does not reliably change model output; the project already learned this when
   regenerating rejected fields (see the 2026-07-08 entry in ``docs/decisions.md``), and the
   same principle applies one level up, to correcting a whole schema draft.

A draft is never silently discarded: when every attempt is exhausted, :func:`draft_schema`
still returns the last draft together with its errors (``valid=False``) rather than raising
— the same "report, never drop silently" rule curation follows for discarded rows. A
provider that raises is a different thing entirely: that exception propagates, and the
caller (the init-run layer) records it as a *failure*.

Secrets: no API key is read, logged, or persisted here. The provider is named in config;
``litellm`` reads credentials from its standard environment variables downstream.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ._events import ProgressEmitter, ProgressEvent, noop_emitter
from .generators.endpoint import DEFAULT_MODEL, DEFAULT_PROVIDER, validate_api_base
from .generators.llm import LiteLLMProvider, LLMProvider
from .generators.structural import missing_derivations
from .schema.dsl import dsl_catalog
from .schema.loader import SchemaValidationError, load_schema_from_dict
from .schema.templates import list_templates

_logger = logging.getLogger(__name__)

# Progress event types this module emits. Plain strings, for the same reason the pipeline's
# are: the loop must not depend on the run-lifecycle layer that types them.
EVENT_ATTEMPT_STARTED = "attempt_started"
EVENT_ATTEMPT_RESULT = "attempt_result"

# The templates used as few-shot examples, in this order. Four of the six: each teaches a
# construct the others don't. emails — relations with a ``!=`` constraint and llm fields
# with context refs; iot_sensors — a purely structural schema (normal/uniform/datetime, no
# llm); tech_support — single-line vs multi-line llm fields with a consistency anchor; and
# ecommerce_orders — the parent/child "has many" pattern, with the relation on the "many"
# side pointing to the "one" (the direction the instructions require, and the one shape a
# single relation example cannot teach). The remaining two (social_reviews,
# financial_transactions) add no construct absent from these.
_FEW_SHOT_TEMPLATES = ("emails", "iot_sensors", "tech_support", "ecommerce_orders")


class SchemaInitConfig(BaseModel):
    """What one schema-drafting run needs, and nothing more.

    Deliberately *not* :class:`~schemaloom.generators.llm.LLMGenerationConfig`: that config is
    scoped to per-field generation, and its retry/fallback semantics (retry a provider,
    then fall back to the next endpoint, escalating temperature per curation regeneration)
    describe a different problem from this one. Here a "retry" means *re-prompting the same
    model with its own errors*, which is the whole point of the loop.

    Attributes:
        provider: The ``litellm`` provider name (e.g. ``"ollama"``, ``"openai"``).
        model: The model name within that provider.
        api_base: Base URL of the provider's endpoint; ``None`` uses the environment or the
            provider's own.
        temperature: Sampling temperature. Defaults low: this is a structured-output task
            where correctness beats variety.
        max_attempts: How many drafts the loop may produce in total, counting the first.
            Each invalid draft (unparsable YAML included) consumes one.
        request_timeout_seconds: Per-call wall-clock timeout passed to the provider, so a
            slow local model cannot hang an init run indefinitely.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    provider: str = Field(default=DEFAULT_PROVIDER, min_length=1)
    model: str = Field(default=DEFAULT_MODEL, min_length=1)
    api_base: Optional[str] = None
    temperature: float = 0.2
    max_attempts: int = Field(default=3, ge=1)
    # Longer than for a single field: a whole schema has taken a local model about 160 seconds.
    request_timeout_seconds: float = Field(default=180.0, gt=0)

    _check_api_base = field_validator("api_base")(validate_api_base)


@dataclass(frozen=True)
class SchemaDraftResult:
    """The outcome of a :func:`draft_schema` loop.

    Attributes:
        valid: Whether ``schema`` passed :func:`~schemaloom.schema.loader.load_schema_from_dict`.
        schema: The final draft's raw YAML **text** — whatever the loop was holding when it
            stopped, valid or not. An exhausted loop returns its last (invalid) draft here
            rather than throwing it away, so the user can see and fix it. Empty only if the
            provider returned nothing at all.
        attempts_used: How many drafts were produced (``1`` when the first one validated).
        errors: The final draft's structured validation errors, in the shape
            :attr:`~schemaloom.schema.loader.SchemaValidationError.errors` defines (``entity``,
            ``field``, ``key``, ``message``, ``type``, ``input``, ``ctx``). Empty when
            ``valid``.
    """

    valid: bool
    schema: str
    attempts_used: int
    errors: list[dict[str, Any]] = field(default_factory=list)


async def draft_schema(
    description: str,
    config: SchemaInitConfig,
    *,
    provider: Optional[LLMProvider] = None,
    progress: ProgressEmitter = noop_emitter,
) -> SchemaDraftResult:
    """Draft a valid schema from a natural-language description, retrying on its errors.

    Args:
        description: The user's natural-language description of the dataset they want.
        config: Provider, model, temperature, attempt budget, and request timeout.
        provider: The :class:`~schemaloom.generators.llm.LLMProvider` to call. Defaults to the
            litellm-backed provider; tests inject a stub here.
        progress: Optional emitter called with one :data:`EVENT_ATTEMPT_STARTED` event as
            each attempt begins and one :data:`EVENT_ATTEMPT_RESULT` event as it is judged.
            Neither carries the draft itself — the stream stays light, and the draft is
            returned in the result. Defaults to a no-op.

    Returns:
        A :class:`SchemaDraftResult`. ``valid`` is ``False`` (with the last draft and its
        errors) when the attempt budget is exhausted; this is a normal outcome, not an
        error.

    Raises:
        ValueError: If ``description`` is blank.
        Exception: Whatever the provider raises. A provider failure is *not* a draft
            failure: it is not caught, not retried here, and never counted as an attempt.
    """
    if not description.strip():
        raise ValueError("a schema description is required (got a blank string)")

    draft = ""
    errors: list[dict[str, Any]] = []
    max_attempts = config.max_attempts

    for attempt in range(1, max_attempts + 1):
        _logger.info("schema init: attempt %d of %d", attempt, max_attempts)
        progress(
            ProgressEvent(EVENT_ATTEMPT_STARTED, {"attempt": attempt, "max_attempts": max_attempts})
        )
        prompt = build_prompt(
            description,
            previous_draft=draft if errors else None,
            previous_errors=errors,
        )
        completion = await _call_provider(prompt, config, provider)
        draft = _strip_code_fence(completion)
        errors = validate_draft(draft)
        valid = not errors

        _logger.info(
            "schema init: attempt %d %s (%d error(s))",
            attempt,
            "valid" if valid else "invalid",
            len(errors),
        )
        progress(
            ProgressEvent(
                EVENT_ATTEMPT_RESULT,
                {
                    "attempt": attempt,
                    "valid": valid,
                    "error_count": len(errors),
                    "errors": errors,
                },
            )
        )
        if valid:
            return SchemaDraftResult(valid=True, schema=draft, attempts_used=attempt, errors=[])

    # Budget exhausted. The last draft and its errors are returned, never dropped.
    return SchemaDraftResult(valid=False, schema=draft, attempts_used=max_attempts, errors=errors)


async def _call_provider(
    prompt: str, config: SchemaInitConfig, provider: Optional[LLMProvider]
) -> str:
    """Run one freeform completion through the single provider interface."""
    if provider is not None:
        llm = provider
    else:
        llm = LiteLLMProvider()
        llm.require_endpoint(config.provider, config.model, config.api_base)
    return await llm.generate(
        prompt,
        model=config.model,
        provider=config.provider,
        api_base=config.api_base,
        temperature=config.temperature,
        timeout=config.request_timeout_seconds,
    )


# ---------------------------------------------------------------------------
# Draft validation
# ---------------------------------------------------------------------------


def validate_draft(draft: str) -> list[dict[str, Any]]:
    """Parse and validate one draft, returning its structured errors (empty if valid).

    Unparsable YAML is treated as its own failure mode rather than an exception: it is
    reported as a single location-free record in the exact shape
    :mod:`schemaloom.schema.loader` already uses for a parse error, so the retry prompt handles a
    syntax error and a semantic error through one code path.

    Args:
        draft: The raw YAML text of a draft.

    Returns:
        One structured record per problem (``entity``, ``field``, ``key``, ``message``,
        ``type``, ``input``, ``ctx``), or an empty list when the draft is a valid schema.
    """
    try:
        data = yaml.safe_load(draft)
    except yaml.YAMLError as exc:
        return [_parse_error(f"invalid YAML: {exc}")]
    try:
        schema = load_schema_from_dict(data)  # the one validation path; never reimplemented here
    except SchemaValidationError as exc:
        return list(exc.errors)
    # Only a warning elsewhere, but whoever asked for a draft has no Python function to register.
    return [{**_parse_error(""), **missing} for missing in missing_derivations(schema)]


def _parse_error(message: str) -> dict[str, Any]:
    """Build a location-free error record, matching the loader's parse-error shape."""
    return {
        "entity": None,
        "field": None,
        "key": None,
        "message": message,
        "type": None,
        "input": None,
        "ctx": None,
    }


def _strip_code_fence(text: str) -> str:
    """Remove a wrapping markdown code fence, if the model added one.

    Defensive, not authoritative: the prompt asks for bare YAML, but models fence
    structured output habitually, and a fence would otherwise turn a perfectly good schema
    into a wasted attempt.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()[1:]  # drop the opening fence (and any ```yaml language tag)
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_INSTRUCTIONS = """\
You are a schema author for a synthetic dataset generator. Write exactly one dataset \
schema, as a single YAML document, matching the user's description below.

Hard requirements:
- Output ONLY the YAML document. No prose before or after it, no explanation, no markdown \
code fences.
- Top-level keys: `name` (a snake_case identifier), `seed` (an integer, optional), \
`locale` (a Faker locale, optional) and `entities` (a mapping of entity name to entity).
- When the dataset belongs to a country or language other than English, declare `locale` \
ONCE at the top level (e.g. `locale: es_ES` for a Spanish dataset) instead of repeating it \
field by field. It applies to every `faker` field, so names, companies, addresses and phone \
numbers all come out of the same country. Setting it on only some fields is the mistake to \
avoid: it yields Spanish cities next to US phone numbers in the same row. Omit `locale` \
entirely for an English-language dataset — `en_US` is already the default, and declaring \
it says nothing.
- Each entity has `count` (a positive integer), optional `relations`, and `fields` \
(a mapping of field name to field, at least one).
- Each field declares `generation_type: faker`, `generation_type: llm`, or \
`generation_type: rule` plus a `rule` naming its distribution.
- The FIRST field declared on an entity is its identifying field; give every entity a \
unique id field first (e.g. a `faker` field with `provider: uuid4`).
- A relation names another entity that must exist in the schema and stores a foreign key \
to ONE row of it (the value of that entity's first identifying field). A relation is \
one-way: the target entity gets no back-reference to the entity that declares it.
- Model a "has many" relationship by declaring the relation on the "many" side, pointing \
to the "one" side — never the reverse. Correct: an `order` entity declares \
`relations: {customer: {entity: customer}}` (each order belongs to one customer; a \
customer has many orders). Wrong: putting an `orders` relation on `customer` to say \
"has many" would make each customer reference a single order.
- Two entities must not declare relations to each other, and an entity must not relate to \
itself (relations may not form a cycle).
- An `llm` field's `prompt` may only interpolate `{placeholders}` that are declared in \
that field's `context` list: `{field}` for a field of the same row, and \
`{relation.field}` for a field one relation hop away. A placeholder with no matching \
context entry is an error.
- A context reference crosses AT MOST ONE relation. `{a.b}` is valid; `{a.b.c}` is not, \
and neither is naming a relation the entity does not itself declare. If such a reference \
is rejected, do not re-spell it: the shape is refused, not the punctuation. There is no \
three-part dotted path and no `subfield` key, neither as a string nor as a mapping. Two \
answers are correct and choosing the wrong one is worse than the original error, so decide \
which case you are in:
  (a) The two parents are INDEPENDENT — an order needs both its customer and its product, \
neither reachable from the other. Declare a SECOND relation pointing straight at the other \
entity. An entity may declare as many relations as it needs.
  (b) The value is already reachable THROUGH the first parent — the owner of the pet a \
visit is for, the host of the show an episode belongs to. Do NOT add a second relation: \
every relation draws its row independently and nothing keeps two paths to the same entity \
agreeing, so the second one names a different, unrelated row and the text ends up \
crediting a stranger. Leave that fact out of the `context` and write the prompt without \
it.
- Use `llm` fields for free text: subjects, bodies, descriptions, reviews, and also the \
INVENTED NAME OF A THING — the title of a book, episode, talk or song, and equally the name \
of a product, medicine, dish, game, route, course or programme. Such a name is invented \
prose, not an identifier, no Faker provider produces one, and it is the whole reason the \
filler providers get reached for. Give it `single_line: true`. Ids, dates, numbers, \
categories and the NAME OF ANY BEING OR PLACE — a person, an animal, a company, a city — \
stay `faker` or `rule` fields, never `llm`: those a name is looked up, not composed, and \
spending a model call on one buys nothing.
- Pick a `faker` provider that returns the KIND OF THING the field names. The filler \
providers — `word`, `words`, `sentence`, `text`, `paragraph`, `catch_phrase`, `bs` — are \
never right for something that has a real name, such as a product, a title, a breed, a \
department or a subject: they return English marketing filler whatever the `locale` says, \
and an `llm` field handed that filler will write confidently about a thing that does not \
exist — a pharmacist advising a patient on how to take "Synchronized multimedia software". \
When no provider fits, do not settle for one, and never fall back to a filler provider \
because the alternatives feel like more work: use `rule: categorical` listing real values if \
the set is small and closed (a breed, a department, a service tier), and otherwise an `llm` \
field with `single_line: true`, which is the right answer for the invented name of any \
thing — a medicine, a product, a dish, a game, a route.
- A `normal` rule takes only `mean` and `std` and CANNOT be bounded: there is no `min` or \
`max` key, writing one is rejected, and the tail reliably produces impossible values such \
as a negative age or a negative count. For any quantity with a real-world floor or ceiling \
— an age, a weight, a duration, a count, a price — use `uniform` with `low` and `high`, \
which states those limits directly. Keep `normal` only where the tail is harmless. Add \
`dtype: int` to whatever is counted rather than measured. Measured quantities need it too: \
a `float` keeps FULL precision and there is no decimal-places option (`round` only picks \
between nearest/floor/ceil, and only when `dtype` is `int`), so a temperature or a weight \
left as a float arrives as 5.408605924776754 and the generated text quotes it that way. \
Choose the unit that makes whole numbers honest — grams instead of kilograms, cents \
instead of euros, whole degrees — and set `dtype: int`.
- When a value follows from others in the same row, compute it: never draw it at random, or \
the row contradicts itself. Use `generation_type: rule`, `rule: derived`, a `formula` and the \
`dtype` of the result (`int`, `float`, `bool`, `datetime`; `string` is the default): \
`formula: round(unit_price * quantity, 2)` with `dtype: float`. A formula may use \
`+ - * / // %`, comparisons, `in [..]`, `and`/`or`/`not`, `a if condition else b` and only \
the functions abs, days, float, int, lower, max, min, round, str and upper. It reads `faker` \
and `rule` fields of its OWN row, by bare name: never an `llm` field, never `relation.field`. \
So put every input on that row; if one lives on a related entity, leave the total out. Join \
text with `+` and turn numbers into text with `str()`. Never write `from`, except for a field \
named `email` computed from a name. Write a formula containing quotes as a `>-` block.
- Do not give one entity two INDEPENDENT date fields whose order matters — a start and an end, an \
issue date and a due date, an order date and a delivery date. Every field is drawn \
independently, so about half the rows come out inverted, and staggering the two ranges \
does not fix it. Declare the one date the row is really about, and if the other is needed, \
compute it with `dtype: datetime`: `formula: order_date + days(delivery_days)`, where \
`delivery_days` is a `uniform` field with `dtype: int`.
- When a set is fixed, small and closed — departments, wards, tiers, categories, tracks — \
keep it as a `rule: categorical` ON THE ROWS THAT USE IT, and do NOT promote it to its own \
entity. There is no way to say "one row per value": each row of an entity draws \
independently and with replacement, so an entity of five rows over five choices typically \
lands two or three distinct names, repeats them, and silently omits the rest — an \
enumeration that comes out with holes in it. Only give such a set its own entity when it \
carries fields of its own, and then name it with a `faker` field rather than a categorical.
- `consistency_anchor: true` means "this value must appear literally in the generated \
text", and curation discards and regenerates the row until it does — so a badly placed \
anchor does not merely fail to help, it forces the wrong words in. Put it only on what the \
text is ABOUT: the addressee of an email, the product a review reviews, the person a note \
concerns. Never anchor the person a thing is merely ATTRIBUTED to — the author of a book, \
the inventor of a patent, the chef of a dish, the writer of the ticket or review itself. \
Real prose does not credit them in passing, so anchoring produces "Automated Diagnostic \
System and Method for Bobby Smith" or "My name is X and...". And never anchor anything on a \
field that is itself a NAME OR TITLE: its job is to name the thing, it has no room for a \
second fact, and a title carrying a person's name reads as being about that person. Anchor \
inside the body text or not at all — a field with no anchor is fine.
- When an `llm` field only makes sense for SOME rows, say so with `when`, naming a \
categorical field of the same entity and the values that switch it on: a resolution note \
exists only on a closed issue, a cancellation reason only on a cancelled order, a delivery \
note only on a delivered shipment. Write it as \
`when: {field: status, in: [resolved, closed]}`. Rows that fail the condition leave the \
field empty, which is what the real data looks like — without it the dataset contradicts \
itself, claiming an open issue was resolved. Omit `when` when the field applies to every \
row.
- An `llm` field's `context` must carry EVERY fact its prompt asks the text to state. \
Whatever the prompt tells the model to narrate but does not give it, the model invents — and \
an invented value silently contradicts the row nobody compared it to. This bites hardest \
with dates: if the text describes something that happened, the date it happened on belongs \
in the `context`, or the report will confidently name a month five months away from the \
row's own timestamp. The same goes for amounts, durations and statuses the text mentions.\
"""


def build_prompt(
    description: str,
    *,
    previous_draft: Optional[str] = None,
    previous_errors: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Build the prompt for one attempt of the drafting loop.

    The first attempt gets instructions, the DSL grammar, few-shot examples, and the user's
    description. A retry additionally gets the previous draft and its structured errors, as
    a direct instruction to fix exactly those problems — the errors are the point of the
    retry, so they are stated as a command, not appended as background.

    Args:
        description: The user's natural-language description.
        previous_draft: The previous attempt's raw YAML, when retrying.
        previous_errors: The previous attempt's structured errors, when retrying.

    Returns:
        The full prompt text.
    """
    sections = [
        _INSTRUCTIONS,
        _render_dsl_reference(),
        _render_few_shot_examples(),
        f"USER DESCRIPTION OF THE DATASET:\n{description.strip()}",
    ]
    if previous_draft is not None and previous_errors:
        sections.append(_render_correction(previous_draft, previous_errors))
    else:
        sections.append("Now output the YAML schema, and nothing else.")
    return "\n\n".join(sections)


def _render_dsl_reference() -> str:
    """Render the DSL grammar from the live catalog (never a hand-written copy)."""
    catalog = dsl_catalog()
    lines = ["THE SCHEMA DSL (every key a field may declare, by field type):"]
    for tag, body in catalog["tags"].items():
        lines.append(f"- {tag}:")
        for entry in body["fields"]:
            requiredness = "required" if entry["required"] else "optional"
            description = f" — {entry['description']}" if entry["description"] else ""
            lines.append(f"    {entry['name']}: {entry['type']} ({requiredness}){description}")
    lines.append(f"Relation constraints: {catalog['constraint_grammar']['note']}")
    return "\n".join(lines)


def _render_few_shot_examples() -> str:
    """Render the few-shot example schemas from the built-in template catalog."""
    by_name = {template["name"]: template for template in list_templates()}
    blocks = ["EXAMPLE SCHEMAS (valid, and the style to follow):"]
    for name in _FEW_SHOT_TEMPLATES:
        template = by_name[name]
        blocks.append(
            f"--- example: {template['name']} ({template['description']}) ---\n"
            f"{template['content'].strip()}"
        )
    return "\n\n".join(blocks)


def _render_correction(previous_draft: str, previous_errors: list[dict[str, Any]]) -> str:
    """Render the imperative fix-these-errors block for a retry attempt."""
    lines = [
        "YOUR PREVIOUS DRAFT WAS REJECTED. It is shown below, followed by every problem "
        "the validator found in it.",
        "",
        "PREVIOUS DRAFT:",
        previous_draft.strip(),
        "",
        "PROBLEMS YOU MUST FIX (this list is exhaustive and authoritative):",
    ]
    lines.extend(format_draft_error(error) for error in previous_errors)
    lines.extend(
        [
            "",
            "Fix every problem listed above. Keep everything else about the schema as it "
            "was, and keep satisfying the user's description. Output ONLY the complete "
            "corrected YAML document — the whole schema, not a diff or a fragment, and no "
            "explanation.",
        ]
    )
    return "\n".join(lines)


def format_draft_error(error: dict[str, Any]) -> str:
    """Render one structured error record as an actionable, located line."""
    location = ", ".join(
        f"{key} {error[key]!r}" for key in ("entity", "field", "key") if error.get(key)
    )
    line = f"- {location}: {error['message']}" if location else f"- {error['message']}"
    details = []
    if error.get("type"):
        details.append(f"validator: {error['type']}")
    if error.get("input") is not None:
        details.append(f"rejected value: {error['input']!r}")
    if error.get("ctx"):
        # For a literal_error this is pydantic's own allowed-values list: the single most
        # actionable thing the model can be told, so it is never dropped.
        details.append(f"allowed/context: {error['ctx']}")
    if details:
        line += f"\n    ({'; '.join(details)})"
    return line
