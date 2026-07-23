"""End-to-end generation pipeline: schema in, curated files out.

This wires the layers into one streaming loop. Order of operations, batch by batch:

1. :class:`~sdg.generators.structural.StructuralGenerator` produces a batch of rows
   for one entity (deterministic given the seed), with ``llm`` fields left ``None``.
2. :class:`~sdg.generators.llm.SemanticGenerator` fills that batch's ``llm`` fields
   from the row's already-generated structural values (and related rows).
3. **Curation** accepts, regenerates, or discards each row (see below).
4. :class:`~sdg.exporters.jsonl.JsonlExporter` appends only the accepted rows.

Curation, per ``llm`` field of each row, runs three gates cheapest-first — field
:mod:`~sdg.curation.validation` -> embedding :mod:`~sdg.curation.dedup` ->
:mod:`~sdg.curation.consistency` — and fails fast on the first that rejects. A
rejected field is regenerated *on its own* up to ``provider_config.max_retries``
times (the retry budget the semantic layer already exposes). If a field still fails
after its retries, the **whole row is discarded**, and the discard is recorded with
entity, row identifier, field, gate, and reason. Diversity
(:mod:`~sdg.curation.diversity`) is measured per accepted batch and reported for
every ``(entity, field)`` — it never rejects rows.

The returned :class:`GenerationSummary` reports rows requested vs delivered, the
discard breakdown by gate, and the diversity metrics.

The semantic layer is async; this module drives it with :func:`asyncio.run` (the
project depends on no pytest-asyncio plugin), matching the LLM tests.

Progress logging goes through the module logger (``logging.getLogger(__name__)``) and
stays silent until the application configures a handler (library code never calls
``logging.basicConfig`` itself). Levels: **INFO** marks each row entering curation,
each field regeneration (attempt *n* of the retry budget, with the last failure), and
each row discard; **DEBUG** adds the individual pass/fail of every gate for every
field. An INFO run therefore shows progress and every regeneration/discard without the
per-gate noise.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Union

from ._events import ProgressEmitter, ProgressEvent
from ._events import noop_emitter as _noop_emitter
from .curation.consistency import ConsistencyChecker, RuleConsistencyChecker
from .curation.dedup import EmbeddingModel, SemanticDeduplicator
from .curation.diversity import DiversityAnalyzer, DiversityMetrics
from .curation.validation import FieldValidator
from .exporters.base import Exporter
from .exporters.csv import CsvExporter
from .exporters.json_array import JsonArrayExporter
from .exporters.jsonl import JsonlExporter
from .generators.llm import (
    FieldGenerationError,
    GenerationFailure,
    LLMGenerationConfig,
    LLMProvider,
    SemanticGenerator,
)
from .generators.structural import GeneratedData, StructuralGenerator
from .schema.loader import load_schema
from .schema.models import LLMField, Schema
from .schema.types import ColumnType, derive_types

_DEFAULT_BATCH_SIZE = 50

# Core (always-available) formats. The typed formats (``parquet``, ``hf``) are behind
# optional extras and imported lazily, so importing this module never pulls pyarrow or
# datasets. Together they are the vocabulary the CLI/API ``OutputFormat`` enum mirrors.
_CORE_EXPORTERS: dict[str, type[Exporter]] = {
    "jsonl": JsonlExporter,
    "csv": CsvExporter,
    "json": JsonArrayExporter,
}
# Formats that get the schema-derived ``types=`` column-type map in their constructor.
_TYPED_FORMATS = ("parquet", "hf")
_KNOWN_FORMATS = tuple(_CORE_EXPORTERS) + _TYPED_FORMATS


def _load_typed_exporter(output_format: str) -> type[Exporter]:
    """Import a typed exporter class lazily, raising a clear error if its extra is missing."""
    if output_format == "parquet":
        try:
            from .exporters.parquet import ParquetExporter
        except ImportError as exc:  # pyarrow not installed
            raise ValueError(
                "output_format 'parquet' requires the 'parquet' extra; install it with "
                "`pip install synthetic-data-generator[parquet]`"
            ) from exc
        return ParquetExporter
    try:
        from .exporters.hf_datasets import HFExporter
    except ImportError as exc:  # datasets / huggingface_hub not installed
        raise ValueError(
            "output_format 'hf' requires the 'hf' extra; install it with "
            "`pip install synthetic-data-generator[hf]`"
        ) from exc
    return HFExporter


def _build_exporter_factory(
    output_format: str,
    out_dir: Path,
    schema: Schema,
    *,
    seed: Union[int, None],
    provider_config: LLMGenerationConfig,
) -> Callable[[], Exporter]:
    """Return a zero-arg factory that builds the exporter for ``output_format``.

    Core formats take only the output directory; typed formats also get the derived
    column-type map (``hf`` additionally gets card metadata). Types are derived only when a
    typed format is selected.
    """
    if output_format in _CORE_EXPORTERS:
        core_cls = _CORE_EXPORTERS[output_format]
        return lambda: core_cls(out_dir)

    column_types: dict[str, dict[str, ColumnType]] = derive_types(schema)
    typed_cls = _load_typed_exporter(output_format)
    if output_format == "parquet":
        return lambda: typed_cls(out_dir, column_types)
    card_metadata = {
        "schema": schema.name,
        "seed": seed if seed is not None else schema.seed,
        "provider": provider_config.provider,
        "model": provider_config.model,
    }
    return lambda: typed_cls(out_dir, column_types, card_metadata=card_metadata)


_logger = logging.getLogger(__name__)

# The curation gates, cheapest-first; also the vocabulary for the discard breakdown.
_CHECK_VALIDATION = "validation"
_CHECK_DEDUP = "dedup"
_CHECK_CONSISTENCY = "consistency"

# Progress event types the pipeline emits. These are plain strings (not an enum) to keep
# this module framework-agnostic and free of any dependency on the run-lifecycle layer;
# ``runs.py`` maps them onto its own typed ``RunEvent`` vocabulary. The event/emitter types
# themselves live in ``sdg._events``, shared with the other long-running job (schema init),
# and are re-exported here so ``from sdg.pipeline import ProgressEvent`` keeps working.
EVENT_BATCH_PROGRESS = "batch_progress"
EVENT_ROW_CURATED = "row_curated"
EVENT_ROW_GENERATED = "row_generated"

# A cancellation probe, checked between batches. The default never cancels.
CancelCheck = Callable[[], bool]


def _never_cancel() -> bool:
    """Default cancellation probe: never requests cancellation."""
    return False


def _row_accepted_event(entity_name: str, row_id: Any, row: dict) -> ProgressEvent:
    """Build the progress event for a row that passed curation (or needed none).

    The full accepted row is included so a consumer can render a rolling preview
    without a second fetch; ``row`` holds only already-generated, exportable values.
    """
    return ProgressEvent(
        EVENT_ROW_CURATED,
        {"entity": entity_name, "row_id": row_id, "accepted": True, "row": dict(row)},
    )


@dataclass(frozen=True)
class DiscardRecord:
    """One row discarded because a field could not pass curation within its retries.

    Attributes:
        entity: The discarded row's entity.
        row_id: The row's identifying value (its first declared field), for the log.
        field: The ``llm`` field whose final failure caused the discard.
        check: Which gate failed last — ``"validation"``, ``"dedup"`` or
            ``"consistency"``.
        reason: The gate's specific failure reason.
    """

    entity: str
    row_id: Any
    field: str
    check: str
    reason: str


@dataclass
class GenerationSummary:
    """The outcome of a :func:`generate_dataset` run.

    Attributes:
        output_dir: Directory the per-entity ``.jsonl`` files were written to.
        rows_requested: Rows asked for per entity (the schema's ``count``).
        rows_per_entity: Rows actually delivered (accepted and exported) per entity.
            This differs from ``rows_requested`` whenever curation discarded rows.
        failures: One entry per ``llm`` field that exhausted every provider during
            generation. Distinct from ``discards``, which are quality rejections.
        discards: One entry per row curation discarded after exhausting retries.
        diversity: Per accepted ``(entity, field)`` batch diversity metrics —
            informational, always reported, never a cause of rejection.
        consistency_first_attempt_evaluated: Number of ``llm`` field values that
            reached the consistency gate on their first attempt (i.e. passed
            validation and dedup without regeneration). The denominator for the
            first-attempt consistency-failure rate.
        consistency_first_attempt_failures: How many of those first-attempt values
            failed the consistency gate.
    """

    output_dir: Path
    rows_requested: dict[str, int]
    rows_per_entity: dict[str, int]
    failures: list[GenerationFailure] = field(default_factory=list)
    discards: list[DiscardRecord] = field(default_factory=list)
    diversity: list[DiversityMetrics] = field(default_factory=list)
    consistency_first_attempt_evaluated: int = 0
    consistency_first_attempt_failures: int = 0

    @property
    def rows_delivered(self) -> dict[str, int]:
        """Alias for ``rows_per_entity``: rows accepted and exported per entity."""
        return self.rows_per_entity

    @property
    def total_rows(self) -> int:
        """Total rows delivered across every entity."""
        return sum(self.rows_per_entity.values())

    @property
    def total_requested(self) -> int:
        """Total rows requested across every entity."""
        return sum(self.rows_requested.values())

    @property
    def failure_count(self) -> int:
        """Number of ``llm`` fields that could not be generated by any provider."""
        return len(self.failures)

    @property
    def discard_count(self) -> int:
        """Number of rows discarded by curation after exhausting retries."""
        return len(self.discards)

    @property
    def consistency_first_attempt_failure_rate(self) -> Optional[float]:
        """Fraction of first-attempt field values that failed the consistency gate.

        Returns ``None`` when no value reached the consistency gate on its first
        attempt (nothing to divide by), otherwise a fraction in ``[0.0, 1.0]``.
        """
        if self.consistency_first_attempt_evaluated == 0:
            return None
        return (
            self.consistency_first_attempt_failures
            / self.consistency_first_attempt_evaluated
        )

    def discards_by_check(self, entity: Optional[str] = None) -> dict[str, int]:
        """Count discards per failing gate, optionally scoped to one entity.

        Args:
            entity: Restrict the count to this entity; ``None`` counts every entity.

        Returns:
            A mapping of gate name to the number of rows whose final failure was that
            gate. Gates with no discards are omitted.
        """
        counts: dict[str, int] = {}
        for record in self.discards:
            if entity is not None and record.entity != entity:
                continue
            counts[record.check] = counts.get(record.check, 0) + 1
        return counts

    def format_summary(self) -> str:
        """Render a short, human-readable terminal report (not a dict dump)."""
        lines = [f"Run summary — output: {self.output_dir}"]
        for entity in self.rows_requested:
            requested = self.rows_requested[entity]
            delivered = self.rows_per_entity.get(entity, 0)
            marker = "" if delivered == requested else "  <-- fewer than requested"
            lines.append(f"  {entity}: {delivered}/{requested} rows delivered{marker}")
            by_check = self.discards_by_check(entity)
            if by_check:
                breakdown = ", ".join(f"{gate}={n}" for gate, n in sorted(by_check.items()))
                lines.append(f"      discarded {sum(by_check.values())} ({breakdown})")
        if self.failures:
            lines.append(f"  generation failures (providers exhausted): {self.failure_count}")
        rate = self.consistency_first_attempt_failure_rate
        if rate is not None:
            lines.append(
                f"  consistency (first attempt): "
                f"{self.consistency_first_attempt_failures}/"
                f"{self.consistency_first_attempt_evaluated} fields failed ({rate:.1%})"
            )
        flagged = [m for m in self.diversity if m.low_diversity]
        if self.diversity:
            lines.append("  diversity (mean pairwise cosine similarity):")
            for metric in self.diversity:
                flag = "  LOW-DIVERSITY" if metric.low_diversity else ""
                lines.append(
                    f"      {metric.entity}.{metric.field}: mean={metric.mean_similarity:.3f} "
                    f"median={metric.median_similarity:.3f} (n={metric.count}){flag}"
                )
        if flagged:
            lines.append(f"  {len(flagged)} low-diversity batch(es) flagged for review")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.format_summary()


# ---------------------------------------------------------------------------
# Curation intermediate results (internal to this module)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _FieldOutcome:
    """Result of curating one field: accepted (with embedding) or the final failure."""

    ok: bool
    embedding: Any = None
    check: str = ""
    reason: str = ""


@dataclass(frozen=True)
class _RowOutcome:
    """Result of curating one row: accepted (with per-field embeddings) or discarded."""

    ok: bool
    embeddings: dict[str, Any] = field(default_factory=dict)
    field: str = ""
    check: str = ""
    reason: str = ""


@dataclass
class _CurationStats:
    """Mutable curation counters accumulated across a run's batches.

    Attributes:
        consistency_first_attempt_evaluated: Field values that reached the consistency
            gate on their first attempt.
        consistency_first_attempt_failures: How many of those failed consistency.
    """

    consistency_first_attempt_evaluated: int = 0
    consistency_first_attempt_failures: int = 0


def generate_dataset(
    schema_path: Union[str, Path],
    output_dir: Union[str, Path],
    *,
    seed: Union[int, None] = None,
    row_overrides: Union[dict[str, int], None] = None,
    provider_config: LLMGenerationConfig,
    provider: Union[LLMProvider, None] = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    output_format: str = "jsonl",
    validator: Union[FieldValidator, None] = None,
    deduplicator: Union[SemanticDeduplicator, None] = None,
    consistency_checker: Union[ConsistencyChecker, None] = None,
    diversity_analyzer: Union[DiversityAnalyzer, None] = None,
    embedding_model: Union[EmbeddingModel, None] = None,
    progress: ProgressEmitter = _noop_emitter,
    cancel_check: CancelCheck = _never_cancel,
) -> GenerationSummary:
    """Generate a curated dataset from a schema file and write it to disk.

    Args:
        schema_path: Path to the YAML/JSON schema file.
        output_dir: Directory to write the per-entity output files into, one per entity
            in the chosen ``output_format`` (created if missing).
        seed: Overrides the schema's ``seed`` for structural generation. When
            ``None``, the schema's seed (or the generator default) is used.
        row_overrides: Per-entity row-count overrides applied after the schema is
            loaded, replacing the schema's ``count`` for the named entities. Entities
            not listed keep their schema ``count``. Each override count must be a
            positive integer and name an entity that exists in the schema.
        provider_config: LLM provider/model, fallback chain, temperature, and
            concurrency/retry knobs. Its ``max_retries`` is also the per-field
            curation-regeneration budget.
        provider: The :class:`~sdg.generators.llm.LLMProvider` to call. Defaults to
            the litellm-backed provider; tests inject a stub here.
        batch_size: Rows per structural/semantic/curation/export batch. Must be
            positive.
        output_format: Export format identifier: ``"jsonl"`` (default), ``"csv"``, or
            ``"json"`` (a single JSON array per entity). Selects the exporter.
        validator: Field validator. Defaults to :class:`FieldValidator`.
        deduplicator: Semantic deduplicator. Defaults to a
            :class:`SemanticDeduplicator` over ``embedding_model``.
        consistency_checker: Consistency checker. Defaults to
            :class:`RuleConsistencyChecker`.
        diversity_analyzer: Diversity analyzer. Defaults to a
            :class:`DiversityAnalyzer` over ``embedding_model``.
        embedding_model: Shared embedding model for the default dedup/diversity
            components. ``None`` lets each build the default lazily-loaded model.
            Ignored for a component passed in explicitly.
        progress: Optional emitter called with a :class:`ProgressEvent` as each row is
            curated and each batch is exported. Additive to the module logging (it does
            not replace or duplicate it); defaults to a no-op so the CLI/library path is
            unaffected. The run-lifecycle layer supplies a real emitter to feed the API.
        cancel_check: Optional predicate polled once *before* each batch. When it returns
            ``True`` generation stops gracefully: the in-flight batch is never abandoned
            mid-way, already-exported batches are kept, and the returned summary reflects
            the partial (delivered-so-far) counts. Defaults to never cancelling.

    Returns:
        A :class:`GenerationSummary` with per-entity requested/delivered counts, the
        discard breakdown, generation failures, and diversity metrics.

    Raises:
        FileNotFoundError: If ``schema_path`` does not exist.
        SchemaValidationError: If the schema fails to load or validate.
        ValueError: If ``batch_size`` is not positive, ``output_format`` is unknown, or
            a ``row_overrides`` entry names an unknown entity or a non-positive count.
    """
    if output_format not in _KNOWN_FORMATS:
        raise ValueError(
            f"unknown output_format {output_format!r}; known formats: "
            f"{', '.join(_KNOWN_FORMATS)}"
        )
    schema = load_schema(schema_path)
    _apply_row_overrides(schema, row_overrides)
    structural_gen = StructuralGenerator(schema, seed=seed)
    semantic_gen = SemanticGenerator(schema, provider_config, provider)
    out_dir = Path(output_dir)
    make_exporter = _build_exporter_factory(
        output_format, out_dir, schema, seed=seed, provider_config=provider_config
    )

    validator = validator if validator is not None else FieldValidator()
    deduplicator = (
        deduplicator
        if deduplicator is not None
        else SemanticDeduplicator(model=embedding_model)
    )
    consistency_checker = (
        consistency_checker if consistency_checker is not None else RuleConsistencyChecker()
    )
    diversity_analyzer = (
        diversity_analyzer
        if diversity_analyzer is not None
        else DiversityAnalyzer(model=embedding_model)
    )
    max_retries = provider_config.max_retries

    rows_requested = {name: entity.count for name, entity in schema.entities.items()}
    rows_per_entity: dict[str, int] = {name: 0 for name in schema.entities}
    # Progress counter: rows that have gone through curation (accepted OR discarded), so the
    # bar advances per batch. rows_per_entity counts only accepted rows and feeds the summary's
    # delivered count, which would leave the bar stuck on entities that discard/regenerate a lot.
    rows_processed: dict[str, int] = {name: 0 for name in schema.entities}
    failures: list[GenerationFailure] = []
    discards: list[DiscardRecord] = []
    diversity: list[DiversityMetrics] = []
    stats = _CurationStats()

    async def _run() -> None:
        generated: GeneratedData = {name: [] for name in schema.entities}
        with make_exporter() as exporter:
            for entity_name, batch in structural_gen.iter_batches(batch_size):
                # Graceful cancellation: honour a request at the batch boundary so the
                # in-flight batch is never abandoned half-written and every batch already
                # exported is kept.
                if cancel_check():
                    _logger.info("cancellation requested; stopping after exported batches")
                    break
                start_index = rows_per_entity[entity_name]
                batch_failures = await _fill_batch(
                    semantic_gen, schema, entity_name, generated, batch, start_index, progress
                )
                failures.extend(batch_failures)

                accepted, batch_discards = await _curate_batch(
                    semantic_gen=semantic_gen,
                    schema=schema,
                    entity_name=entity_name,
                    generated=generated,
                    batch=batch,
                    validator=validator,
                    deduplicator=deduplicator,
                    consistency_checker=consistency_checker,
                    max_retries=max_retries,
                    stats=stats,
                    progress=progress,
                )
                discards.extend(batch_discards)
                diversity.extend(
                    _measure_diversity(diversity_analyzer, schema, entity_name, accepted)
                )

                exporter.write(entity_name, accepted)
                generated[entity_name].extend(accepted)
                rows_per_entity[entity_name] += len(accepted)
                rows_processed[entity_name] += len(batch)
                progress(
                    ProgressEvent(
                        EVENT_BATCH_PROGRESS,
                        {
                            "entity": entity_name,
                            "rows_processed": rows_processed[entity_name],
                            "rows_requested": rows_requested[entity_name],
                            "accepted": len(accepted),
                            "discarded": len(batch_discards),
                        },
                    )
                )

    asyncio.run(_run())
    return GenerationSummary(
        output_dir=out_dir,
        rows_requested=rows_requested,
        rows_per_entity=rows_per_entity,
        failures=failures,
        discards=discards,
        diversity=diversity,
        consistency_first_attempt_evaluated=stats.consistency_first_attempt_evaluated,
        consistency_first_attempt_failures=stats.consistency_first_attempt_failures,
    )


def _apply_row_overrides(schema: Schema, row_overrides: Union[dict[str, int], None]) -> None:
    """Replace per-entity ``count`` values from ``row_overrides``, validating each.

    Mutates ``schema`` in place so the single downstream generation path honours the
    override exactly as if the schema had declared it. Applies the same positivity
    rule the schema enforces at load time (``count`` must be greater than zero).

    Args:
        schema: The loaded schema to mutate.
        row_overrides: Mapping of entity name to its new row count, or ``None``.

    Raises:
        ValueError: If an entry names an unknown entity or a non-positive count.
    """
    if not row_overrides:
        return
    for entity_name, count in row_overrides.items():
        if entity_name not in schema.entities:
            known = ", ".join(sorted(schema.entities)) or "<none>"
            raise ValueError(
                f"row override for unknown entity {entity_name!r}; known entities: {known}"
            )
        if count <= 0:
            raise ValueError(
                f"row override for entity {entity_name!r} must be a positive integer "
                f"(got {count})"
            )
        schema.entities[entity_name].count = count


def _llm_field_order(schema: Schema, entity_name: str) -> list[str]:
    """Return the entity's ``llm`` field names in dependency order."""
    entity = schema.entities[entity_name]
    return [
        fname
        for fname in schema.field_order(entity_name)
        if isinstance(entity.fields[fname], LLMField)
    ]


async def _curate_batch(
    *,
    semantic_gen: SemanticGenerator,
    schema: Schema,
    entity_name: str,
    generated: GeneratedData,
    batch: list[dict],
    validator: FieldValidator,
    deduplicator: SemanticDeduplicator,
    consistency_checker: ConsistencyChecker,
    max_retries: int,
    stats: _CurationStats,
    progress: ProgressEmitter = _noop_emitter,
) -> tuple[list[dict], list[DiscardRecord]]:
    """Curate one batch, returning the accepted rows and any discards.

    Rows are curated in order so that a row accepted earlier is registered with the
    deduplicator before a later row in the same batch is checked against it.
    """
    entity = schema.entities[entity_name]
    id_field = next(iter(entity.fields))
    llm_fields = _llm_field_order(schema, entity_name)
    if not llm_fields:
        # Structural-only entity: nothing to curate, but still report each row so the
        # progress stream previews rows for every entity, not just llm-bearing ones.
        for row in batch:
            progress(_row_accepted_event(entity_name, row.get(id_field), row))
        return list(batch), []

    # Index over the relation targets plus this entity's rows so far and the batch, so
    # cross-relation context resolves for every row being curated.
    index_source: GeneratedData = dict(generated)
    index_source[entity_name] = generated[entity_name] + batch
    index = semantic_gen.relation_index(index_source)

    accepted: list[dict] = []
    discards: list[DiscardRecord] = []
    for row in batch:
        row_id = row.get(id_field)
        _logger.info("curating row: entity=%r row_id=%r", entity_name, row_id)
        related = semantic_gen.related_rows(entity_name, row, index)
        outcome = await _curate_row(
            semantic_gen=semantic_gen,
            entity=entity,
            entity_name=entity_name,
            row_id=row_id,
            row=row,
            llm_fields=llm_fields,
            related=related,
            validator=validator,
            deduplicator=deduplicator,
            consistency_checker=consistency_checker,
            max_retries=max_retries,
            stats=stats,
        )
        if outcome.ok:
            for field_name, embedding in outcome.embeddings.items():
                deduplicator.register(entity_name, field_name, embedding)
            accepted.append(row)
            progress(_row_accepted_event(entity_name, row_id, row))
            continue
        _logger.info(
            "curation discarded row: entity=%r row_id=%r field=%r check=%s reason=%s",
            entity_name,
            row_id,
            outcome.field,
            outcome.check,
            outcome.reason,
        )
        progress(
            ProgressEvent(
                EVENT_ROW_CURATED,
                {
                    "entity": entity_name,
                    "row_id": row_id,
                    "accepted": False,
                    "field": outcome.field,
                    "check": outcome.check,
                    "reason": outcome.reason,
                },
            )
        )
        discards.append(
            DiscardRecord(
                entity=entity_name,
                row_id=row_id,
                field=outcome.field,
                check=outcome.check,
                reason=outcome.reason,
            )
        )
    return accepted, discards


async def _curate_row(
    *,
    semantic_gen: SemanticGenerator,
    entity: Any,
    entity_name: str,
    row_id: Any,
    row: dict,
    llm_fields: list[str],
    related: dict[str, dict[str, Any]],
    validator: FieldValidator,
    deduplicator: SemanticDeduplicator,
    consistency_checker: ConsistencyChecker,
    max_retries: int,
    stats: _CurationStats,
) -> _RowOutcome:
    """Curate every ``llm`` field of one row; the first field to fail discards it."""
    embeddings: dict[str, Any] = {}
    for field_name in llm_fields:
        field_def = entity.fields[field_name]
        outcome = await _curate_field(
            semantic_gen=semantic_gen,
            entity_name=entity_name,
            row_id=row_id,
            row=row,
            field_name=field_name,
            field_def=field_def,
            related=related,
            validator=validator,
            deduplicator=deduplicator,
            consistency_checker=consistency_checker,
            max_retries=max_retries,
            stats=stats,
        )
        if not outcome.ok:
            return _RowOutcome(
                ok=False, field=field_name, check=outcome.check, reason=outcome.reason
            )
        embeddings[field_name] = outcome.embedding
    return _RowOutcome(ok=True, embeddings=embeddings)


def _log_check(
    entity_name: str,
    row_id: Any,
    field_name: str,
    check: str,
    passed: bool,
    reason: Optional[str],
) -> None:
    """Log one gate's result for one field at DEBUG (pass, or fail with its reason)."""
    if passed:
        _logger.debug(
            "check passed: entity=%r row_id=%r field=%r check=%s",
            entity_name,
            row_id,
            field_name,
            check,
        )
    else:
        _logger.debug(
            "check failed: entity=%r row_id=%r field=%r check=%s reason=%s",
            entity_name,
            row_id,
            field_name,
            check,
            reason,
        )


async def _curate_field(
    *,
    semantic_gen: SemanticGenerator,
    entity_name: str,
    row_id: Any,
    row: dict,
    field_name: str,
    field_def: LLMField,
    related: dict[str, dict[str, Any]],
    validator: FieldValidator,
    deduplicator: SemanticDeduplicator,
    consistency_checker: ConsistencyChecker,
    max_retries: int,
    stats: _CurationStats,
) -> _FieldOutcome:
    """Run the three gates on one field, regenerating on failure up to ``max_retries``.

    Gates run cheapest-first and short-circuit: only after validation passes is the
    (more expensive) dedup embedding computed, and only after dedup passes is the
    consistency check run. Between failed attempts the field is regenerated in place;
    a regeneration that exhausts every provider leaves the value unchanged (the next
    attempt then re-fails validation), so the retry budget is still honoured.

    The value is inspected ``max_retries + 1`` times (the initial attempt plus one per
    regeneration), so ``regenerate_field`` runs at most ``max_retries`` times before
    the field is reported as failing and the row is discarded.
    """
    last_check = _CHECK_VALIDATION
    last_reason = "value is empty or blank"
    # Rejected value(s) so far, oldest first, fed back into each regeneration as
    # negative context.
    rejected_values: list[str] = []
    for attempt in range(max_retries + 1):
        value = row.get(field_name)
        validation = validator.validate(value, single_line=field_def.single_line)
        if not validation.ok:
            last_check, last_reason = _CHECK_VALIDATION, validation.reason or last_reason
            _log_check(entity_name, row_id, field_name, _CHECK_VALIDATION, False, last_reason)
        else:
            _log_check(entity_name, row_id, field_name, _CHECK_VALIDATION, True, None)
            assert isinstance(value, str)  # validation guarantees a non-blank string
            dedup = deduplicator.check(entity_name, field_name, value)
            if dedup.is_duplicate:
                last_check = _CHECK_DEDUP
                last_reason = (
                    f"near-duplicate of an earlier accepted value "
                    f"(cosine {dedup.similarity:.3f} > threshold {deduplicator.threshold})"
                )
                _log_check(entity_name, row_id, field_name, _CHECK_DEDUP, False, last_reason)
            else:
                _log_check(entity_name, row_id, field_name, _CHECK_DEDUP, True, None)
                consistency = consistency_checker.check(field_def, value, row, related)
                if attempt == 0:
                    stats.consistency_first_attempt_evaluated += 1
                    if not consistency.ok:
                        stats.consistency_first_attempt_failures += 1
                if consistency.ok:
                    _log_check(
                        entity_name, row_id, field_name, _CHECK_CONSISTENCY, True, None
                    )
                    return _FieldOutcome(ok=True, embedding=dedup.embedding)
                last_check = _CHECK_CONSISTENCY
                last_reason = consistency.reason or last_reason
                _log_check(
                    entity_name, row_id, field_name, _CHECK_CONSISTENCY, False, last_reason
                )

        if attempt < max_retries:
            # Record the just-rejected text for the next regeneration; only meaningful
            # strings are fed back (blank/None values carry no negative context).
            if isinstance(value, str) and value.strip():
                rejected_values.append(value)
            _logger.info(
                "regenerating field: entity=%r row_id=%r field=%r attempt %d of %d "
                "(last failure %s: %s)",
                entity_name,
                row_id,
                field_name,
                attempt + 1,
                max_retries,
                last_check,
                last_reason,
            )
            try:
                await semantic_gen.regenerate_field(
                    entity_name,
                    row,
                    field_name,
                    related,
                    attempt=attempt + 1,
                    rejected_values=rejected_values,
                    rejection_reason=last_reason,
                )
            except FieldGenerationError:
                # Providers exhausted for this regeneration; keep the old value so the
                # next attempt re-evaluates it.
                pass
    return _FieldOutcome(ok=False, check=last_check, reason=last_reason)


def _measure_diversity(
    analyzer: DiversityAnalyzer,
    schema: Schema,
    entity_name: str,
    accepted: list[dict],
) -> list[DiversityMetrics]:
    """Measure per-field diversity over the accepted rows of a batch."""
    metrics: list[DiversityMetrics] = []
    for field_name in _llm_field_order(schema, entity_name):
        values = [row[field_name] for row in accepted if isinstance(row.get(field_name), str)]
        if not values:
            continue
        metrics.append(analyzer.analyze(entity_name, field_name, values))
    return metrics


def _relation_targets(schema: Schema, entity_name: str) -> set[str]:
    """Return every entity ``entity_name`` reaches transitively through relations.

    These target entities must be present (fully generated) when the semantic layer
    resolves cross-relation context, so they are included in the scoped structural
    view passed to the generator. ``entity_name`` itself is excluded — its rows are
    supplied as the batch being filled.
    """
    seen: set[str] = set()
    stack = [entity_name]
    while stack:
        current = stack.pop()
        for rel in schema.entities[current].relations.values():
            if rel.entity not in seen:
                seen.add(rel.entity)
                stack.append(rel.entity)
    seen.discard(entity_name)
    return seen


async def _fill_batch(
    semantic_gen: SemanticGenerator,
    schema: Schema,
    entity_name: str,
    generated: GeneratedData,
    batch: list[dict],
    start_index: int,
    progress: ProgressEmitter = _noop_emitter,
) -> list[GenerationFailure]:
    """Fill one batch's ``llm`` fields, returning any per-field failures.

    The fast path fills the whole batch concurrently. Because the semantic generator
    raises on the first field that exhausts every provider, a failure there triggers
    a row-by-row retry so that *every* failing row is recorded and the succeeding
    rows are still filled — nothing is silently dropped.

    A ``row_generated`` progress event is emitted as each row's ``llm`` fields fill, so
    the UI can advance its per-entity bar during generation rather than only at batch end.
    """
    id_field = next(iter(schema.entities[entity_name].fields))

    def _on_row_filled(ename: str, row: dict) -> None:
        progress(
            ProgressEvent(EVENT_ROW_GENERATED, {"entity": ename, "row_id": row.get(id_field)})
        )

    targets = _relation_targets(schema, entity_name)
    scoped: GeneratedData = {name: generated[name] for name in targets}
    scoped[entity_name] = batch
    try:
        await semantic_gen.generate_all(scoped, on_row_filled=_on_row_filled)
        return []
    except FieldGenerationError:
        return await _fill_row_by_row(
            semantic_gen, schema, entity_name, generated, batch, targets, start_index,
            _on_row_filled,
        )


async def _fill_row_by_row(
    semantic_gen: SemanticGenerator,
    schema: Schema,
    entity_name: str,
    generated: GeneratedData,
    batch: list[dict],
    targets: set[str],
    start_index: int,
    on_row_filled: Callable[[str, dict], None] | None = None,
) -> list[GenerationFailure]:
    """Fill a batch one row at a time, collecting a failure per unfillable row."""
    target_view: GeneratedData = {name: generated[name] for name in targets}
    failures: list[GenerationFailure] = []
    for offset, row in enumerate(batch):
        scoped: GeneratedData = dict(target_view)
        scoped[entity_name] = [row]
        try:
            await semantic_gen.generate_all(scoped, on_row_filled=on_row_filled)
        except FieldGenerationError as exc:
            if exc.failure.entity != entity_name:
                continue
            failures.append(replace(exc.failure, row_index=start_index + offset))
    return failures
