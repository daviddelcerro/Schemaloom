"""End-to-end generation pipeline: schema in, curated files out.

One streaming loop, batch by batch: structural generation -> semantic ``llm`` fill ->
curation -> export of accepted rows only.

Curation runs three gates per ``llm`` field cheapest-first — validation -> dedup ->
consistency — failing fast on the first reject. A rejected field is regenerated on its own
up to ``provider_config.max_retries`` times; if it still fails, the whole row is discarded
and recorded (entity, row id, field, gate, reason). Diversity is measured per accepted
batch and reported, never a cause of rejection.

The semantic layer is async; this module drives it with :func:`asyncio.run`. Progress logs
through the module logger (silent until the app configures a handler): INFO marks rows
entering curation, regenerations, and discards; DEBUG adds per-gate pass/fail.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from ._events import ProgressEmitter, ProgressEvent
from ._events import noop_emitter as _noop_emitter
from .curation.consistency import ConsistencyChecker, RuleConsistencyChecker
from .curation.dedup import METHOD_LEXICAL, EmbeddingModel, SemanticDeduplicator
from .curation.diversity import DiversityAnalyzer, DiversityMetrics
from .curation.plausibility import (
    LLMPlausibilityChecker,
    PlausibilityChecker,
    PlausibilityFinding,
)
from .curation.validation import FieldValidator
from .exporters.base import Exporter
from .exporters.csv import CsvExporter
from .exporters.json_array import JsonArrayExporter
from .exporters.jsonl import JsonlExporter
from .exporters.sqlite import SQLiteExporter, sqlite_path
from .generators.llm import (
    FieldGenerationError,
    GenerationFailure,
    HTTPProvider,
    LLMGenerationConfig,
    LLMProvider,
    SemanticGenerator,
)
from .generators.structural import GeneratedData, StructuralGenerator
from .schema.loader import load_schema
from .schema.models import LLMField, Schema
from .schema.types import ColumnType, derive_types

_DEFAULT_BATCH_SIZE = 50

# Core (always-available) formats. ``parquet``, ``hf`` and external ``sql`` databases are
# optional extras, imported lazily so this module never pulls pyarrow/datasets/sqlalchemy.
_CORE_EXPORTERS: dict[str, type[Exporter]] = {
    "jsonl": JsonlExporter,
    "csv": CsvExporter,
    "json": JsonArrayExporter,
}
# Formats that get the schema-derived ``types=`` column-type map in their constructor.
_TYPED_FORMATS = ("parquet", "hf", "sql")
_KNOWN_FORMATS = tuple(_CORE_EXPORTERS) + _TYPED_FORMATS


def _load_typed_exporter(output_format: str) -> type[Exporter]:
    """Import a typed exporter class lazily, raising a clear error if its extra is missing."""
    if output_format == "parquet":
        try:
            from .exporters.parquet import ParquetExporter
        except ImportError as exc:  # pyarrow not installed
            raise ValueError(
                "output_format 'parquet' requires the 'parquet' extra; install it with "
                "`pip install schemaloom[parquet]`"
            ) from exc
        return ParquetExporter
    try:
        from .exporters.hf_datasets import HFExporter
    except ImportError as exc:  # datasets / huggingface_hub not installed
        raise ValueError(
            "output_format 'hf' requires the 'hf' extra; install it with "
            "`pip install schemaloom[hf]`"
        ) from exc
    return HFExporter


def _sql_exporter_factory(
    out_dir: Path, column_types: dict[str, dict[str, ColumnType]], target: Union[str, None]
) -> Callable[[], Exporter]:
    """Return the factory for ``sql``: the standard library for a SQLite file, else SQLAlchemy."""
    path = sqlite_path(target) if target else None
    if not target or path is not None:
        return lambda: SQLiteExporter(out_dir, column_types, path=path)
    try:
        from .exporters.sql import SQLExporter
    except ImportError as exc:  # sqlalchemy not installed
        raise ValueError(
            "writing to a database URL needs the 'sql' extra; install it with "
            '`pip install "schemaloom[sql]"`'
        ) from exc
    return lambda: SQLExporter(column_types, url=target)


def _build_exporter_factory(
    output_format: str,
    out_dir: Path,
    schema: Schema,
    *,
    seed: Union[int, None],
    provider_config: LLMGenerationConfig,
    output_target: Union[str, None] = None,
) -> Callable[[], Exporter]:
    """Return a zero-arg factory that builds the exporter for ``output_format``.

    Core formats take only the output directory; typed formats also get the derived
    column-type map (``hf`` additionally gets card metadata), derived only when selected.
    ``output_target`` names the destination of a publishing format (``hf`` Hub repo, ``sql``
    database URL) and is ignored by the rest.
    """
    if output_format in _CORE_EXPORTERS:
        core_cls = _CORE_EXPORTERS[output_format]
        return lambda: core_cls(out_dir)

    column_types: dict[str, dict[str, ColumnType]] = derive_types(schema)
    if output_format == "sql":
        return _sql_exporter_factory(out_dir, column_types, output_target)
    typed_cls = _load_typed_exporter(output_format)
    if output_format == "parquet":
        return lambda: typed_cls(out_dir, column_types)
    card_metadata = {
        "schema": schema.name,
        "seed": seed if seed is not None else schema.seed,
        "provider": provider_config.provider,
        "model": provider_config.model,
    }
    return lambda: typed_cls(
        out_dir, column_types, repo_id=output_target, card_metadata=card_metadata
    )


_logger = logging.getLogger(__name__)

# The curation gates, cheapest-first; also the vocabulary for the discard breakdown.
_CHECK_VALIDATION = "validation"
_CHECK_DEDUP = "dedup"
_CHECK_CONSISTENCY = "consistency"

# Progress event types the pipeline emits. Plain strings (not an enum) to keep this module
# framework-agnostic; ``runs.py`` maps them onto its typed ``RunEvent`` vocabulary. The
# event/emitter types live in ``schemaloom._events`` and are re-exported here.
EVENT_BATCH_PROGRESS = "batch_progress"
EVENT_ROW_CURATED = "row_curated"
EVENT_ROW_GENERATED = "row_generated"
EVENT_CURATION_DEGRADED = "curation_degraded"

_DEGRADED_MESSAGE = (
    "degraded curation: the 'embeddings' extra is not installed, so dedup and diversity "
    "compare wording, not meaning, and paraphrases go unnoticed; install it with "
    "`pip install schemaloom[embeddings]`"
)

# A cancellation probe, checked between batches. The default never cancels.
CancelCheck = Callable[[], bool]


def _never_cancel() -> bool:
    """Default cancellation probe: never requests cancellation."""
    return False


def _row_accepted_event(entity_name: str, row_id: Any, row: dict) -> ProgressEvent:
    """Build the progress event for a row that passed curation (or needed none).

    The full row is included so a consumer can preview without a second fetch.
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
        row_id: The row's identifying value (its first declared field).
        field: The ``llm`` field whose final failure caused the discard.
        check: Which gate failed last — ``"validation"``, ``"dedup"`` or ``"consistency"``.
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
        output_dir: Directory the per-entity output files were written to.
        rows_requested: Rows asked for per entity (the schema's ``count``).
        rows_per_entity: Rows delivered (accepted and exported) per entity.
        failures: One entry per ``llm`` field that exhausted every provider (distinct from
            ``discards``, which are quality rejections).
        discards: One entry per row curation discarded after exhausting retries.
        diversity: Per accepted ``(entity, field)`` batch diversity metrics; informational.
        plausibility: Rows flagged as impossible combinations by the plausibility gate;
            informational and empty unless the gate was enabled — no row is ever discarded
            for it.
        skipped_by_condition: Rows where a ``when`` condition left an ``llm`` field unset,
            as ``{entity: {field: count}}``. Each one is an LLM call not made.
        similarity_method: How dedup and diversity compared texts: ``"embeddings"``, or
            ``"lexical"`` on the degraded fallback. ``None`` when the schema has no ``llm``
            fields, so nothing was compared.
        consistency_first_attempt_evaluated: ``llm`` field values that reached the
            consistency gate on their first attempt (the failure-rate denominator).
        consistency_first_attempt_failures: How many of those failed consistency.
    """

    output_dir: Path
    rows_requested: dict[str, int]
    rows_per_entity: dict[str, int]
    failures: list[GenerationFailure] = field(default_factory=list)
    discards: list[DiscardRecord] = field(default_factory=list)
    diversity: list[DiversityMetrics] = field(default_factory=list)
    plausibility: list[PlausibilityFinding] = field(default_factory=list)
    skipped_by_condition: dict[str, dict[str, int]] = field(default_factory=dict)
    similarity_method: Optional[str] = None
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
        """Fraction of first-attempt field values that failed consistency.

        ``None`` when nothing reached the gate on its first attempt.
        """
        if self.consistency_first_attempt_evaluated == 0:
            return None
        return self.consistency_first_attempt_failures / self.consistency_first_attempt_evaluated

    def never_applicable_fields(self) -> list[tuple[str, str]]:
        """Return the ``(entity, field)`` pairs whose ``when`` condition matched no row.

        A condition can be correct and still never fire in a short run — a status weighted
        0.15 misses eight rows about a quarter of the time. The column then comes out empty
        everywhere, which is a true statement of the data and a very easy one to mistake for
        a broken field, so it is named rather than left as a zero among other numbers.

        Returns:
            One pair per field that was skipped on every delivered row, in schema order.
        """
        return [
            (entity_name, field_name)
            for entity_name, fields in self.skipped_by_condition.items()
            for field_name, skipped in fields.items()
            if skipped >= self.rows_per_entity.get(entity_name, 0) > 0
        ]

    def discards_by_check(self, entity: Optional[str] = None) -> dict[str, int]:
        """Count discards per failing gate, optionally scoped to one entity.

        Args:
            entity: Restrict the count to this entity; ``None`` counts every entity.

        Returns:
            Gate name to discard count; gates with no discards are omitted.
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
        if self.similarity_method == METHOD_LEXICAL:
            lines.append(f"  WARNING: {_DEGRADED_MESSAGE}")
        if self.failures:
            lines.append(f"  generation failures (providers exhausted): {self.failure_count}")
        rate = self.consistency_first_attempt_failure_rate
        if rate is not None:
            lines.append(
                f"  consistency (first attempt): "
                f"{self.consistency_first_attempt_failures}/"
                f"{self.consistency_first_attempt_evaluated} fields failed ({rate:.1%})"
            )
        never_applicable = set(self.never_applicable_fields())
        for entity_name, fields in self.skipped_by_condition.items():
            delivered = self.rows_per_entity.get(entity_name, 0)
            for field_name, skipped in fields.items():
                marker = (
                    "  <-- no row met the condition"
                    if (entity_name, field_name) in never_applicable
                    else ""
                )
                lines.append(
                    f"  {entity_name}.{field_name}: {delivered - skipped}/{delivered} "
                    f"generated, {skipped} did not apply (when condition){marker}"
                )
        if self.plausibility:
            rows_flagged = len({(f.entity, r) for f in self.plausibility for r in f.rows})
            lines.append(f"  plausibility: {rows_flagged} row(s) flagged, not discarded:")
            for finding in self.plausibility:
                positions = ", ".join(f"#{r}" for r in finding.rows)
                lines.append(f"      {finding.entity} [{positions}]: {finding.reason}")
        flagged = [m for m in self.diversity if m.low_diversity]
        if self.diversity:
            lines.append("  diversity (mean pairwise cosine similarity):")
            for metric in self.diversity:
                flag = "  LOW-DIVERSITY" if metric.low_diversity else ""
                lines.append(
                    f"      {metric.entity}.{metric.field}: mean={metric.mean_similarity:.3f} "
                    f"median={metric.median_similarity:.3f} (n={metric.count}){flag}"
                )
                for phrase in metric.repeated_phrases:
                    lines.append(
                        f'        repeated in {phrase.values}/{metric.count}: "{phrase.phrase}"'
                    )
        if flagged:
            lines.append(f"  {len(flagged)} low-diversity batch(es) flagged for review")
        repetitive = [m for m in self.diversity if m.repetitive]
        if repetitive:
            lines.append(
                f"  {len(repetitive)} batch(es) reuse a phrase cosine similarity does not catch"
            )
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
    """Mutable curation counters accumulated across a run's batches."""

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
    output_target: Union[str, None] = None,
    validator: Union[FieldValidator, None] = None,
    deduplicator: Union[SemanticDeduplicator, None] = None,
    consistency_checker: Union[ConsistencyChecker, None] = None,
    diversity_analyzer: Union[DiversityAnalyzer, None] = None,
    embedding_model: Union[EmbeddingModel, None] = None,
    check_plausibility: bool = False,
    plausibility_checker: Union[PlausibilityChecker, None] = None,
    progress: ProgressEmitter = _noop_emitter,
    cancel_check: CancelCheck = _never_cancel,
) -> GenerationSummary:
    """Generate a curated dataset from a schema file and write it to disk.

    Args:
        schema_path: Path to the YAML/JSON schema file.
        output_dir: Directory for the per-entity output files (created if missing).
        seed: Overrides the schema's ``seed`` for structural generation.
        row_overrides: Per-entity ``count`` overrides applied after load; each must be a
            positive integer naming an existing entity. Unlisted entities keep their count.
        provider_config: LLM provider/model, fallback chain, temperature, concurrency/retry
            knobs. ``max_retries`` is also the per-field curation-regeneration budget.
        provider: The :class:`~schemaloom.generators.llm.LLMProvider` to call; defaults to the
            built-in HTTP provider (tests inject a stub).
        batch_size: Rows per structural/semantic/curation/export batch. Must be positive.
        output_format: Export format: ``"jsonl"`` (default), ``"csv"``, ``"json"``,
            ``"parquet"``, ``"hf"``, or ``"sql"``.
        output_target: Destination for a publishing format — a Hub repo (``owner/name``)
            for ``"hf"``, a SQLAlchemy URL for ``"sql"``. ``None`` keeps both local (an
            on-disk dataset, a SQLite file in ``output_dir``). Ignored by other formats.
        validator: Field validator. Defaults to :class:`FieldValidator`.
        deduplicator: Semantic deduplicator over ``embedding_model`` by default.
        consistency_checker: Defaults to :class:`RuleConsistencyChecker`.
        diversity_analyzer: Diversity analyzer over ``embedding_model`` by default.
        embedding_model: Shared model for the default dedup/diversity components; ``None``
            uses the default one, loaded at most once. Ignored for a component passed in
            explicitly.
        check_plausibility: Audit each structural batch for impossible field combinations
            (one extra LLM call per batch). Findings are reported in the summary; no row is
            ever discarded for them.
        plausibility_checker: The checker to audit with; defaults to an LLM one built from
            ``provider_config``. Passing one enables the gate regardless of
            ``check_plausibility`` (tests inject a stub).
        progress: Optional emitter called per curated row and exported batch, additive to
            logging. Defaults to a no-op; the run-lifecycle layer supplies a real one.
        cancel_check: Predicate polled before each batch; ``True`` stops gracefully, keeping
            exported batches and returning partial counts. Defaults to never cancelling.

    Returns:
        A :class:`GenerationSummary` with per-entity requested/delivered counts, the
        discard breakdown, generation failures, and diversity metrics.

    Raises:
        FileNotFoundError: If ``schema_path`` does not exist.
        SchemaValidationError: If the schema fails to load or validate.
        ValueError: If ``batch_size`` is not positive, ``output_format`` is unknown, or a
            ``row_overrides`` entry names an unknown entity or a non-positive count. Also if
            the schema has ``llm`` fields and the default model has no base URL to run on.
    """
    if output_format not in _KNOWN_FORMATS:
        raise ValueError(
            f"unknown output_format {output_format!r}; known formats: "
            f"{', '.join(_KNOWN_FORMATS)}"
        )
    schema = load_schema(schema_path)
    _apply_row_overrides(schema, row_overrides)
    structural_gen = StructuralGenerator(schema, seed=seed)
    has_llm_fields = any(_llm_field_order(schema, name) for name in schema.entities)
    if provider is None and has_llm_fields:
        HTTPProvider().require_endpoint(
            provider_config.provider, provider_config.model, provider_config.api_base
        )
    semantic_gen = SemanticGenerator(schema, provider_config, provider)
    out_dir = Path(output_dir)
    make_exporter = _build_exporter_factory(
        output_format,
        out_dir,
        schema,
        seed=seed,
        provider_config=provider_config,
        output_target=output_target,
    )

    validator = validator if validator is not None else FieldValidator()
    deduplicator = (
        deduplicator if deduplicator is not None else SemanticDeduplicator(model=embedding_model)
    )
    consistency_checker = (
        consistency_checker if consistency_checker is not None else RuleConsistencyChecker()
    )
    diversity_analyzer = (
        diversity_analyzer
        if diversity_analyzer is not None
        else DiversityAnalyzer(model=embedding_model)
    )
    if plausibility_checker is None and check_plausibility:
        plausibility_checker = LLMPlausibilityChecker(
            provider_config, provider, schema_name=schema.name
        )
    max_retries = provider_config.max_retries

    similarity_method: Optional[str] = None
    if has_llm_fields:
        methods = {deduplicator.similarity_method, diversity_analyzer.similarity_method}
        similarity_method = METHOD_LEXICAL if METHOD_LEXICAL in methods else methods.pop()
        if similarity_method == METHOD_LEXICAL:
            _logger.warning(_DEGRADED_MESSAGE)
            progress(
                ProgressEvent(
                    EVENT_CURATION_DEGRADED,
                    {
                        "similarity_method": similarity_method,
                        "gates": ["dedup", "diversity"],
                        "message": _DEGRADED_MESSAGE,
                    },
                )
            )

    rows_requested = {name: entity.count for name, entity in schema.entities.items()}
    rows_per_entity: dict[str, int] = {name: 0 for name in schema.entities}
    # Rows through curation (accepted OR discarded), so the progress bar advances per batch
    # even on entities that discard a lot; rows_per_entity counts only accepted rows.
    rows_processed: dict[str, int] = {name: 0 for name in schema.entities}
    failures: list[GenerationFailure] = []
    discards: list[DiscardRecord] = []
    diversity: list[DiversityMetrics] = []
    plausibility: list[PlausibilityFinding] = []
    stats = _CurationStats()

    async def _run() -> None:
        generated: GeneratedData = {name: [] for name in schema.entities}
        # Relation targets are complete before their children generate, so each entity's
        # parent vocabulary is computed once and reused across its batches.
        parent_values: dict[str, list[object]] = {}
        with make_exporter() as exporter:
            for entity_name, batch in structural_gen.iter_batches(batch_size):
                # Graceful cancellation at the batch boundary: never abandon a batch mid-write.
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
                if entity_name not in parent_values:
                    parent_values[entity_name] = _parent_values(schema, entity_name, generated)
                diversity.extend(
                    _measure_diversity(
                        diversity_analyzer,
                        schema,
                        entity_name,
                        accepted,
                        parent_values[entity_name],
                    )
                )

                # Audited after curation, on the rows actually shipping: auditing the bare
                # structural batch first would save nothing (the gate discards nothing, so
                # the text gets paid for either way) and would miss every contradiction
                # between a generated field and its own row — an issue marked `open`
                # carrying a resolution note, say.
                if plausibility_checker is not None:
                    batch_findings = await plausibility_checker.check(
                        entity_name, accepted, start_index=start_index
                    )
                    for finding in batch_findings:
                        _logger.info(
                            "implausible rows: entity=%r rows=%s reason=%s",
                            finding.entity,
                            list(finding.rows),
                            finding.reason,
                        )
                    plausibility.extend(batch_findings)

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
    summary = GenerationSummary(
        output_dir=out_dir,
        rows_requested=rows_requested,
        rows_per_entity=rows_per_entity,
        failures=failures,
        discards=discards,
        diversity=diversity,
        plausibility=plausibility,
        skipped_by_condition=_skipped_by_entity(semantic_gen.skipped),
        similarity_method=similarity_method,
        consistency_first_attempt_evaluated=stats.consistency_first_attempt_evaluated,
        consistency_first_attempt_failures=stats.consistency_first_attempt_failures,
    )
    for entity_name, field_name in summary.never_applicable_fields():
        _logger.warning(
            "condition never met: entity=%r field=%r — no row satisfied its 'when', so the "
            "column is empty everywhere",
            entity_name,
            field_name,
        )
    return summary


def _skipped_by_entity(skipped: dict[tuple[str, str], int]) -> dict[str, dict[str, int]]:
    """Regroup the generator's ``(entity, field) -> count`` tally by entity, for the summary."""
    grouped: dict[str, dict[str, int]] = {}
    for (entity_name, field_name), count in skipped.items():
        grouped.setdefault(entity_name, {})[field_name] = count
    return grouped


def _apply_row_overrides(schema: Schema, row_overrides: Union[dict[str, int], None]) -> None:
    """Replace per-entity ``count`` values from ``row_overrides`` in place, validating each.

    Applies the same positivity rule the schema enforces at load time.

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

    Rows are curated in order so an accepted row is registered with the deduplicator before
    a later row in the same batch is checked against it.
    """
    entity = schema.entities[entity_name]
    id_field = next(iter(entity.fields))
    llm_fields = _llm_field_order(schema, entity_name)
    if not llm_fields:
        # Structural-only entity: nothing to curate, but still report each row for preview.
        for row in batch:
            progress(_row_accepted_event(entity_name, row.get(id_field), row))
        return list(batch), []

    # Index target relations plus this entity's rows so far and the batch, so cross-relation
    # context resolves for every row being curated.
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
                value = row.get(field_name)
                deduplicator.register(
                    entity_name, field_name, embedding, value if isinstance(value, str) else ""
                )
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
        if field_def.when is not None and not field_def.when.holds_for(row):
            # Not generated because it does not apply — that is not a failed value, so no
            # gate may judge it and no retry may try to fill it.
            continue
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
    """Log one gate's result: a pass at DEBUG, a rejection at INFO with its reason.

    The levels are deliberately different. Passes are the common case and would drown a run
    at INFO; a rejection is the thing anyone reading a log is looking for, and leaving it at
    DEBUG meant a normal run recorded no evidence of why any value was refused.
    """
    if passed:
        _logger.debug(
            "check passed: entity=%r row_id=%r field=%r check=%s",
            entity_name,
            row_id,
            field_name,
            check,
        )
    else:
        _logger.info(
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

    Gates run cheapest-first and short-circuit: dedup embedding is computed only after
    validation passes, consistency only after dedup passes. The field is regenerated in
    place between failed attempts; an exhausted regeneration leaves the value unchanged.
    The value is inspected ``max_retries + 1`` times, so ``regenerate_field`` runs at most
    ``max_retries`` times before the row is discarded.
    """
    last_check = _CHECK_VALIDATION
    last_reason = "value is empty or blank"
    # Rejected value(s) so far, oldest first, fed back into each regeneration.
    rejected_values: list[str] = []
    for attempt in range(max_retries + 1):
        value = row.get(field_name)
        validation = validator.validate(
            value, single_line=field_def.single_line, field_name=field_name
        )
        if not validation.ok:
            last_check, last_reason = _CHECK_VALIDATION, validation.reason or last_reason
            _log_check(entity_name, row_id, field_name, _CHECK_VALIDATION, False, last_reason)
        else:
            _log_check(entity_name, row_id, field_name, _CHECK_VALIDATION, True, None)
            assert isinstance(value, str)  # validation guarantees a non-blank string
            dedup = deduplicator.check(entity_name, field_name, value)
            if dedup.is_duplicate:
                last_check = _CHECK_DEDUP
                last_reason = dedup.reason or (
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
                    _log_check(entity_name, row_id, field_name, _CHECK_CONSISTENCY, True, None)
                    return _FieldOutcome(ok=True, embedding=dedup.embedding)
                last_check = _CHECK_CONSISTENCY
                last_reason = consistency.reason or last_reason
                _log_check(entity_name, row_id, field_name, _CHECK_CONSISTENCY, False, last_reason)

        if attempt < max_retries:
            # Feed only meaningful strings back as negative context (blank/None carry none).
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
                # Providers exhausted; keep the old value so the next attempt re-evaluates it.
                pass
    return _FieldOutcome(ok=False, check=last_check, reason=last_reason)


def _measure_diversity(
    analyzer: DiversityAnalyzer,
    schema: Schema,
    entity_name: str,
    accepted: list[dict],
    parent_values: Sequence[object] = (),
) -> list[DiversityMetrics]:
    """Measure per-field diversity over the accepted rows of a batch."""
    llm_fields = set(_llm_field_order(schema, entity_name))
    # What the rows already say. A phrase built from these words is the schema being
    # honoured (two issues of one project naming that project), not the model repeating
    # itself, so the repetition metric ignores it.
    structural_values = [
        value
        for row in accepted
        for name, value in row.items()
        if name not in llm_fields and value is not None
    ]
    structural_values.extend(parent_values)

    metrics: list[DiversityMetrics] = []
    for field_name in _llm_field_order(schema, entity_name):
        values = [row[field_name] for row in accepted if isinstance(row.get(field_name), str)]
        if not values:
            continue
        metrics.append(
            analyzer.analyze(entity_name, field_name, values, structural_values=structural_values)
        )
    return metrics


def _parent_values(schema: Schema, entity_name: str, generated: GeneratedData) -> list[object]:
    """Every value of every entity ``entity_name`` relates to, for phrase exclusion.

    Deliberately not resolved per row: a superset only makes the repetition metric more
    conservative, and relation targets are complete before their children generate, so this
    is computed once per entity instead of once per row.
    """
    return [
        value
        for relation in schema.entities[entity_name].relations.values()
        for row in generated.get(relation.entity, ())
        for value in row.values()
        if value is not None
    ]


def _relation_targets(schema: Schema, entity_name: str) -> set[str]:
    """Return every entity ``entity_name`` reaches transitively through relations.

    These must be fully generated for cross-relation context resolution. ``entity_name``
    itself is excluded — its rows are supplied as the batch being filled.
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

    The fast path fills the whole batch concurrently; since the generator raises on the
    first field to exhaust every provider, a failure falls back to a row-by-row retry so
    every failing row is recorded and the rest still fill. Emits a ``row_generated`` event
    per filled row so the UI can advance during generation.
    """
    id_field = next(iter(schema.entities[entity_name].fields))

    def _on_row_filled(ename: str, row: dict) -> None:
        progress(ProgressEvent(EVENT_ROW_GENERATED, {"entity": ename, "row_id": row.get(id_field)}))

    targets = _relation_targets(schema, entity_name)
    scoped: GeneratedData = {name: generated[name] for name in targets}
    scoped[entity_name] = batch
    try:
        await semantic_gen.generate_all(scoped, on_row_filled=_on_row_filled)
        return []
    except FieldGenerationError:
        return await _fill_row_by_row(
            semantic_gen,
            schema,
            entity_name,
            generated,
            batch,
            targets,
            start_index,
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
