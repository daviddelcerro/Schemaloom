"""End-to-end generation pipeline: schema in, curated files out.

One streaming loop, batch by batch: structural generation -> semantic ``llm`` fill ->
curation -> export of accepted rows only.

Rows of a batch fill concurrently. Each ``llm`` field is curated as soon as it is written,
before any field that quotes it: three gates, cheapest-first — validation -> dedup ->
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
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence, Union

from ._concurrency import gather_or_cancel
from ._events import ProgressEmitter, ProgressEvent
from ._events import noop_emitter as _noop_emitter
from .curation.consistency import ConsistencyChecker, RuleConsistencyChecker
from .curation.dedup import METHOD_LEXICAL, EmbeddingModel, SemanticDeduplicator
from .curation.diversity import DiversityAnalyzer, DiversityMetrics
from .curation.names import NameTally, known_words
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
from .schema.tables import TableSpec, build_tables
from .schema.types import ColumnType, derive_types

_DEFAULT_BATCH_SIZE = 50

# Core (always-available) formats. ``parquet``, ``hf`` and external ``sql`` databases are
# optional extras, imported lazily so this module never pulls pyarrow/datasets/sqlalchemy.
_CORE_EXPORTERS: dict[str, type[Exporter]] = {
    "jsonl": JsonlExporter,
    "csv": CsvExporter,
    "json": JsonArrayExporter,
}
# Formats whose columns are declared from the schema, not inferred from the rows.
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
    out_dir: Path, tables: Sequence[TableSpec], target: Union[str, None]
) -> Callable[[], Exporter]:
    """Return the factory for ``sql``: the standard library for a SQLite file, else SQLAlchemy."""
    path = sqlite_path(target) if target else None
    if not target or path is not None:
        return lambda: SQLiteExporter(out_dir, tables, path=path)
    try:
        from .exporters.sql import SQLExporter
    except ImportError as exc:  # sqlalchemy not installed
        raise ValueError(
            "writing to a database URL needs the 'sql' extra; install it with "
            '`pip install "schemaloom[sql]"`'
        ) from exc
    return lambda: SQLExporter(tables, url=target)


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

    if output_format == "sql":
        return _sql_exporter_factory(out_dir, build_tables(schema), output_target)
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
                for recurring in metric.recurring_names:
                    lines.append(
                        f"        name in {recurring.values}/{metric.count}: {recurring.name}"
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


class _RowDiscardedError(Exception):
    """A field used up its regenerations, which discards its row."""

    def __init__(self, field_name: str, check: str, reason: str) -> None:
        self.field, self.check, self.reason = field_name, check, reason
        super().__init__(reason)


@dataclass
class _RowState:
    """One row being completed; ``embeddings`` holds the fields accepted so far."""

    index: int
    row: dict
    related: dict[str, dict[str, Any]]
    embeddings: dict[str, Any] = field(default_factory=dict)
    skipped: set[str] = field(default_factory=set)
    discard: Optional[DiscardRecord] = None
    # The invented names each accepted field added to the run's tally, to take back if the
    # row is discarded.
    counted: dict[str, frozenset[str]] = field(default_factory=dict)


@dataclass
class _BatchResult:
    """What completing one batch produced; rows and embeddings keep the batch's order."""

    accepted: list[dict]
    discards: list[DiscardRecord] = field(default_factory=list)
    failures: list[GenerationFailure] = field(default_factory=list)
    embeddings: dict[str, list[Any]] = field(default_factory=dict)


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
            on-disk dataset, a SQLite file in ``output_dir``). Ignored by other formats. A
            database named here must not have any of the schema's tables.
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
            the schema has ``llm`` fields and the default model has no base URL to run on, or
            the database in ``output_target`` already has one of the tables.
        IntegrityViolationError: If a row breaks a constraint of its SQL table.
        ProvidersUnavailableError: If too many fields in a row find every provider down.
        NoParentRowsError: If curation kept no row of an entity that another one points at.
            Batches already exported stay on disk.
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
    own_provider: Optional[HTTPProvider] = None
    if provider is None:
        provider = own_provider = HTTPProvider()
        if has_llm_fields:
            own_provider.require_endpoint(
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

    # Both defaults compare texts with the same model, so diversity can use dedup's embeddings.
    share_embeddings = deduplicator is None and diversity_analyzer is None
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
        # Accepted rows by identifying value, grown as they are accepted. An entity cannot
        # relate to itself, so a batch never needs its own rows here.
        index = semantic_gen.relation_index(generated)
        async with AsyncExitStack() as stack:
            if own_provider is not None:
                await stack.enter_async_context(own_provider)
            exporter = stack.enter_context(make_exporter())
            semaphore = asyncio.Semaphore(provider_config.max_concurrency)
            curator = _Curator(
                semantic_gen=semantic_gen,
                schema=schema,
                validator=validator,
                deduplicator=deduplicator,
                consistency_checker=consistency_checker,
                max_retries=max_retries,
                semaphore=semaphore,
                stats=stats,
                progress=progress,
            )
            audits: list[asyncio.Task[list[PlausibilityFinding]]] = []
            stack.push_async_callback(_cancel_all, audits)
            for entity_name, batch in structural_gen.iter_batches(batch_size, accepted=generated):
                # Graceful cancellation at the batch boundary: never abandon a batch mid-write.
                if cancel_check():
                    _logger.info("cancellation requested; stopping after exported batches")
                    break
                start_index = rows_per_entity[entity_name]
                result = await curator.run_batch(entity_name, batch, index, start_index)
                accepted = result.accepted
                failures.extend(result.failures)
                discards.extend(result.discards)
                if entity_name not in parent_values:
                    parent_values[entity_name] = _parent_values(schema, entity_name, generated)
                diversity.extend(
                    _measure_diversity(
                        diversity_analyzer,
                        schema,
                        entity_name,
                        accepted,
                        parent_values[entity_name],
                        result.embeddings if share_embeddings else None,
                    )
                )

                # Audited after curation, on the rows actually shipping: auditing the bare
                # structural batch first would save nothing (the gate discards nothing, so
                # the text gets paid for either way) and would miss every contradiction
                # between a generated field and its own row — an issue marked `open`
                # carrying a resolution note, say. It only reports, so nothing waits for it
                # until the end of the run.
                if plausibility_checker is not None:
                    audits.append(
                        asyncio.create_task(
                            _audit(
                                plausibility_checker, semaphore, entity_name, accepted, start_index
                            )
                        )
                    )
                exporter.write(entity_name, accepted)
                generated[entity_name].extend(accepted)
                for name, rows in semantic_gen.relation_index({entity_name: accepted}).items():
                    index[name].update(rows)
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
                            "discarded": len(result.discards),
                        },
                    )
                )
            for findings in await asyncio.gather(*audits):
                plausibility.extend(findings)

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


def _prompt_of(schema: Schema, entity_name: str, field_name: str) -> str:
    """Return the prompt template of an ``llm`` field."""
    field_def = schema.entities[entity_name].fields[field_name]
    assert isinstance(field_def, LLMField)
    return field_def.prompt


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


@dataclass
class _Curator:
    """Writes and curates the ``llm`` fields of a batch, several rows at a time."""

    semantic_gen: SemanticGenerator
    schema: Schema
    validator: FieldValidator
    deduplicator: SemanticDeduplicator
    consistency_checker: ConsistencyChecker
    max_retries: int
    semaphore: asyncio.Semaphore
    stats: _CurationStats
    progress: ProgressEmitter = _noop_emitter
    # Names already used by the accepted values of each field, kept for the whole run so that
    # the next batch also hears about what the last one invented.
    names: dict[tuple[str, str], NameTally] = field(default_factory=dict)

    def _own_words(self, entity_name: str, state: _RowState, field_name: str) -> set[str]:
        """Return the words the schema gave a value: its row's, its relations' and its prompt's.

        The text may need them (the sender's name, a company the prompt is about) and they are not inventions, so they are
        neither counted as invented nor listed as names to avoid. The row's ``llm`` fields are
        left out, since what the model wrote is exactly what is being looked at.
        """
        written = set(_llm_field_order(self.schema, entity_name))
        values = [v for name, v in state.row.items() if name not in written]
        values += [v for row in state.related.values() for v in row.values()]
        values.append(_prompt_of(self.schema, entity_name, field_name))
        return known_words(v for v in values if v is not None)

    def _avoid_names(self, entity_name: str, state: _RowState, field_name: str) -> list[str]:
        """Return the invented names that other accepted values already use."""
        tally = self.names.get((entity_name, field_name))
        if tally is None:
            return []
        return tally.in_use(known=self._own_words(entity_name, state, field_name))

    async def run_batch(
        self,
        entity_name: str,
        batch: list[dict],
        index: dict[str, dict[Any, dict]],
        start_index: int,
    ) -> _BatchResult:
        """Complete every row of ``batch``, each one accepted or discarded on its own."""
        id_field = next(iter(self.schema.entities[entity_name].fields))
        if not _llm_field_order(self.schema, entity_name):
            # Structural-only entity: nothing to curate, but still report each row for preview.
            for row in batch:
                self.progress(_row_accepted_event(entity_name, row.get(id_field), row))
            return _BatchResult(accepted=list(batch))

        states = [
            _RowState(
                start_index + offset,
                row,
                self.semantic_gen.related_rows(entity_name, row, index),
            )
            for offset, row in enumerate(batch)
        ]
        outcomes = await gather_or_cancel(self._run_row(entity_name, s) for s in states)
        # A row the providers failed gets one more chance once the others are done, which may
        # outlast a brief outage. Fields it already has are kept.
        failed = [state for state, failure in zip(states, outcomes) if failure is not None]
        again = await gather_or_cancel(self._run_row(entity_name, s) for s in failed)
        for state, failure in zip(failed, again):
            if failure is not None:
                blank = "value is empty or blank"
                row_id = self._row_id(entity_name, state)
                _log_check(entity_name, row_id, failure.field, _CHECK_VALIDATION, False, blank)
                cause = _RowDiscardedError(failure.field, _CHECK_VALIDATION, blank)
                self._discard(entity_name, state, cause)

        kept = [state for state in states if state.discard is None]
        embeddings: dict[str, list[Any]] = {}
        for state in kept:
            for field_name, embedding in state.embeddings.items():
                embeddings.setdefault(field_name, []).append(embedding)
        return _BatchResult(
            accepted=[state.row for state in kept],
            discards=[state.discard for state in states if state.discard is not None],
            failures=[failure for failure in outcomes if failure is not None],
            embeddings=embeddings,
        )

    async def _run_row(self, entity_name: str, state: _RowState) -> Optional[GenerationFailure]:
        """Complete one row and report it; return the failure if the providers gave out."""
        row_id = self._row_id(entity_name, state)
        _logger.info("curating row: entity=%r row_id=%r", entity_name, row_id)
        try:
            await self._complete_fields(entity_name, state)
        except FieldGenerationError as exc:
            return exc.failure
        except _RowDiscardedError as exc:
            self._discard(entity_name, state, exc)
            return None
        self.progress(ProgressEvent(EVENT_ROW_GENERATED, {"entity": entity_name, "row_id": row_id}))
        self.progress(_row_accepted_event(entity_name, row_id, state.row))
        return None

    async def _complete_fields(self, entity_name: str, state: _RowState) -> None:
        """Write and curate the row's pending fields, each after the ones its prompt quotes."""
        fields = self.schema.entities[entity_name].fields
        names = _llm_field_order(self.schema, entity_name)
        settled = {name: asyncio.Event() for name in names}
        pending: list[str] = []
        for name in names:
            condition = fields[name].when
            if name in state.embeddings:
                settled[name].set()
            elif condition is not None and not condition.holds_for(state.row):
                # Not generated because it does not apply — that is not a failed value, so no
                # gate may judge it and no retry may try to fill it.
                if name not in state.skipped:
                    state.skipped.add(name)
                    self.semantic_gen.count_skipped(entity_name, name)
                settled[name].set()
            else:
                pending.append(name)

        async def complete(name: str) -> None:
            for ref in fields[name].context:
                if ref.relation is None and ref.field in settled:
                    await settled[ref.field].wait()
            await self._complete_field(entity_name, state, name)
            settled[name].set()

        await gather_or_cancel(complete(name) for name in pending)

    async def _complete_field(self, entity_name: str, state: _RowState, field_name: str) -> None:
        """Write one field and run the gates on it, regenerating up to ``max_retries`` times.

        Gates run cheapest-first and short-circuit: the dedup embedding is computed only after
        validation passes, consistency only after dedup passes. An accepted value is registered
        with the deduplicator at once, with no ``await`` in between, so two rows being written
        together cannot both keep the same text.

        Raises:
            FieldGenerationError: If no provider could write the field at all.
            _RowDiscardedError: If no attempt passed the gates.
        """
        row, row_id = state.row, self._row_id(entity_name, state)
        value = await self.semantic_gen.generate_field(
            entity_name,
            state.index,
            row,
            field_name,
            state.related,
            self.semaphore,
            avoid_names=self._avoid_names(entity_name, state, field_name),
        )
        # Rejected values so far, oldest first, fed back into each regeneration.
        rejected_values: list[str] = []
        attempt = 0
        while True:
            # The gates are plain computation. Let the call waiting for this one's turn go out
            # first, or the provider sits idle meanwhile.
            await asyncio.sleep(0)
            check, reason, embedding = self._judge(
                entity_name, state, field_name, value, first_attempt=attempt == 0
            )
            if not check:
                self.deduplicator.register(entity_name, field_name, embedding, value)
                tally = self.names.setdefault((entity_name, field_name), NameTally())
                state.counted[field_name] = tally.add(
                    value, known=self._own_words(entity_name, state, field_name)
                )
                state.embeddings[field_name] = embedding
                return
            if attempt == self.max_retries:
                break
            attempt += 1
            # Feed only meaningful strings back as negative context (a blank carries none).
            if value.strip():
                rejected_values.append(value)
            _logger.info(
                "regenerating field: entity=%r row_id=%r field=%r attempt %d of %d "
                "(last failure %s: %s)",
                entity_name,
                row_id,
                field_name,
                attempt,
                self.max_retries,
                check,
                reason,
            )
            try:
                value = await self.semantic_gen.regenerate_field(
                    entity_name,
                    row,
                    field_name,
                    state.related,
                    attempt=attempt,
                    rejected_values=rejected_values,
                    rejection_reason=reason,
                    semaphore=self.semaphore,
                    avoid_names=self._avoid_names(entity_name, state, field_name),
                )
            except FieldGenerationError:
                # Every provider already spent its own retries on this, and the value has not
                # changed, so another round would only fail the same way.
                break
        raise _RowDiscardedError(field_name, check, reason)

    def _judge(
        self,
        entity_name: str,
        state: _RowState,
        field_name: str,
        value: str,
        *,
        first_attempt: bool,
    ) -> tuple[str, str, Any]:
        """Run the gates on ``value``: ``(failed gate, reason, embedding)``, blank if it passed."""
        row_id = self._row_id(entity_name, state)
        field_def = self.schema.entities[entity_name].fields[field_name]

        def log(check: str, reason: Optional[str] = None) -> None:
            _log_check(entity_name, row_id, field_name, check, reason is None, reason)

        validation = self.validator.validate(
            value, single_line=field_def.single_line, field_name=field_name
        )
        if not validation.ok:
            reason = validation.reason or "value is empty or blank"
            log(_CHECK_VALIDATION, reason)
            return _CHECK_VALIDATION, reason, None
        log(_CHECK_VALIDATION)

        dedup = self.deduplicator.check(entity_name, field_name, value)
        if dedup.is_duplicate:
            reason = dedup.reason or (
                f"near-duplicate of an earlier accepted value "
                f"(cosine {dedup.similarity:.3f} > threshold {self.deduplicator.threshold})"
            )
            log(_CHECK_DEDUP, reason)
            return _CHECK_DEDUP, reason, None
        log(_CHECK_DEDUP)

        consistency = self.consistency_checker.check(field_def, value, state.row, state.related)
        if first_attempt:
            self.stats.consistency_first_attempt_evaluated += 1
            self.stats.consistency_first_attempt_failures += not consistency.ok
        if not consistency.ok:
            reason = consistency.reason or "inconsistent with the row"
            log(_CHECK_CONSISTENCY, reason)
            return _CHECK_CONSISTENCY, reason, None
        log(_CHECK_CONSISTENCY)
        return "", "", dedup.embedding

    def _discard(self, entity_name: str, state: _RowState, cause: _RowDiscardedError) -> None:
        """Record and report a discarded row, releasing the values it had accepted."""
        for field_name, embedding in state.embeddings.items():
            self.deduplicator.unregister(entity_name, field_name, embedding, state.row[field_name])
            self.names[(entity_name, field_name)].remove(state.counted[field_name])
        state.discard = DiscardRecord(
            entity=entity_name,
            row_id=self._row_id(entity_name, state),
            field=cause.field,
            check=cause.check,
            reason=cause.reason,
        )
        _logger.info(
            "curation discarded row: entity=%r row_id=%r field=%r check=%s reason=%s",
            entity_name,
            state.discard.row_id,
            cause.field,
            cause.check,
            cause.reason,
        )
        self.progress(
            ProgressEvent(
                EVENT_ROW_CURATED,
                {
                    "entity": entity_name,
                    "row_id": state.discard.row_id,
                    "accepted": False,
                    "field": cause.field,
                    "check": cause.check,
                    "reason": cause.reason,
                },
            )
        )

    def _row_id(self, entity_name: str, state: _RowState) -> Any:
        """Return the row's identifying value: its first declared field."""
        return state.row.get(next(iter(self.schema.entities[entity_name].fields)))


async def _audit(
    checker: PlausibilityChecker,
    semaphore: asyncio.Semaphore,
    entity_name: str,
    rows: list[dict],
    start_index: int,
) -> list[PlausibilityFinding]:
    """Audit one exported batch, taking a turn among the run's other calls."""
    async with semaphore:
        findings = await checker.check(entity_name, rows, start_index=start_index)
    for finding in findings:
        _logger.info(
            "implausible rows: entity=%r rows=%s reason=%s",
            finding.entity,
            list(finding.rows),
            finding.reason,
        )
    return findings


async def _cancel_all(tasks: Sequence[asyncio.Task[Any]]) -> None:
    """Stop whatever a failed run left in the background; finished tasks are unaffected."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def _measure_diversity(
    analyzer: DiversityAnalyzer,
    schema: Schema,
    entity_name: str,
    accepted: list[dict],
    parent_values: Sequence[object] = (),
    embeddings: Optional[dict[str, list[Any]]] = None,
) -> list[DiversityMetrics]:
    """Measure per-field diversity over the accepted rows of a batch.

    ``embeddings`` are the accepted values' own, per field and in row order, if they come from
    the analyzer's model; ``None`` has the analyzer compute them.
    """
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
            analyzer.analyze(
                entity_name,
                field_name,
                values,
                structural_values=structural_values,
                prompt=_prompt_of(schema, entity_name, field_name),
                **({} if embeddings is None else {"embeddings": embeddings[field_name]}),
            )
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
