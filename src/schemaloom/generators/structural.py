"""Deterministic generation of every non-``llm`` field of a validated schema.

Produces ``faker`` fields, ``rule`` fields (distribution-sampled or derived), and
relations (foreign key referencing an already-generated target row). ``llm`` fields are
left ``None`` at their declared position for the later semantic stage.

Determinism is a hard requirement: same schema + seed give byte-identical output. Each
entity/field/relation gets an independent stream keyed by name — SHA-256 of
``(seed, entity_name, field_name)`` into a :class:`numpy.random.SeedSequence` — so adding
a field never perturbs existing fields.

Foreign-key convention: a relation stores the target row's *identifying value*, the value
of the target entity's **first declared field**. The DSL has no explicit primary key yet.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any

import numpy as np
from faker import Faker
from faker.exceptions import UnsupportedFeature

from ..schema.formula import FormulaError, coerce
from ..schema.models import (
    CategoricalRule,
    DatetimeRule,
    DerivedRule,
    EntityDef,
    FakerField,
    LLMField,
    NormalRule,
    Schema,
    UniformRule,
)
from ..schema.tables import is_nullable

GeneratedData = dict[str, list[dict[str, Any]]]
"""Structural output: entity name -> list of row dicts."""

DerivationFn = Callable[[Mapping[str, Any], Sequence[str], Faker], Any]
"""A derivation function: ``(row, from_fields, faker) -> value``."""

# Relative weight of ``hours_peak`` hours versus all other hours.
_PEAK_HOUR_WEIGHT = 6.0

# Draws before giving up on a Faker field that must have a value.
_MAX_EMPTY_DRAWS = 10

_UINT64_MASK = 0xFFFFFFFFFFFFFFFF


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class GeneratorConfigError(ValueError):
    """Base class for structural-generator misconfiguration detected at build time."""


class UnknownProviderError(GeneratorConfigError):
    """Raised when a ``faker`` field names a provider Faker does not expose."""


class UnknownDerivationError(GeneratorConfigError):
    """Raised when a ``derived`` field has no matching registered derivation."""


class DerivationTypeError(GeneratorConfigError):
    """Raised when a derivation returns a value that does not match the declared ``dtype``."""


class FormulaEvaluationError(GeneratorConfigError):
    """Raised when a ``formula`` cannot be computed for a row (e.g. a division by zero)."""


class UnsatisfiableConstraintError(GeneratorConfigError):
    """Raised when a relation constraint (e.g. ``!=``) can never be satisfied."""


class EmptyValueError(GeneratorConfigError):
    """Raised when a Faker field that must have a value keeps coming out empty."""


class InvalidIdentifierError(GeneratorConfigError):
    """Raised when the field that foreign keys point at repeats or is empty."""


class NoParentRowsError(GeneratorConfigError):
    """Raised when curation kept no row of an entity that another one points at."""


# ---------------------------------------------------------------------------
# Derivation registry
# ---------------------------------------------------------------------------

_DERIVATIONS: dict[str, DerivationFn] = {}


def register_derivation(name: str, fn: DerivationFn) -> None:
    """Register a derivation function under ``name`` (the derived field's name in the schema).

    Args:
        name: The registry key (equal to the derived field's name in the schema).
        fn: The derivation callable ``(row, from_fields, faker) -> value``.
    """
    _DERIVATIONS[name] = fn


def _cast_derived(value: Any, dtype: str, ename: str, fname: str) -> Any:
    """Return ``value`` as a plain Python value of ``dtype``; ``None`` is always allowed.

    Only lossless conversions are made (a whole number to ``float``, a NumPy scalar to its
    Python type). Anything else is a bug in the derivation, and is reported here with the
    field's name rather than by an exporter after the text has been generated.

    Raises:
        DerivationTypeError: If ``value`` is of another type.
    """
    if isinstance(value, np.generic):
        value = value.item()
    try:
        return coerce(value, dtype)
    except TypeError:
        raise DerivationTypeError(
            f"Entity {ename!r}, field {fname!r}: the derivation returned {value!r} "
            f"({type(value).__name__}), but the field declares dtype {dtype!r}"
        ) from None


def missing_derivations(schema: Schema) -> list[dict[str, str]]:
    """Return the ``derived`` fields that nothing can compute in this process.

    They are not schema errors: a Python caller may register the derivation later.

    Args:
        schema: A validated schema.

    Returns:
        One ``{"entity", "field", "message"}`` record per field with neither a ``formula`` nor
        a registered derivation.
    """
    return [
        {
            "entity": ename,
            "field": fname,
            "message": (
                f"no derivation is registered under the field name {fname!r} (registered: "
                f"{', '.join(sorted(_DERIVATIONS))}), so it cannot be generated. Replace 'from' "
                "with a 'formula' over fields of the same row, such as 'price * quantity', or "
                "generate from Python after calling "
                f"schemaloom.generators.register_derivation({fname!r}, fn)"
            ),
        }
        for ename, entity in schema.entities.items()
        for fname, field in entity.fields.items()
        if isinstance(field, DerivedRule) and field.formula is None and fname not in _DERIVATIONS
    ]


def unsatisfiable_constraints(schema: Schema) -> list[dict[str, str]]:
    """Return the ``!=`` relations whose target has too few rows to give two different ones.

    Args:
        schema: A validated schema.

    Returns:
        One ``{"entity", "field", "message"}`` record per relation, named in ``field``.
    """
    problems = []
    for ename, entity in schema.entities.items():
        for rname, rel in entity.relations.items():
            if rel.constraint is None or rel.constraint.op != "!=":
                continue
            other = rel.constraint.other
            if entity.relations[other].entity != rel.entity:
                continue  # differing targets can never be equal: trivially satisfiable
            count = schema.entities[rel.entity].count
            if count < 2:
                problems.append(
                    {
                        "entity": ename,
                        "field": rname,
                        "message": (
                            f"it must differ from relation {other!r} (constraint "
                            f"{rel.constraint.raw!r}), but target entity {rel.entity!r} has only "
                            f"{count} row(s), so the constraint cannot be satisfied"
                        ),
                    }
                )
    return problems


def _is_referenced(schema: Schema, entity_name: str) -> bool:
    """Return whether a relation points at the entity."""
    return any(
        rel.entity == entity_name
        for entity in schema.entities.values()
        for rel in entity.relations.values()
    )


def repeating_identifiers(schema: Schema) -> list[dict[str, str]]:
    """Return the identifiers that foreign keys point at and that have fewer values than rows.

    Only a categorical has a known number of values; others are checked as they are drawn.

    Args:
        schema: A validated schema.

    Returns:
        One ``{"entity", "field", "message"}`` record per identifier.
    """
    problems = []
    for ename, entity in schema.entities.items():
        fname, field = next(iter(entity.fields.items()))
        if not isinstance(field, CategoricalRule) or not _is_referenced(schema, ename):
            continue
        values = {choice for choice, weight in zip(field.choices, field.weights) if weight > 0}
        if len(values) < entity.count:
            problems.append(
                {
                    "entity": ename,
                    "field": fname,
                    "message": (
                        f"foreign keys point at this field to identify the row, but it has "
                        f"{len(values)} possible value(s) for {entity.count} rows. Put a field "
                        "with unique values first, such as the Faker provider 'uuid4'"
                    ),
                }
            )
    return problems


def generation_problems(schema: Schema) -> list[dict[str, str]]:
    """Return what would stop a run of this schema, though the schema itself is valid.

    They are not schema errors because the caller can still solve them: by registering a
    derivation, or by asking for another number of rows.

    Args:
        schema: A validated schema.

    Returns:
        One ``{"entity", "field", "message"}`` record per problem.
    """
    return [
        *missing_derivations(schema),
        *unsatisfiable_constraints(schema),
        *repeating_identifiers(schema),
    ]


def _slugify_name(value: str) -> str:
    """Return a lowercase, accent-free, dot-joined slug (``"Ana García"`` -> ``"ana.garcia"``)."""
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    parts = [part for part in re.split(r"[^a-z0-9]+", ascii_only) if part]
    return ".".join(parts)


def derive_email(row: Mapping[str, Any], from_fields: Sequence[str], fake: Faker) -> str:
    """Derive a plausible personal email from a name-like source field.

    Local part is a deterministic slug of ``from_fields[0]``; domain comes from Faker's
    ``free_email_domain`` (a personal, not corporate, address).

    Args:
        row: The partially generated row, providing the source field's value.
        from_fields: The declared source fields; ``from_fields[0]`` is the name.
        fake: A seeded Faker instance used for the domain.

    Returns:
        An email address such as ``"ana.garcia@gmail.com"``.
    """
    source = str(row[from_fields[0]])
    local = _slugify_name(source) or "user"
    return f"{local}@{fake.free_email_domain()}"


register_derivation("email", derive_email)


# ---------------------------------------------------------------------------
# Seed derivation helpers
# ---------------------------------------------------------------------------


def _child_seed_sequence(base_seed: int, *keys: str) -> np.random.SeedSequence:
    """Return an independent seed sequence keyed (via SHA-256) by ``base_seed`` and ``keys``.

    Depends only on the names passed, never on declaration order.
    """
    digest = hashlib.sha256("::".join(keys).encode("utf-8")).digest()
    key_int = int.from_bytes(digest[:8], "big")
    return np.random.SeedSequence([base_seed & _UINT64_MASK, key_int])


def _seed_int(seq: np.random.SeedSequence) -> int:
    """Return a stable 32-bit integer seed drawn from ``seq`` (for Faker)."""
    return int(seq.generate_state(1, dtype=np.uint32)[0])


# ---------------------------------------------------------------------------
# Distribution samplers
# ---------------------------------------------------------------------------


def _build_datetime_sampler(rng: np.random.Generator, rule: DatetimeRule) -> Callable[[], datetime]:
    """Return a zero-arg sampler for a ``datetime_distribution`` field.

    Days weighted by ``weekday_bias``, hours by ``hours_peak`` (if given); minutes/seconds
    uniform; results clamped into ``[start, end]``.
    """
    start, end = rule.start, rule.end
    n_days = (end.date() - start.date()).days + 1
    dates = [start.date() + timedelta(days=i) for i in range(n_days)]

    if rule.weekday_bias is not None:
        day_weights = np.array([rule.weekday_bias[d.weekday()] for d in dates], dtype=float)
        if day_weights.sum() == 0:
            day_weights = np.ones(n_days)
    else:
        day_weights = np.ones(n_days)
    day_p = day_weights / day_weights.sum()

    hour_weights = np.ones(24)
    if rule.hours_peak is not None:
        for hour in rule.hours_peak:
            hour_weights[hour] = _PEAK_HOUR_WEIGHT
    hour_p = hour_weights / hour_weights.sum()

    def sample() -> datetime:
        day = dates[int(rng.choice(n_days, p=day_p))]
        hour = int(rng.choice(24, p=hour_p))
        minute = int(rng.integers(0, 60))
        second = int(rng.integers(0, 60))
        value = datetime(day.year, day.month, day.day, hour, minute, second)
        if value < start:
            return start
        if value > end:
            return end
        return value

    return sample


def _normalized_weights(weights: Sequence[float]) -> np.ndarray:
    """Return ``weights`` as an array summing to exactly 1 (validated upstream)."""
    array = np.asarray(weights, dtype=float)
    return array / array.sum()


def _numeric_caster(field: NormalRule | UniformRule) -> Callable[[float], float | int]:
    """Return a post-sampling cast for a numeric rule honouring ``dtype``/``round``.

    Applied after the RNG draw, so it never changes the stream. Nearest rounding uses
    :func:`numpy.rint` (round-half-to-even).
    """
    if field.dtype != "int":
        return float
    if field.round == "floor":
        return lambda value: int(np.floor(value))
    if field.round == "ceil":
        return lambda value: int(np.ceil(value))
    return lambda value: int(np.rint(value))


# ---------------------------------------------------------------------------
# Structural generator
# ---------------------------------------------------------------------------


class StructuralGenerator:
    """Deterministically generates the structural fields of a schema.

    Produces rows in ``entity_order`` with ``faker``/``rule`` fields filled and ``llm``
    fields ``None``. All misconfiguration (unknown derivations, unsatisfiable constraints,
    identifiers that must repeat) is detected in the constructor, never mid-run.

    Attributes:
        schema: The validated schema being generated.
        seed: The effective integer seed used for all streams.
    """

    def __init__(self, schema: Schema, seed: int | None = None) -> None:
        """Build and validate a generator for ``schema``.

        Args:
            schema: A validated schema. Its DSL is consumed, never re-validated.
            seed: Overrides ``schema.seed``; a fixed default is used if both are ``None``.

        Raises:
            UnknownDerivationError: If a ``derived`` field has neither a formula nor a
                registered derivation.
            UnsatisfiableConstraintError: If a relation ``!=`` constraint can never hold.
            InvalidIdentifierError: If an identifier has fewer values than rows.
        """
        self.schema = schema
        if seed is not None:
            self.seed = seed
        elif schema.seed is not None:
            self.seed = schema.seed
        else:
            self.seed = 0
        self._validate_derivations()
        self._validate_constraints()
        self._validate_identifiers()

    # -- construction-time validation ------------------------------------

    def _faker_for(self, field: FakerField) -> Faker:
        """Build a Faker for a field, falling back to the schema-wide locale."""
        locale = field.locale or self.schema.locale
        return Faker(locale) if locale else Faker()

    def _validate_derivations(self) -> None:
        """Fail fast if any ``derived`` field has neither a formula nor a derivation."""
        for missing in missing_derivations(self.schema):
            raise UnknownDerivationError(
                f"Entity {missing['entity']!r}, field {missing['field']!r}: {missing['message']}"
            )

    def _validate_constraints(self) -> None:
        """Fail fast on relation constraints that can never be satisfied."""
        for problem in unsatisfiable_constraints(self.schema):
            raise UnsatisfiableConstraintError(
                f"Entity {problem['entity']!r}, relation {problem['field']!r}: {problem['message']}"
            )

    def _validate_identifiers(self) -> None:
        """Fail fast on identifiers that must repeat, before any text has been paid for."""
        for problem in repeating_identifiers(self.schema):
            raise InvalidIdentifierError(
                f"Entity {problem['entity']!r}, field {problem['field']!r}: {problem['message']}"
            )

    # -- public generation API -------------------------------------------

    def generate_all(self) -> GeneratedData:
        """Generate every entity fully and return all rows grouped per entity.

        Returns:
            ``{entity_name: [row, ...]}`` in declared entity order; ``llm`` fields are
            ``None`` at their declared position.
        """
        collected: GeneratedData = {name: [] for name in self.schema.entities}
        for ename, batch in self._iter_batches(batch_size=None):
            collected[ename].extend(batch)
        return collected

    def iter_batches(
        self, batch_size: int, *, accepted: GeneratedData | None = None
    ) -> Iterator[tuple[str, list[dict[str, Any]]]]:
        """Yield ``(entity_name, batch)`` pairs of at most ``batch_size`` rows.

        Entities in dependency-first order, rows in row order. Concatenating all batches
        equals :meth:`generate_all` exactly for a given seed.

        Args:
            batch_size: Maximum rows per yielded batch. Must be positive.
            accepted: The rows the caller kept, per entity. The caller adds to it after each
                batch, and foreign keys are drawn from it only, so that none points at a
                discarded row. Defaults to keeping every row.

        Yields:
            Tuples of the entity name and a list of freshly generated rows.

        Raises:
            ValueError: If ``batch_size`` is not positive.
            EmptyValueError: If a Faker field that must have a value keeps coming out empty.
            InvalidIdentifierError: If a field that foreign keys point at repeats or is
                empty.
            NoParentRowsError: If ``accepted`` holds no row of an entity that another needs.
            UnsatisfiableConstraintError: If a relation constraint cannot be met.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive (got {batch_size})")
        yield from self._iter_batches(batch_size=batch_size, accepted=accepted)

    # -- internal generation ---------------------------------------------

    def _iter_batches(
        self, batch_size: int | None, accepted: GeneratedData | None = None
    ) -> Iterator[tuple[str, list[dict[str, Any]]]]:
        """Drive generation across entities, storing completed ones so relations resolve."""
        if accepted is not None:
            # Read when an entity starts; by then the caller has judged all of its parents.
            for ename in self.schema.entity_order():
                for batch in self._generate_entity(ename, accepted, batch_size):
                    yield ename, batch
            return
        generated: GeneratedData = {}
        for ename in self.schema.entity_order():
            rows: list[dict[str, Any]] = []
            for batch in self._generate_entity(ename, generated, batch_size):
                rows.extend(batch)
                yield ename, batch
            generated[ename] = rows

    def _generate_entity(
        self,
        ename: str,
        generated: GeneratedData,
        batch_size: int | None,
    ) -> Iterator[list[dict[str, Any]]]:
        """Generate one entity's rows, yielding them in batches."""
        entity = self.schema.entities[ename]
        declared_fields = list(entity.fields)
        field_order = self.schema.field_order(ename)
        producers = {
            fname: self._build_field_producer(ename, fname, entity.fields[fname])
            for fname in field_order
        }
        relation_samplers = self._build_relation_samplers(ename, entity, generated)
        relation_order = self._relation_assignment_order(entity)

        chunk = batch_size if batch_size is not None else entity.count
        batch: list[dict[str, Any]] = []
        id_field = declared_fields[0]
        # Only where a foreign key would be ambiguous: a log that starts with its timestamp is
        # fine. Text does not exist yet, and dedup is what rejects a repeated one.
        check_id = not isinstance(entity.fields[id_field], LLMField) and _is_referenced(
            self.schema, ename
        )
        seen_ids: set[Any] = set()
        for _ in range(entity.count):
            row = self._generate_row(
                entity, declared_fields, field_order, producers, relation_samplers, relation_order
            )
            if check_id:
                self._check_identifier(ename, id_field, row[id_field], seen_ids)
            batch.append(row)
            if len(batch) >= chunk:
                yield batch
                batch = []
        if batch:
            yield batch

    @staticmethod
    def _check_identifier(ename: str, id_field: str, value: Any, seen: set[Any]) -> None:
        """Record a row's identifier, failing if another row could not tell it apart."""
        if value is not None and value not in seen:
            seen.add(value)
            return
        problem = "is empty" if value is None else f"repeats the value {value!r}"
        raise InvalidIdentifierError(
            f"Entity {ename!r}, field {id_field!r}: row {len(seen) + 1} {problem}, but "
            "foreign keys point at this field to identify the row. Put a field with unique "
            "values first, such as the Faker provider 'uuid4'"
        )

    def _generate_row(
        self,
        entity: EntityDef,
        declared_fields: list[str],
        field_order: list[str],
        producers: Mapping[str, Callable[[dict[str, Any]], Any]],
        relation_samplers: Mapping[str, Callable[[Mapping[str, int]], tuple[int, Any]]],
        relation_order: list[str],
    ) -> dict[str, Any]:
        """Generate a single row: relations first, then fields in dependency order."""
        row: dict[str, Any] = {}
        chosen_index: dict[str, int] = {}
        fk_value: dict[str, Any] = {}
        for rname in relation_order:
            index, value = relation_samplers[rname](chosen_index)
            chosen_index[rname] = index
            fk_value[rname] = value
        # Relation keys then field keys, both in declaration order (llm fields keep None).
        for rname in entity.relations:
            row[rname] = fk_value[rname]
        for fname in declared_fields:
            row[fname] = None
        for fname in field_order:
            row[fname] = producers[fname](row)
        return row

    # -- producers --------------------------------------------------------

    def _build_field_producer(
        self, ename: str, fname: str, field: Any
    ) -> Callable[[dict[str, Any]], Any]:
        """Return a per-row value producer for a single field.

        Each producer owns an independent stream keyed by entity and field name and
        consumes one draw per row.
        """
        seq = _child_seed_sequence(self.seed, ename, fname)

        if isinstance(field, FakerField):
            fake = self._faker_for(field)
            fake.seed_instance(_seed_int(seq))
            provider = field.provider
            # The same rule that makes the column NOT NULL in a database.
            attempts = 1 if is_nullable(self.schema.entities[ename], fname) else _MAX_EMPTY_DRAWS

            def produce_faker(row: dict[str, Any]) -> Any:
                try:
                    for _ in range(attempts):
                        value = getattr(fake, provider)()
                        if value is not None:
                            break
                except UnsupportedFeature as exc:  # pragma: no cover - provider-specific
                    raise UnknownProviderError(
                        f"Entity {ename!r}, field {fname!r}: Faker provider "
                        f"{provider!r} is unavailable in this environment ({exc})"
                    ) from exc
                if value is None and attempts > 1:
                    raise EmptyValueError(
                        f"Entity {ename!r}, field {fname!r}: Faker provider {provider!r} gave no "
                        f"value in {attempts} attempts, and this field must have one"
                    )
                return value

            return produce_faker

        if isinstance(field, LLMField):
            return lambda row: None

        if isinstance(field, DerivedRule) and field.formula is not None:

            def produce_formula(row: dict[str, Any]) -> Any:
                try:
                    return field.compute(row)
                except FormulaError as exc:
                    inputs = {name: row[name] for name in field.from_fields}
                    raise FormulaEvaluationError(
                        f"Entity {ename!r}, field {fname!r}: {exc} (row values: {inputs})"
                    ) from exc

            return produce_formula

        if isinstance(field, DerivedRule):
            fake = Faker()
            fake.seed_instance(_seed_int(seq))
            fn = _DERIVATIONS[fname]
            from_fields = list(field.from_fields)
            dtype = field.dtype
            if dtype is None:
                return lambda row: fn(row, from_fields, fake)
            return lambda row: _cast_derived(fn(row, from_fields, fake), dtype, ename, fname)

        return self._build_distribution_producer(field, seq)

    def _build_distribution_producer(
        self, field: Any, seq: np.random.SeedSequence
    ) -> Callable[[dict[str, Any]], Any]:
        """Return a per-row producer for a distribution ``rule`` field."""
        rng = np.random.default_rng(seq)

        if isinstance(field, NormalRule):
            cast = _numeric_caster(field)
            return lambda row: cast(rng.normal(field.mean, field.std))
        if isinstance(field, UniformRule):
            cast = _numeric_caster(field)
            return lambda row: cast(rng.uniform(field.low, field.high))
        if isinstance(field, CategoricalRule):
            probabilities = _normalized_weights(field.weights)
            choices = list(field.choices)
            return lambda row: choices[int(rng.choice(len(choices), p=probabilities))]
        if isinstance(field, DatetimeRule):
            sampler = _build_datetime_sampler(rng, field)
            return lambda row: sampler()

        raise GeneratorConfigError(  # pragma: no cover - unreachable given the DSL
            f"unsupported field definition: {type(field).__name__}"
        )

    # -- relations --------------------------------------------------------

    def _relation_assignment_order(self, entity: EntityDef) -> list[str]:
        """Return relation names ordered so a ``!= other`` relation follows ``other``.

        Dependency-first DFS; a mutual-constraint cycle falls back to a stable order, still
        satisfying the pairwise ``!=`` since the second-assigned relation excludes the first.
        """
        deps: dict[str, str | None] = {}
        for rname, rel in entity.relations.items():
            if (
                rel.constraint is not None
                and rel.constraint.op == "!="
                and rel.constraint.other in entity.relations
            ):
                deps[rname] = rel.constraint.other
            else:
                deps[rname] = None

        order: list[str] = []
        state: dict[str, int] = {}  # 1 = visiting, 2 = done

        def visit(node: str) -> None:
            if state.get(node) == 2:
                return
            if state.get(node) == 1:
                return  # back-edge (mutual constraint): break the cycle
            state[node] = 1
            dep = deps[node]
            if dep is not None:
                visit(dep)
            state[node] = 2
            order.append(node)

        for rname in entity.relations:
            visit(rname)
        return order

    def _build_relation_samplers(
        self, ename: str, entity: EntityDef, generated: GeneratedData
    ) -> dict[str, Callable[[Mapping[str, int]], tuple[int, Any]]]:
        """Build one foreign-key sampler per relation of ``entity``.

        Each sampler returns ``(target_index, identifying_value)``; constraints are enforced
        by sampling from the allowed index pool, never by rejection loops.
        """
        samplers: dict[str, Callable[[Mapping[str, int]], tuple[int, Any]]] = {}
        for rname, rel in entity.relations.items():
            target_rows = generated[rel.entity]
            target_count = len(target_rows)
            requested = self.schema.entities[rel.entity].count
            if target_count == 0:
                raise NoParentRowsError(
                    f"Entity {ename!r}: relation {rname!r} needs rows of {rel.entity!r}, but all "
                    f"{requested} of them were discarded, so the run cannot continue"
                )
            id_field = next(iter(self.schema.entities[rel.entity].fields))
            rng = np.random.default_rng(_child_seed_sequence(self.seed, ename, "relation", rname))
            forbidden_from: str | None = None
            if (
                rel.constraint is not None
                and rel.constraint.op == "!="
                and rel.constraint.other in entity.relations
                and entity.relations[rel.constraint.other].entity == rel.entity
            ):
                forbidden_from = rel.constraint.other
                if target_count < 2:
                    raise UnsatisfiableConstraintError(
                        f"Entity {ename!r}: relation {rname!r} must differ from relation "
                        f"{forbidden_from!r}, but only {target_count} of the {requested} rows of "
                        f"{rel.entity!r} was kept, so the constraint cannot be satisfied"
                    )

            samplers[rname] = self._make_relation_sampler(
                target_rows, target_count, id_field, rng, forbidden_from
            )
        return samplers

    def _make_relation_sampler(
        self,
        target_rows: list[dict[str, Any]],
        target_count: int,
        id_field: str,
        rng: np.random.Generator,
        forbidden_from: str | None,
    ) -> Callable[[Mapping[str, int]], tuple[int, Any]]:
        """Return a sampler drawing a target index (honouring an optional ``!=``)."""

        def sample(chosen_index: Mapping[str, int]) -> tuple[int, Any]:
            if forbidden_from is None:
                index = int(rng.integers(target_count))
            else:
                # Drawn among the other rows, then shifted past the blocked one: same draw as
                # picking from a list of the allowed rows, without building it for every row.
                index = int(rng.integers(target_count - 1))
                if index >= chosen_index[forbidden_from]:
                    index += 1
            return index, target_rows[index][id_field]

        return sample
