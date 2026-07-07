"""Structural (deterministic) generation of dataset rows.

This module produces every non-``llm`` field of a validated :class:`~sdg.schema.models.Schema`:

- ``faker`` fields, via named Faker providers (locale-aware);
- ``rule`` fields, either sampled from a named distribution (``normal``,
  ``uniform``, ``categorical``, ``datetime_distribution``) or derived from other
  fields of the same row through a small, extensible derivation registry;
- relations, whose foreign-key value references an already-generated target row.

``llm`` fields are intentionally left as ``None`` in each row (their declared
position is preserved); a later semantic-generation stage fills them in.

Determinism is a hard requirement: the same schema and seed always produce
byte-identical output. This is achieved with *hierarchical, keyed* seed derivation
— every entity/field/relation gets its own independent random stream derived from
``(seed, entity_name, field_name)`` via SHA-256 into a
:class:`numpy.random.SeedSequence`. Because streams are keyed by name and not by
position, adding a new field to a schema never perturbs the values generated for
existing fields.

Foreign-key value convention:
    A relation stores the *identifying value* of the target row, defined as the
    value of the **first declared field** of the target entity (the first key of
    that entity's ``fields`` mapping, which preserves declaration order). The DSL
    has no explicit primary-key concept yet; when it grows one, switch this single
    convention. Downstream stages that need more than the identifier resolve the
    full target row by matching this identifying value.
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

GeneratedData = dict[str, list[dict[str, Any]]]
"""Structural output: entity name -> list of row dicts."""

DerivationFn = Callable[[Mapping[str, Any], Sequence[str], Faker], Any]
"""A derivation function: ``(row, from_fields, faker) -> value``."""

# Relative weight of ``hours_peak`` hours versus all other hours in a
# ``datetime_distribution``.
_PEAK_HOUR_WEIGHT = 6.0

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


class UnsatisfiableConstraintError(GeneratorConfigError):
    """Raised when a relation constraint (e.g. ``!=``) can never be satisfied."""


# ---------------------------------------------------------------------------
# Derivation registry
# ---------------------------------------------------------------------------

_DERIVATIONS: dict[str, DerivationFn] = {}


def register_derivation(name: str, fn: DerivationFn) -> None:
    """Register a derivation function under ``name``.

    Adding a new derived-field behaviour is a single call to this function; no
    generator internals change. A ``derived`` field selects its derivation by
    field name (see the module docstring), so ``name`` is the field name the
    schema author must use.

    Args:
        name: The registry key (equal to the derived field's name in the schema).
        fn: The derivation callable ``(row, from_fields, faker) -> value``.
    """
    _DERIVATIONS[name] = fn


def _slugify_name(value: str) -> str:
    """Return a lowercase, accent-free, dot-joined slug of ``value``.

    ``"Ana García"`` becomes ``"ana.garcia"``. Accents are stripped via NFKD
    normalisation; runs of non-alphanumeric characters become a single dot.
    """
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_only = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    parts = [part for part in re.split(r"[^a-z0-9]+", ascii_only) if part]
    return ".".join(parts)


def derive_email(row: Mapping[str, Any], from_fields: Sequence[str], fake: Faker) -> str:
    """Derive a plausible email address from a name-like source field.

    The first entry of ``from_fields`` is treated as the source name. The local
    part is a deterministic slug of that name (accents stripped, spaces joined by
    ``"."``); the domain comes from Faker's free-email-provider list, so the whole
    address is a pure function of the name value and the seeded Faker instance.

    The domain source is ``free_email_domain`` (e.g. ``"gmail.com"``) rather than a
    fabricated corporate domain because the field models a personal email address;
    ``domain_name`` would invent unrelated company domains that read oddly next to a
    person's name.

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
    """Return an independent seed sequence keyed by ``base_seed`` and ``keys``.

    The key components are hashed (SHA-256) into the sequence's entropy, so the
    stream depends only on the *names* passed, never on declaration order. Adding
    a field therefore leaves every other field's stream unchanged.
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


def _build_datetime_sampler(
    rng: np.random.Generator, rule: DatetimeRule
) -> Callable[[], datetime]:
    """Return a zero-argument sampler for a ``datetime_distribution`` field.

    Day selection is weighted by ``weekday_bias`` (if given); hour selection gives
    ``hours_peak`` hours a higher weight (if given). Minutes and seconds are
    uniform. Results are clamped into ``[start, end]``.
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

    The cast is applied *after* the RNG draw, so it never changes the random stream:
    integer output stays as deterministic as float output for a given seed. Nearest
    rounding uses :func:`numpy.rint` (round-half-to-even), matching Python's built-in
    ``round``; ``floor``/``ceil`` are only reachable when a field opts into directed
    rounding explicitly.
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

    Structural generation runs before any LLM stage: for every entity in the
    schema's :meth:`~sdg.schema.models.Schema.entity_order`, it produces rows whose
    ``faker`` and ``rule`` fields are filled and whose ``llm`` fields are ``None``.
    The output is the context a later semantic stage consumes.

    All misconfiguration (unknown Faker providers, unknown derivations, statically
    unsatisfiable relation constraints) is detected in the constructor — never on
    row *N* mid-run.

    Attributes:
        schema: The validated schema being generated.
        seed: The effective integer seed used for all streams.
    """

    def __init__(self, schema: Schema, seed: int | None = None) -> None:
        """Build and validate a generator for ``schema``.

        Args:
            schema: A validated schema. Its DSL is consumed, never re-validated.
            seed: Overrides ``schema.seed`` when provided. If both are ``None`` a
                fixed default is used so output stays deterministic.

        Raises:
            UnknownProviderError: If a ``faker`` field names an unknown provider.
            UnknownDerivationError: If a ``derived`` field has no registered
                derivation matching its field name.
            UnsatisfiableConstraintError: If a relation ``!=`` constraint can never
                hold (e.g. it must differ from a sibling relation over a target
                entity that has only one row).
        """
        self.schema = schema
        if seed is not None:
            self.seed = seed
        elif schema.seed is not None:
            self.seed = schema.seed
        else:
            self.seed = 0
        self._validate_providers()
        self._validate_derivations()
        self._validate_constraints()

    # -- construction-time validation ------------------------------------

    def _validate_providers(self) -> None:
        """Fail fast if any ``faker`` field names an unknown provider or locale."""
        for ename, entity in self.schema.entities.items():
            for fname, field in entity.fields.items():
                if not isinstance(field, FakerField):
                    continue
                try:
                    fake = Faker(field.locale) if field.locale else Faker()
                except (AttributeError, ValueError, ModuleNotFoundError) as exc:
                    raise UnknownProviderError(
                        f"Entity {ename!r}, field {fname!r}: unknown Faker locale "
                        f"{field.locale!r} ({exc})"
                    ) from exc
                if not callable(getattr(fake, field.provider, None)):
                    raise UnknownProviderError(
                        f"Entity {ename!r}, field {fname!r}: unknown Faker provider "
                        f"{field.provider!r}"
                    )

    def _validate_derivations(self) -> None:
        """Fail fast if any ``derived`` field has no registered derivation."""
        for ename, entity in self.schema.entities.items():
            for fname, field in entity.fields.items():
                if isinstance(field, DerivedRule) and fname not in _DERIVATIONS:
                    raise UnknownDerivationError(
                        f"Entity {ename!r}, field {fname!r}: no derivation registered "
                        f"for {fname!r}; register one with register_derivation({fname!r}, ...)"
                    )

    def _validate_constraints(self) -> None:
        """Fail fast on relation constraints that can never be satisfied."""
        for ename, entity in self.schema.entities.items():
            for rname, rel in entity.relations.items():
                if rel.constraint is None or rel.constraint.op != "!=":
                    continue
                other = rel.constraint.other
                if entity.relations[other].entity != rel.entity:
                    continue  # differing targets can never be equal: trivially satisfiable
                if self.schema.entities[rel.entity].count < 2:
                    raise UnsatisfiableConstraintError(
                        f"Entity {ename!r}: relation {rname!r} must differ from relation "
                        f"{other!r} (constraint {rel.constraint.raw!r}), but target entity "
                        f"{rel.entity!r} has only "
                        f"{self.schema.entities[rel.entity].count} row(s), so the "
                        "constraint cannot be satisfied"
                    )

    # -- public generation API -------------------------------------------

    def generate_all(self) -> GeneratedData:
        """Generate every entity fully and return all rows grouped per entity.

        Returns:
            A mapping ``{entity_name: [row, ...]}`` in the schema's declared entity
            order. Rows are plain dicts; ``llm`` fields are present with value
            ``None`` at their declared position.
        """
        collected: GeneratedData = {name: [] for name in self.schema.entities}
        for ename, batch in self._iter_batches(batch_size=None):
            collected[ename].extend(batch)
        return collected

    def iter_batches(self, batch_size: int) -> Iterator[tuple[str, list[dict[str, Any]]]]:
        """Yield ``(entity_name, batch)`` pairs of at most ``batch_size`` rows.

        Entities are yielded in dependency-first order; each entity's rows are
        emitted in row order, chunked into batches. Given the same seed, the
        concatenation of all batches equals :meth:`generate_all` exactly — batching
        never changes values or order.

        Args:
            batch_size: Maximum rows per yielded batch. Must be positive.

        Yields:
            Tuples of the entity name and a list of freshly generated rows.

        Raises:
            ValueError: If ``batch_size`` is not positive.
            UnsatisfiableConstraintError: If a relation constraint cannot be met.
        """
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive (got {batch_size})")
        yield from self._iter_batches(batch_size=batch_size)

    # -- internal generation ---------------------------------------------

    def _iter_batches(
        self, batch_size: int | None
    ) -> Iterator[tuple[str, list[dict[str, Any]]]]:
        """Drive generation across entities, keeping completed entities in memory.

        Referenced entities are generated first (dependency-first order) and stored
        so relations can resolve foreign keys.
        """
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
        for _ in range(entity.count):
            row = self._generate_row(
                entity, declared_fields, field_order, producers, relation_samplers, relation_order
            )
            batch.append(row)
            if len(batch) >= chunk:
                yield batch
                batch = []
        if batch:
            yield batch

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
        # Emit relation keys in declaration order, then field keys in declaration
        # order (llm fields default to None and keep their position).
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

        Each producer owns an independent random stream (or seeded Faker) keyed by
        entity and field name, and consumes exactly one draw per row.
        """
        seq = _child_seed_sequence(self.seed, ename, fname)

        if isinstance(field, FakerField):
            fake = Faker(field.locale) if field.locale else Faker()
            fake.seed_instance(_seed_int(seq))
            provider = field.provider

            def produce_faker(row: dict[str, Any]) -> Any:
                try:
                    return getattr(fake, provider)()
                except UnsupportedFeature as exc:  # pragma: no cover - provider-specific
                    raise UnknownProviderError(
                        f"Entity {ename!r}, field {fname!r}: Faker provider "
                        f"{provider!r} is unavailable in this environment ({exc})"
                    ) from exc

            return produce_faker

        if isinstance(field, LLMField):
            return lambda row: None

        if isinstance(field, DerivedRule):
            fake = Faker()
            fake.seed_instance(_seed_int(seq))
            fn = _DERIVATIONS[fname]
            from_fields = list(field.from_fields)
            return lambda row: fn(row, from_fields, fake)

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
        """Return relation names ordered so a constrained relation follows its target.

        A relation with ``!= other`` must be sampled after ``other`` so the forbidden
        index is known. This is a dependency-first DFS ordering; mutual constraints
        (a cycle) fall back to a stable order, which still satisfies the pairwise
        ``!=`` because the second-assigned relation excludes the first.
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

        Each sampler returns ``(target_index, identifying_value)``. Constraints are
        enforced by constrained sampling from the allowed index pool, never by
        rejection loops.
        """
        samplers: dict[str, Callable[[Mapping[str, int]], tuple[int, Any]]] = {}
        for rname, rel in entity.relations.items():
            target_rows = generated[rel.entity]
            target_count = len(target_rows)
            id_field = next(iter(self.schema.entities[rel.entity].fields))
            rng = np.random.default_rng(
                _child_seed_sequence(self.seed, ename, "relation", rname)
            )
            forbidden_from: str | None = None
            if (
                rel.constraint is not None
                and rel.constraint.op == "!="
                and rel.constraint.other in entity.relations
                and entity.relations[rel.constraint.other].entity == rel.entity
            ):
                forbidden_from = rel.constraint.other

            samplers[rname] = self._make_relation_sampler(
                ename, rname, rel.entity, target_rows, target_count, id_field, rng, forbidden_from
            )
        return samplers

    def _make_relation_sampler(
        self,
        ename: str,
        rname: str,
        target_entity: str,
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
                blocked = chosen_index[forbidden_from]
                allowed = [i for i in range(target_count) if i != blocked]
                if not allowed:
                    raise UnsatisfiableConstraintError(
                        f"Entity {ename!r}: relation {rname!r} must differ from relation "
                        f"{forbidden_from!r}, but target entity {target_entity!r} offers no "
                        "alternative row"
                    )
                index = allowed[int(rng.integers(len(allowed)))]
            return index, target_rows[index][id_field]

        return sample
