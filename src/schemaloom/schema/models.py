"""Typed pydantic models for the Schemaloom schema DSL.

A schema is a domain-agnostic description of the dataset to generate. It declares
entities, how many rows of each to produce, the relationships between them, and,
per field, the strategy used to generate values:

- ``faker``: a value produced by a named Faker provider.
- ``rule``: a value drawn from a named, parameterized distribution, or derived
  from other fields of the same entity.
- ``llm``: free text produced by an LLM from a prompt template and an explicit list
  of context references (other fields of the same row, one relation hop away at most).

All structural validation (distribution parameters, reference resolution, and
dependency-cycle detection) happens at load time. The generators consume the
validated models; they never re-validate the DSL.
"""

from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    PrivateAttr,
    Tag,
    field_validator,
    model_validator,
)

from .formula import Formula, FormulaTypeError, coerce
from .providers import locale_error, provider_error

_APPROX_WEIGHT_SUM_TOLERANCE = 1e-6


class _Base(BaseModel):
    """Base model: forbid unknown keys, accept field names or aliases, and reject NaN and infinity.

    YAML can write those two (``.nan``, ``.inf``), and no distribution can be drawn from them.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True, allow_inf_nan=False)


# ---------------------------------------------------------------------------
# Parsed reference types
# ---------------------------------------------------------------------------


class ContextRef(_Base):
    """A reference used by an ``llm`` field to another already-generated value.

    A reference is one of:

    - a field of the same entity (``"subject"``): ``relation`` is ``None``.
    - a field reached across a single declared relation (``"sender.full_name"``):
      ``relation`` is the relation name, ``field`` the target entity's field.

    Attributes:
        relation: The relation hop name, or ``None`` for a same-entity reference.
        field: The referenced field name.
        raw: The original, unparsed reference string (kept for error messages).
        consistency_anchor: When true, curation's consistency check treats the
            referenced value as an anchor that must appear (at least partially) in the
            generated text. Defaults false; anchoring is opt-in only, so a reference is
            never checked unless this flag is set.
    """

    relation: Optional[str] = Field(
        default=None,
        description="The relation hop name, or ``None`` for a same-entity reference.",
    )
    field: str = Field(description="The referenced field name.")
    raw: str = Field(
        description="The original, unparsed reference string (kept for error messages)."
    )
    consistency_anchor: bool = Field(
        default=False,
        description=(
            "When true, curation's consistency check treats the referenced value as an "
            "anchor that must appear (at least partially) in the generated text. Defaults "
            "false; anchoring is opt-in only, so a reference is never checked unless this "
            "flag is set."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _parse(cls, value: Any) -> Any:
        if isinstance(value, dict):
            # Dict form may omit ``raw``; synthesise it from relation/field so prompt
            # interpolation, which keys off ``raw``, still works.
            if not value.get("raw"):
                relation = value.get("relation")
                field = value.get("field", "")
                synthesized = f"{relation}.{field}" if relation else field
                value = {**value, "raw": synthesized}
            return value
        if not isinstance(value, str):
            return value
        raw = value.strip()
        parts = raw.split(".")
        if len(parts) == 1 and parts[0]:
            return {"relation": None, "field": parts[0], "raw": raw}
        if len(parts) == 2 and all(parts):
            return {"relation": parts[0], "field": parts[1], "raw": raw}
        raise ValueError(
            f"context reference {raw!r} is malformed; use 'field' for a same-entity "
            "reference or 'relation.field' for a one-hop reference across a relation"
        )


class Constraint(_Base):
    """A parsed relation constraint.

    Only inequality against another relation of the same entity is supported for
    now (e.g. ``"!= sender"`` so that a recipient is never its own sender). The
    grammar is deliberately minimal but modelled as a structure so it can grow.

    Attributes:
        op: The constraint operator. Only ``"!="`` is currently supported.
        other: The name of the sibling relation this relation must differ from.
        raw: The original, unparsed constraint string.
    """

    op: Literal["!="] = Field(
        description='The constraint operator. Only ``"!="`` is currently supported.'
    )
    other: str = Field(
        description="The name of the sibling relation this relation must differ from."
    )
    raw: str = Field(description="The original, unparsed constraint string.")

    @model_validator(mode="before")
    @classmethod
    def _parse(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        raw = value.strip()
        if not raw.startswith("!="):
            raise ValueError(
                f"constraint {raw!r} is not supported; the only supported form is "
                "'!= <relation_name>'"
            )
        other = raw[2:].strip()
        if not other:
            raise ValueError(
                "constraint '!=' is missing the name of the relation it must differ from"
            )
        return {"op": "!=", "other": other, "raw": raw}


# ---------------------------------------------------------------------------
# Field definitions (discriminated on generation_type / rule)
# ---------------------------------------------------------------------------


class FakerField(_Base):
    """A field produced by a named Faker provider.

    Attributes:
        generation_type: Always ``"faker"``.
        provider: A Faker provider name (e.g. ``"name"``, ``"uuid4"``).
        locale: Optional Faker locale (e.g. ``"en_US"``, ``"es_ES"``).
    """

    generation_type: Literal["faker"] = Field(description='Always ``"faker"``.')
    provider: str = Field(
        min_length=1,
        description='A Faker provider name (e.g. ``"name"``, ``"uuid4"``).',
    )
    locale: Optional[str] = Field(
        default=None,
        description='Optional Faker locale (e.g. ``"en_US"``, ``"es_ES"``).',
    )


class _RuleBase(_Base):
    """Common base for all ``rule`` fields."""

    generation_type: Literal["rule"]


class _NumericRule(_RuleBase):
    """Common base for continuous numeric distribution rules.

    A numeric rule samples a real number by default. Declaring ``dtype: int`` makes
    the generator emit whole numbers (e.g. an ``age`` that must never be
    ``55.66``), rounded according to ``round``.

    Attributes:
        dtype: Output numeric type. ``"float"`` (default) keeps full precision;
            ``"int"`` rounds every sample to a whole number.
        round: Rounding mode applied only when ``dtype`` is ``"int"``. ``"nearest"``
            (default) rounds to the closest integer; ``"floor"``/``"ceil"`` request
            directed rounding. Ignored for ``"float"``.
    """

    dtype: Literal["int", "float"] = Field(
        default="float",
        description=(
            'Output numeric type. ``"float"`` (default) keeps full precision; ``"int"`` '
            "rounds every sample to a whole number."
        ),
    )
    round: Literal["nearest", "floor", "ceil"] = Field(
        default="nearest",
        description=(
            'Rounding mode applied only when ``dtype`` is ``"int"``. ``"nearest"`` '
            '(default) rounds to the closest integer; ``"floor"``/``"ceil"`` request '
            'directed rounding. Ignored for ``"float"``.'
        ),
    )


class NormalRule(_NumericRule):
    """A value drawn from a normal (Gaussian) distribution."""

    rule: Literal["normal"]
    mean: float
    std: float

    @field_validator("std")
    @classmethod
    def _std_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError(f"std must be greater than 0 (got {value})")
        return value


class UniformRule(_NumericRule):
    """A value drawn from a continuous uniform distribution over ``[low, high)``."""

    rule: Literal["uniform"]
    low: float
    high: float

    @model_validator(mode="after")
    def _check_bounds(self) -> "UniformRule":
        if self.high <= self.low:
            raise ValueError(f"high ({self.high}) must be greater than low ({self.low})")
        return self


class CategoricalRule(_RuleBase):
    """A value drawn from a weighted categorical distribution."""

    rule: Literal["categorical"]
    choices: list[Union[str, int, float, bool]] = Field(min_length=1)
    weights: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_weights(self) -> "CategoricalRule":
        if len(self.weights) != len(self.choices):
            raise ValueError(
                f"weights length ({len(self.weights)}) must match choices length "
                f"({len(self.choices)})"
            )
        if any(w < 0 for w in self.weights):
            raise ValueError("weights must all be non-negative")
        total = sum(self.weights)
        if abs(total - 1.0) > _APPROX_WEIGHT_SUM_TOLERANCE:
            raise ValueError(f"weights must sum to 1.0 (got {total})")
        return self


class DatetimeRule(_RuleBase):
    """A timestamp drawn from a bounded window with optional shape hints."""

    rule: Literal["datetime_distribution"]
    start: datetime = Field(
        description="First instant, without a time zone (e.g. ``2024-01-01T00:00:00``)."
    )
    end: datetime = Field(description="Last instant, without a time zone. Must be after ``start``.")
    weekday_bias: Optional[list[float]] = None
    hours_peak: Optional[list[int]] = None

    @field_validator("start", "end")
    @classmethod
    def _no_time_zone(cls, value: datetime) -> datetime:
        # Dropping the offset would move the instant without saying so.
        if value.tzinfo is not None:
            raise ValueError(
                "generated dates have no time zone, so remove it: write "
                f"{value.replace(tzinfo=None).isoformat()}"
            )
        return value

    @model_validator(mode="after")
    def _check(self) -> "DatetimeRule":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be after start ({self.start})")
        if self.weekday_bias is not None:
            if len(self.weekday_bias) != 7:
                raise ValueError(
                    f"weekday_bias must have exactly 7 values, one per weekday "
                    f"(got {len(self.weekday_bias)})"
                )
            if any(w < 0 for w in self.weekday_bias):
                raise ValueError("weekday_bias values must all be non-negative")
        if self.hours_peak is not None:
            if not self.hours_peak:
                raise ValueError("hours_peak must not be empty when provided")
            if any(not 0 <= h <= 23 for h in self.hours_peak):
                raise ValueError("hours_peak values must all be in the range 0-23")
        return self


class DerivedRule(_RuleBase):
    """A field whose value is computed from other fields of the same entity.

    Either ``formula`` says how, or ``from`` names the inputs of a Python function registered
    under the field's name, which the schema layer cannot see.

    Attributes:
        rule: Always ``"derived"``.
        formula: Expression over same-entity fields (see :mod:`schemaloom.schema.formula`).
        from_fields: Names of same-entity fields this field depends on (alias ``from``).
            Filled in from ``formula`` when there is one.
        dtype: Type of the computed value. With a formula it defaults to ``string`` and is
            enforced; without one, typed exporters store an undeclared column as text.
    """

    rule: Literal["derived"] = Field(description='Always ``"derived"``.')
    formula: Optional[str] = Field(
        default=None,
        description=(
            "How to compute the value from fields of the same row, e.g. "
            "``round(price * quantity, 2)``."
        ),
    )
    from_fields: list[str] = Field(
        alias="from",
        default_factory=list,
        description=(
            "Only without ``formula``: names of the same-entity fields read by a derivation "
            "registered from Python (``email`` is built in)."
        ),
    )
    dtype: Optional[Literal["string", "int", "float", "bool", "datetime"]] = Field(
        default=None,
        description=(
            "Type of the computed value: ``string``, ``int``, ``float``, ``bool`` or "
            "``datetime``. Declare it for anything but text, which is the default."
        ),
    )
    _parsed: Optional[Formula] = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_source(self) -> "DerivedRule":
        # The visual editor writes an untouched text box as an empty string.
        if self.formula is not None and not self.formula.strip():
            self.formula = None
        if self.formula is None:
            if not self.from_fields:
                raise ValueError("a derived field needs a 'formula' (or 'from', see the docs)")
            return self
        self._parsed = Formula(self.formula)
        if self.from_fields and set(self.from_fields) != set(self._parsed.fields):
            raise ValueError(
                f"'from' lists {self.from_fields} but the formula reads "
                f"{self._parsed.fields}; remove 'from'"
            )
        self.from_fields = list(self._parsed.fields)
        self.dtype = self.dtype or "string"
        return self

    @property
    def may_compute_none(self) -> bool:
        """Whether the value can be ``None`` even if every input has one.

        A registered derivation is arbitrary Python, so it always can.
        """
        return self._parsed is None or self._parsed.mentions_none

    def compute(self, row: Mapping[str, Any]) -> Any:
        """Compute the field's ``formula`` for one row and check it against ``dtype``.

        Raises:
            FormulaError: If it cannot be computed.
            FormulaTypeError: If it mixes types, or the result is not of ``dtype``.
        """
        assert self._parsed is not None and self.dtype is not None
        value = self._parsed.evaluate(row)
        try:
            return coerce(value, self.dtype)
        except TypeError:
            raise FormulaTypeError(
                f"formula {self.formula!r} gives {type(value).__name__} ({value!r}), but the "
                f"field's dtype is {self.dtype!r} (string unless declared)"
            ) from None


class FieldCondition(_Base):
    """When an ``llm`` field applies to a row at all.

    A resolution note belongs to a closed issue, a delivery date to a shipped order: the
    field simply does not exist on the other rows. Without this, every ``llm`` field is
    generated for every row and the dataset contradicts itself (an ``open`` issue carrying
    a note saying it was resolved).

    Kept deliberately narrow — one structural field of the same row, matched against a list
    of values — because that covers the cases seen so far and needs no expression language.

    Attributes:
        field: A non-``llm`` field of the same entity whose value decides.
        values: The values that switch the field on (alias ``in``); anything else leaves it
            unset and costs no LLM call.
    """

    field: str = Field(
        min_length=1,
        description="A non-``llm`` field of the same entity whose value decides.",
    )
    values: list[Any] = Field(
        alias="in",
        min_length=1,
        description=(
            "The values that switch the field on; on any other value the field is left "
            "unset and costs no LLM call."
        ),
    )

    def holds_for(self, row: Mapping[str, Any]) -> bool:
        """Return whether ``row`` satisfies this condition.

        Args:
            row: The row being generated, with its structural fields already filled.

        Returns:
            ``True`` when the deciding field's value is one of ``values``.
        """
        return row.get(self.field) in self.values


class LLMField(_Base):
    """A free-text field produced by an LLM.

    An ``llm`` field never generates in a vacuum: it must declare a non-empty list
    of context references to already-generated values and a prompt template.

    Attributes:
        generation_type: Always ``"llm"``.
        prompt: A non-empty prompt template.
        context: A non-empty list of parsed context references.
        when: Optional condition deciding which rows get this field at all; ``None``
            generates it for every row.
        single_line: When true, curation rejects generated text that contains a
            literal newline or is longer than a title would be. Defaults false; set it for fields that are single-line by
            nature (e.g. an email ``subject``), which a chat-tuned model may otherwise
            pad with embedded line breaks.
    """

    generation_type: Literal["llm"] = Field(description='Always ``"llm"``.')
    prompt: str = Field(description="A non-empty prompt template.")
    context: list[ContextRef] = Field(
        min_length=1,
        description="A non-empty list of parsed context references.",
    )
    single_line: bool = Field(
        default=False,
        description=(
            "When true, curation rejects generated text that contains a literal newline or "
            "exceeds 300 characters. "
            "Defaults false; set it for fields that are single-line by nature (e.g. an "
            "email ``subject``), which a chat-tuned model may otherwise pad with embedded "
            "line breaks."
        ),
    )
    when: Optional[FieldCondition] = Field(
        default=None,
        description=(
            "Condition deciding which rows get this field at all (e.g. a resolution note "
            "only on issues whose status is resolved or closed). Rows that fail it leave "
            "the field unset and cost no LLM call. Defaults to every row."
        ),
    )

    @field_validator("prompt")
    @classmethod
    def _prompt_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must be a non-empty template")
        return value


def _field_discriminator(value: Any) -> Optional[str]:
    """Return the discriminator tag for a field definition.

    ``faker`` and ``llm`` fields are tagged by ``generation_type``. ``rule`` fields
    are tagged by their ``rule`` name so each distribution has its own model.
    """
    if isinstance(value, dict):
        gen_type = value.get("generation_type")
        rule = value.get("rule")
    else:
        gen_type = getattr(value, "generation_type", None)
        rule = getattr(value, "rule", None)
    if gen_type == "rule":
        return rule
    return gen_type


FieldDef = Annotated[
    Union[
        Annotated[FakerField, Tag("faker")],
        Annotated[LLMField, Tag("llm")],
        Annotated[NormalRule, Tag("normal")],
        Annotated[UniformRule, Tag("uniform")],
        Annotated[CategoricalRule, Tag("categorical")],
        Annotated[DatetimeRule, Tag("datetime_distribution")],
        Annotated[DerivedRule, Tag("derived")],
    ],
    Discriminator(_field_discriminator),
]
"""A field definition, discriminated on ``generation_type`` (and ``rule``)."""


# ---------------------------------------------------------------------------
# Entities and schema
# ---------------------------------------------------------------------------


class RelationDef(_Base):
    """A relation from the owning entity to a target entity.

    Attributes:
        entity: The name of the target entity.
        constraint: An optional parsed constraint against a sibling relation.
    """

    entity: str = Field(description="The name of the target entity.")
    constraint: Optional[Constraint] = Field(
        default=None,
        description="An optional parsed constraint against a sibling relation.",
    )


class EntityDef(_Base):
    """A single entity: how many rows, its relations, and its fields.

    Attributes:
        count: Number of rows to generate. Must be greater than 0.
        relations: Named relations to other entities.
        fields: Named field definitions.
    """

    count: int = Field(gt=0, description="Number of rows to generate. Must be greater than 0.")
    relations: dict[str, RelationDef] = Field(
        default_factory=dict,
        description="Named relations to other entities.",
    )
    fields: dict[str, FieldDef] = Field(
        min_length=1,
        description="Named field definitions.",
    )


class _CycleError(ValueError):
    """Internal error carrying the members of a detected dependency cycle."""

    def __init__(self, cycle: list[str]) -> None:
        self.cycle = cycle
        super().__init__(" -> ".join(cycle))


def _toposort(deps: dict[str, set[str]]) -> list[str]:
    """Return nodes in dependency-first order.

    Args:
        deps: Mapping of node to the set of nodes it depends on (which must come
            first in the resulting order). Dependencies not present as keys are
            ignored.

    Returns:
        A list of nodes ordered so that every node appears after all of its
        dependencies.

    Raises:
        _CycleError: If the dependency graph contains a cycle.
    """
    order: list[str] = []
    state: dict[str, int] = {}  # 1 = visiting, 2 = done
    path: list[str] = []

    def visit(node: str) -> None:
        current = state.get(node)
        if current == 2:
            return
        if current == 1:
            start = path.index(node)
            raise _CycleError(path[start:] + [node])
        state[node] = 1
        path.append(node)
        for dep in sorted(deps.get(node, ())):
            visit(dep)
        path.pop()
        state[node] = 2
        order.append(node)

    for node in deps:
        visit(node)
    return order


def _same_but_for_case(names: Iterable[str]) -> list[tuple[str, str]]:
    """Return the pairs of names that only differ in upper and lower case."""
    seen: dict[str, str] = {}
    return [
        (first, name) for name in names if (first := seen.setdefault(name.lower(), name)) != name
    ]


def _name_errors(entities: Mapping[str, EntityDef]) -> list[str]:
    """Report names that would share a table, a file or a column, and unusable identifiers.

    Relations and fields are keys of the same row. Names differing only in case are one table
    or column in SQLite, and one file on Windows and macOS.
    """
    errors = [
        f"Entities {first!r} and {name!r} differ only in upper and lower case; rename one"
        for first, name in _same_but_for_case(entities)
    ]
    for ename, entity in entities.items():
        for name in entity.relations:
            if name in entity.fields:
                errors.append(
                    f"Entity {ename!r}: {name!r} is both a relation and a field, so the field "
                    "would replace the foreign key; rename one"
                )
        errors.extend(
            f"Entity {ename!r}: {first!r} and {name!r} differ only in upper and lower case; "
            "rename one"
            for first, name in _same_but_for_case([*entity.relations, *entity.fields])
        )
        id_name, id_field = next(iter(entity.fields.items()))
        if isinstance(id_field, LLMField) and id_field.when is not None:
            errors.append(
                f"Entity {ename!r}, field {id_name!r}: the first field identifies the row, so it "
                "cannot have a 'when' that leaves it empty"
            )
    return errors


def _faker_errors(schema: "Schema") -> list[str]:
    """Report the locales and Faker providers that the installed Faker does not have."""
    errors = []
    default_ok = True
    if schema.locale and (problem := locale_error(schema.locale)):
        default_ok = False
        errors.append(f"Schema locale: {problem}")
    for ename, entity in schema.entities.items():
        for fname, field in entity.fields.items():
            if not isinstance(field, FakerField):
                continue
            problem = locale_error(field.locale) if field.locale else None
            if problem is None and (field.locale or default_ok):
                problem = provider_error(field.provider, field.locale or schema.locale or None)
            if problem:
                errors.append(f"Entity {ename!r}, field {fname!r}: {problem}")
    return errors


class Schema(_Base):
    """A validated synthetic-dataset schema.

    Attributes:
        name: A human-readable name for the schema.
        seed: An optional global random seed for deterministic generation.
        locale: An optional default Faker locale for every ``faker`` field.
        entities: Named entity definitions.
    """

    name: str = Field(min_length=1, description="A human-readable name for the schema.")
    seed: Optional[int] = Field(
        default=None,
        description="An optional global random seed for deterministic generation.",
    )
    locale: Optional[str] = Field(
        default=None,
        description=(
            'Default Faker locale for every ``faker`` field (e.g. ``"es_ES"``), unless the '
            "field names its own. Declaring it once keeps a non-English dataset from coming "
            "out half-translated: Spanish cities next to US phone numbers."
        ),
    )
    entities: dict[str, EntityDef] = Field(
        min_length=1,
        description="Named entity definitions.",
    )

    @model_validator(mode="after")
    def _validate_references_and_cycles(self) -> "Schema":
        errors: list[str] = []
        entity_names = set(self.entities)
        errors.extend(_name_errors(self.entities))
        errors.extend(_faker_errors(self))

        for ename, entity in self.entities.items():
            rel_names = set(entity.relations)
            field_names = set(entity.fields)

            for rname, rel in entity.relations.items():
                if rel.entity not in entity_names:
                    errors.append(
                        f"Entity {ename!r}, relation {rname!r}: target entity "
                        f"{rel.entity!r} does not exist in the schema"
                    )
                if rel.constraint is not None:
                    other = rel.constraint.other
                    if other == rname:
                        errors.append(
                            f"Entity {ename!r}, relation {rname!r}: constraint cannot "
                            "reference the relation itself"
                        )
                    elif other not in rel_names:
                        errors.append(
                            f"Entity {ename!r}, relation {rname!r}: constraint references "
                            f"relation {other!r} which is not defined on this entity"
                        )

            for fname, field in entity.fields.items():
                if isinstance(field, DerivedRule):
                    key = "from" if field.formula is None else "formula"
                    for dep in field.from_fields:
                        if dep == fname:
                            errors.append(
                                f"Entity {ename!r}, field {fname!r}: {key!r} cannot "
                                "reference the field itself"
                            )
                        elif dep not in field_names:
                            errors.append(
                                f"Entity {ename!r}, field {fname!r}: {key!r} references "
                                f"field {dep!r} which does not exist in this entity"
                            )
                        elif field.formula and isinstance(entity.fields[dep], LLMField):
                            # Text is written after every formula has been computed.
                            errors.append(
                                f"Entity {ename!r}, field {fname!r}: 'formula' references "
                                f"field {dep!r}, which is generated by an llm; it can only "
                                "read faker and rule fields"
                            )
                elif isinstance(field, LLMField):
                    for ref in field.context:
                        self._validate_context_ref(errors, ename, fname, ref, field_names, entity)
                    if field.when is not None:
                        self._validate_condition(errors, ename, fname, field.when, entity)

        try:
            self.entity_order()
        except _CycleError as exc:
            errors.append(
                "Entity dependency cycle detected via relations: " + " -> ".join(exc.cycle)
            )

        for ename in self.entities:
            try:
                self.field_order(ename)
            except _CycleError as exc:
                errors.append(
                    f"Entity {ename!r}: field dependency cycle detected: " + " -> ".join(exc.cycle)
                )

        if not errors:
            # Imported here because column types are defined in terms of these models.
            from .types import formula_type_errors

            errors = formula_type_errors(self)
        if errors:
            raise ValueError("\n".join(errors))
        return self

    def _validate_condition(
        self,
        errors: list[str],
        ename: str,
        fname: str,
        condition: FieldCondition,
        entity: EntityDef,
    ) -> None:
        """Validate an ``llm`` field's ``when`` condition, appending any error.

        The deciding field must exist on the same entity and be structural: an ``llm`` field
        could itself be unset, which would make "applies to this row" depend on a value that
        may not be there. A value that the deciding field can never take is also an error —
        silently generating nothing is the worst possible outcome.
        """
        target_name = condition.field
        if target_name == fname:
            errors.append(
                f"Entity {ename!r}, field {fname!r}: 'when' cannot depend on the field itself"
            )
            return
        target = entity.fields.get(target_name)
        if target is None:
            errors.append(
                f"Entity {ename!r}, field {fname!r}: 'when' references field "
                f"{target_name!r} which does not exist in this entity"
            )
            return
        if isinstance(target, LLMField):
            errors.append(
                f"Entity {ename!r}, field {fname!r}: 'when' references field "
                f"{target_name!r}, which is generated by an llm; it must reference a "
                "faker or rule field"
            )
            return
        if isinstance(target, CategoricalRule):
            unknown = [v for v in condition.values if v not in target.choices]
            if unknown:
                errors.append(
                    f"Entity {ename!r}, field {fname!r}: 'when' expects "
                    f"{target_name!r} to be one of {unknown}, which is not among its "
                    f"choices {list(target.choices)}"
                )

    def _validate_context_ref(
        self,
        errors: list[str],
        ename: str,
        fname: str,
        ref: ContextRef,
        field_names: set[str],
        entity: EntityDef,
    ) -> None:
        """Validate a single ``llm`` context reference, appending any error."""
        if ref.relation is None:
            if ref.field == fname:
                errors.append(
                    f"Entity {ename!r}, field {fname!r}: context reference {ref.raw!r} "
                    "cannot reference the field itself"
                )
            elif ref.field not in field_names:
                errors.append(
                    f"Entity {ename!r}, field {fname!r}: context reference {ref.raw!r} "
                    f"points to field {ref.field!r} which does not exist in this entity"
                )
            return

        if ref.relation not in entity.relations:
            errors.append(
                f"Entity {ename!r}, field {fname!r}: context reference {ref.raw!r} uses "
                f"relation {ref.relation!r} which is not declared on this entity"
            )
            return

        target = entity.relations[ref.relation].entity
        if target not in self.entities:
            # The dangling relation target is already reported by the relation check.
            return
        if ref.field not in self.entities[target].fields:
            errors.append(
                f"Entity {ename!r}, field {fname!r}: context reference {ref.raw!r} points to "
                f"field {ref.field!r} which does not exist on target entity {target!r}"
            )

    def entity_order(self) -> list[str]:
        """Return entity names in generation (dependency-first) order.

        An entity depends on every entity it has a relation to; dependencies are
        generated first so foreign keys can be assigned.

        Returns:
            Entity names ordered so each entity follows all entities it references.

        Raises:
            _CycleError: If the entity relation graph contains a cycle.
        """
        deps: dict[str, set[str]] = {
            name: {rel.entity for rel in entity.relations.values() if rel.entity in self.entities}
            for name, entity in self.entities.items()
        }
        return _toposort(deps)

    def field_order(self, entity: str) -> list[str]:
        """Return the field names of ``entity`` in generation order.

        A field depends on same-entity fields it references through ``from``
        (derived rules) or through same-entity ``context`` references (llm fields).
        Cross-relation references are covered by :meth:`entity_order`.

        Args:
            entity: The entity whose field order is requested.

        Returns:
            Field names ordered so each field follows its same-entity dependencies.

        Raises:
            KeyError: If ``entity`` is not defined in the schema.
            _CycleError: If the field dependency graph contains a cycle.
        """
        if entity not in self.entities:
            raise KeyError(f"unknown entity {entity!r}")
        ent = self.entities[entity]
        deps: dict[str, set[str]] = {}
        for fname, field in ent.fields.items():
            dependencies: set[str] = set()
            if isinstance(field, DerivedRule):
                dependencies.update(f for f in field.from_fields if f in ent.fields)
            elif isinstance(field, LLMField):
                dependencies.update(
                    ref.field
                    for ref in field.context
                    if ref.relation is None and ref.field in ent.fields
                )
            deps[fname] = dependencies
        return _toposort(deps)
