"""Schema loading and human-readable validation errors.

This module is the only supported entry point for turning a user-provided schema
file (YAML or JSON) into a validated :class:`~sdg.schema.models.Schema`. Pydantic's
raw :class:`ValidationError` is never surfaced to the user: it is translated into a
:class:`SchemaValidationError` whose messages name the exact entity, field, and key
that is invalid and explain why.
"""

import json
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from pydantic import ValidationError

from .models import Schema

_YAML_SUFFIXES = {".yaml", ".yml"}
_JSON_SUFFIXES = {".json"}
_VALUE_ERROR_PREFIX = "Value error, "


class SchemaValidationError(Exception):
    """Raised when a schema is structurally or semantically invalid.

    Carries both the flat, human-readable strings the CLI prints and a structured
    form the API returns, so machine consumers (the web UI) can render errors keyed
    to the exact entity/field without re-parsing a formatted blob.

    Attributes:
        messages: One human-readable message per detected problem (the CLI surface).
        errors: One structured record per problem. Each is a mapping with keys
            ``entity``, ``field``, ``key`` (any of which may be ``None`` when a
            problem is not tied to a specific location), ``message`` (the reason,
            without the location prefix the flat ``messages`` embed), and three
            machine-readable keys sourced straight from pydantic: ``type`` (pydantic's
            own error-type string, or ``None`` for records not born from a pydantic
            error), ``input`` (the offending scalar value, or ``None``), and ``ctx``
            (pydantic's error context, e.g. the allowed-values list of a
            ``literal_error``, or ``None``). Every record carries the same key set.
    """

    def __init__(self, messages: list[str], errors: Optional[list[dict[str, Any]]] = None) -> None:
        self.messages = messages
        # When a caller supplies only flat messages (e.g. a YAML/JSON parse error, an
        # unsupported extension), synthesise location-free structured records so the
        # ``errors`` attribute is always populated and shaped identically. These do not
        # originate from a pydantic error, so the machine-readable keys are ``None``.
        self.errors = (
            errors
            if errors is not None
            else [
                {
                    "entity": None,
                    "field": None,
                    "key": None,
                    "message": message,
                    "type": None,
                    "input": None,
                    "ctx": None,
                }
                for message in messages
            ]
        )
        super().__init__("\n".join(messages))


def load_schema(path: Union[str, Path]) -> Schema:
    """Load and validate a schema from a YAML or JSON file.

    The format is chosen from the file extension: ``.yaml``/``.yml`` are parsed with
    ``yaml.safe_load``; ``.json`` with the standard JSON parser.

    Args:
        path: Path to the schema file.

    Returns:
        The validated schema.

    Raises:
        FileNotFoundError: If the file does not exist.
        SchemaValidationError: If the file cannot be parsed or fails validation.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"schema file not found: {path}")

    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    try:
        if suffix in _YAML_SUFFIXES:
            data = yaml.safe_load(text)
        elif suffix in _JSON_SUFFIXES:
            data = json.loads(text)
        else:
            raise SchemaValidationError(
                [
                    f"unsupported schema file extension {suffix!r}; "
                    "use one of .yaml, .yml, or .json"
                ]
            )
    except yaml.YAMLError as exc:
        raise SchemaValidationError([f"invalid YAML in {path}: {exc}"]) from exc
    except json.JSONDecodeError as exc:
        raise SchemaValidationError([f"invalid JSON in {path}: {exc}"]) from exc

    return load_schema_from_dict(data)


def load_schema_from_dict(data: Any) -> Schema:
    """Validate an already-parsed schema mapping.

    Args:
        data: The parsed schema, expected to be a mapping.

    Returns:
        The validated schema.

    Raises:
        SchemaValidationError: If ``data`` is not a mapping or fails validation.
    """
    if not isinstance(data, dict):
        raise SchemaValidationError(
            [f"schema must be a mapping at the top level, got {type(data).__name__}"]
        )
    try:
        return Schema.model_validate(data)
    except ValidationError as exc:
        messages, errors = _translate_validation_error(exc)
        raise SchemaValidationError(messages, errors=errors) from exc


def _translate_validation_error(
    exc: ValidationError,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Translate a pydantic ``ValidationError`` into readable strings and records.

    Both surfaces are built from the same walk so the flat CLI messages and the
    structured API records never drift. The flat message embeds the location as a
    ``entity 'x', field 'y': <reason>`` prefix; the structured record keeps the
    location in dedicated ``entity``/``field``/``key`` keys and the reason in
    ``message``.

    Args:
        exc: The raw pydantic validation error.

    Returns:
        A ``(messages, errors)`` pair: one human-readable string and one structured
        mapping per detected problem, in the same order.
    """
    messages: list[str] = []
    errors: list[dict[str, Any]] = []
    for error in exc.errors():
        loc = error["loc"]
        raw_msg = error["msg"]
        if raw_msg.startswith(_VALUE_ERROR_PREFIX):
            raw_msg = raw_msg[len(_VALUE_ERROR_PREFIX) :]
        hint = _format_input_hint(error.get("input"))

        if not _has_named_location(loc):
            # Model-level errors (cycles, cross-reference problems) arrive as one
            # ValueError whose message is already several newline-joined lines, each
            # of which is a self-contained, location-free problem statement.
            for line in raw_msg.splitlines():
                if not line.strip():
                    continue
                messages.append(line)
                errors.append(
                    {
                        "entity": None,
                        "field": None,
                        "key": None,
                        "message": line,
                        **_machine_fields(error),
                    }
                )
            continue

        entity, field, relation, key = _describe_location(loc)
        prefix_parts: list[str] = []
        if entity is not None:
            prefix_parts.append(f"entity {entity!r}")
        if relation is not None:
            prefix_parts.append(f"relation {relation!r}")
        if field is not None:
            prefix_parts.append(f"field {field!r}")
        if key is not None:
            prefix_parts.append(f"key {key!r}")
        prefix = ", ".join(prefix_parts) if prefix_parts else "schema"

        reason = f"{raw_msg}{hint}"
        messages.append(f"{prefix.capitalize()}: {reason}")
        errors.append(
            {
                "entity": entity,
                # A relation-scoped problem has no field; expose the relation name
                # under ``field`` would be misleading, so keep it in ``key``.
                "field": field,
                "key": key if key is not None else relation,
                "message": reason,
                **_machine_fields(error),
            }
        )

    if not messages:
        messages.append("schema validation failed")
        errors.append(
            {
                "entity": None,
                "field": None,
                "key": None,
                "message": "schema validation failed",
                "type": None,
                "input": None,
                "ctx": None,
            }
        )
    return messages, errors


def _has_named_location(loc: tuple[Any, ...]) -> bool:
    """Return whether ``loc`` points at a specific entity/field rather than the root."""
    return "entities" in loc


def _describe_location(
    loc: tuple[Any, ...],
) -> tuple[Union[str, None], Union[str, None], Union[str, None], Union[str, None]]:
    """Extract entity, field, relation, and trailing key names from an error loc."""
    entity: Union[str, None] = None
    field: Union[str, None] = None
    relation: Union[str, None] = None
    trailing: list[str] = []

    index = 0
    parts = list(loc)
    while index < len(parts):
        token = parts[index]
        if token == "entities" and index + 1 < len(parts):
            entity = str(parts[index + 1])
            index += 2
            continue
        if token == "fields" and index + 1 < len(parts):
            field = str(parts[index + 1])
            index += 2
            continue
        if token == "relations" and index + 1 < len(parts):
            relation = str(parts[index + 1])
            index += 2
            continue
        trailing.append(str(token))
        index += 1

    key = trailing[-1] if trailing else None
    return entity, field, relation, key


def _format_input_hint(value: Any) -> str:
    """Return a short ``(got ...)`` hint for scalar offending inputs, else empty."""
    if _is_json_scalar(value):
        return f" (got {value!r})"
    return ""


def _is_json_scalar(value: Any) -> bool:
    """Return whether ``value`` is a JSON-serialisable scalar (the input-hint check)."""
    return isinstance(value, (str, int, float, bool))


def _is_json_serialisable(value: Any) -> bool:
    """Return whether ``value`` round-trips through ``json.dumps`` without raising."""
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def _machine_fields(error: dict[str, Any]) -> dict[str, Any]:
    """Extract pydantic's machine-readable ``type``/``input``/``ctx`` from a raw error.

    Every value is taken straight from the pydantic error dict, never fabricated:

    - ``type`` is pydantic's own error-type string (e.g. ``"literal_error"``,
      ``"missing"``, ``"greater_than"``, ``"value_error"``).
    - ``input`` is the offending value only when it is a JSON-serialisable scalar
      (the exact same check :func:`_format_input_hint` applies), otherwise ``None``.
    - ``ctx`` is pydantic's error context when present and JSON-serialisable. For a
      ``literal_error`` this carries the allowed-values list pydantic itself compared
      against — the single source downstream quick-fix suggestions must draw from.

    Args:
        error: One entry of :meth:`pydantic.ValidationError.errors`.

    Returns:
        A mapping with keys ``type``, ``input``, and ``ctx``.
    """
    input_value = error.get("input")
    ctx = error.get("ctx")
    return {
        "type": error["type"],
        "input": input_value if _is_json_scalar(input_value) else None,
        "ctx": ctx if ctx is not None and _is_json_serialisable(ctx) else None,
    }
