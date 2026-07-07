"""Schema loading and human-readable validation errors.

This module is the only supported entry point for turning a user-provided schema
file (YAML or JSON) into a validated :class:`~sdg.schema.models.Schema`. Pydantic's
raw :class:`ValidationError` is never surfaced to the user: it is translated into a
:class:`SchemaValidationError` whose messages name the exact entity, field, and key
that is invalid and explain why.
"""

import json
from pathlib import Path
from typing import Any, Union

import yaml
from pydantic import ValidationError

from .models import Schema

_YAML_SUFFIXES = {".yaml", ".yml"}
_JSON_SUFFIXES = {".json"}
_VALUE_ERROR_PREFIX = "Value error, "


class SchemaValidationError(Exception):
    """Raised when a schema is structurally or semantically invalid.

    Attributes:
        messages: One human-readable message per detected problem.
    """

    def __init__(self, messages: list[str]) -> None:
        self.messages = messages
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
        raise SchemaValidationError(_format_validation_error(exc)) from exc


def _format_validation_error(exc: ValidationError) -> list[str]:
    """Translate a pydantic ``ValidationError`` into readable, named messages."""
    messages: list[str] = []
    for error in exc.errors():
        loc = error["loc"]
        raw_msg = error["msg"]
        if raw_msg.startswith(_VALUE_ERROR_PREFIX):
            raw_msg = raw_msg[len(_VALUE_ERROR_PREFIX) :]

        if not _has_named_location(loc):
            messages.extend(line for line in raw_msg.splitlines() if line.strip())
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

        message = f"{prefix.capitalize()}: {raw_msg}"
        message += _format_input_hint(error.get("input"))
        messages.append(message)

    return messages or ["schema validation failed"]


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
    if isinstance(value, (str, int, float, bool)):
        return f" (got {value!r})"
    return ""
