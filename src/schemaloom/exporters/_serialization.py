"""How values without a type of their own are written as text, the same in every exporter."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any


def json_default(value: Any) -> str:
    """Serialise a value ``json`` can't: dates as ISO strings, anything else via ``str``."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)


def to_text(value: Any) -> Any:
    """Return ``value`` for a text column: ``None`` and text as they are, the rest as in JSON."""
    return value if value is None or isinstance(value, str) else json_default(value)
