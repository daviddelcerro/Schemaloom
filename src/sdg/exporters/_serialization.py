"""Shared ``json`` fallback for the JSON-family exporters (jsonl, json_array)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any


def json_default(value: Any) -> str:
    """Serialise a value ``json`` can't: dates as ISO strings, anything else via ``str``."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)
