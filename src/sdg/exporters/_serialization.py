"""Shared value serialisation for the file exporters.

The JSON-family exporters (``jsonl``, ``json_array``) all need the same fallback for
values ``json`` cannot encode natively — chiefly the ``datetime``/``date`` objects the
``datetime_distribution`` rule produces. Keeping it here means one definition instead of
a copy per exporter.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any


def json_default(value: Any) -> str:
    """Serialise values ``json`` cannot handle natively.

    Datetimes and dates become ISO 8601 strings; anything else falls back to its
    ``str`` form so a batch is never dropped over an unexpected type.

    Args:
        value: The value ``json`` could not encode.

    Returns:
        A string representation safe to write.
    """
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return str(value)
