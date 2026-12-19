"""Exporters: incremental sinks that turn generated rows into files or tables.

Public surface:

- :class:`Exporter` — the interface every concrete exporter implements.
- :class:`JsonlExporter` — one ``.jsonl`` file per entity (object per line).
- :class:`CsvExporter` — one ``.csv`` file per entity.
- :class:`JsonArrayExporter` — one ``.json`` file per entity (a single JSON array).
"""

from .base import Exporter
from .csv import CsvExporter
from .json_array import JsonArrayExporter
from .jsonl import JsonlExporter

__all__ = ["Exporter", "JsonlExporter", "CsvExporter", "JsonArrayExporter"]
