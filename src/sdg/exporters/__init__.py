"""Exporters: incremental sinks that turn generated rows into files or tables.

Public surface:

- :class:`Exporter` — the interface every concrete exporter implements.
- :class:`JsonlExporter` — one ``.jsonl`` file per entity, written incrementally.
"""

from .base import Exporter
from .jsonl import JsonlExporter

__all__ = ["Exporter", "JsonlExporter"]
