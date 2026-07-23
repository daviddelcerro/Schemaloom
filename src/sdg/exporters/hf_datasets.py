"""Hugging Face ``datasets`` exporter: save to disk or push to the Hub.

``datasets`` has no incremental writer, so batches stream to per-entity Parquet files in a
temp dir (via :class:`ParquetExporter`) and are loaded, cast to :class:`datasets.Features`,
and saved/pushed only at :meth:`HFExporter.close` — once the run has succeeded. :meth:`abort`
drops the staging without publishing, so a crash never pushes a partial dataset. A Hub push
authenticates with ``HF_TOKEN`` (else the ``huggingface-cli`` login); the token is never
logged.

``datasets`` and ``huggingface_hub`` are the optional ``hf`` extra, imported here so they
are only required when this exporter is selected.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Union

import datasets

from ..schema.types import ColumnType, LogicalType
from .base import Exporter
from .parquet import ParquetExporter

_logger = logging.getLogger(__name__)

# Logical type -> datasets scalar (STRING with a class list becomes a ClassLabel instead).
_VALUE_DTYPES = {
    LogicalType.STRING: "string",
    LogicalType.INT: "int64",
    LogicalType.FLOAT: "float64",
    LogicalType.BOOL: "bool",
    LogicalType.DATETIME: "timestamp[us]",
}


def _features(columns: dict[str, ColumnType]) -> "datasets.Features":
    """Build a ``datasets.Features`` from a column-type map (ClassLabel for enums)."""
    fields: dict[str, Any] = {}
    for name, col in columns.items():
        if col.logical is LogicalType.STRING and col.enum_classes is not None:
            fields[name] = datasets.ClassLabel(names=list(col.enum_classes))
        else:
            fields[name] = datasets.Value(_VALUE_DTYPES[col.logical])
    return datasets.Features(fields)


class HFExporter(Exporter):
    """Exports each entity as a Hugging Face dataset, saved to disk or pushed to the Hub.

    Attributes:
        output_dir: Where per-entity datasets are saved when not pushing to the Hub, and
            where the dataset card (``README.md``) is always written.
        repo_id: Target Hub repo (``owner/name``) to push to, or ``None`` for local
            ``save_to_disk`` only.
    """

    def __init__(
        self,
        output_dir: Union[str, Path],
        types: dict[str, dict[str, ColumnType]],
        *,
        repo_id: Optional[str] = None,
        private: bool = False,
        card_metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Create an HF exporter.

        Args:
            output_dir: Destination for local saves and the dataset card.
            types: Schema-derived ``{entity: {column: ColumnType}}`` map.
            repo_id: When set, push to this Hub repo instead of saving locally.
            private: Whether a pushed Hub repo is private. Ignored for local saves.
            card_metadata: Run metadata (schema name, generation params) for the card.
        """
        self.output_dir = Path(output_dir)
        self.repo_id = repo_id
        self._private = private
        self._card_metadata = dict(card_metadata or {})
        self._features_by_entity = {e: _features(cols) for e, cols in types.items()}
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="sdg-hf-"))
        self._parquet = ParquetExporter(self._tmp_dir, types)
        self._row_counts: dict[str, int] = {}
        self._finalized = False

    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Stream ``rows`` to the entity's staging Parquet file and count them."""
        if not rows:
            return
        self._parquet.write(entity, rows)
        self._row_counts[entity] = self._row_counts.get(entity, 0) + len(rows)

    def close(self) -> None:
        """Publish each entity, write the card, clean up. Idempotent; staging always removed."""
        if self._finalized:
            return
        self._finalized = True
        try:
            self._parquet.close()  # flush Parquet footers before loading them back
            for entity in self._row_counts:
                dataset = datasets.Dataset.from_parquet(
                    str(self._parquet.path_for(entity))
                )
                dataset = dataset.cast(self._features_by_entity[entity])
                self._publish(entity, dataset)
            self._write_card()
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def abort(self) -> None:
        """Tear down staging without loading or publishing anything. Idempotent."""
        if self._finalized:
            return
        self._finalized = True
        self._parquet.close()
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def _publish(self, entity: str, dataset: "datasets.Dataset") -> None:
        """Push ``dataset`` to the Hub, or save it under ``output_dir/<entity>``."""
        if self.repo_id is None:
            dataset.save_to_disk(str(self.output_dir / entity))
            return
        # HF_TOKEN, else the cached CLI login (token=None). Never logged.
        token = os.environ.get("HF_TOKEN")
        try:
            dataset.push_to_hub(
                self.repo_id,
                config_name=entity,
                private=self._private,
                token=token,
            )
        except Exception as exc:  # noqa: BLE001 - surface a clean, network-agnostic error
            raise RuntimeError(
                f"pushing entity {entity!r} to Hub repo {self.repo_id!r} failed: {exc}"
            ) from exc

    def _write_card(self) -> None:
        """Write a ``README.md`` dataset card with the run's metadata and row counts."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        lines = ["# Dataset card", ""]
        title = self._card_metadata.get("schema")
        if title:
            lines.append(f"Schema: **{title}**")
            lines.append("")
        lines.append(f"Generated: {generated}")
        lines.append("")
        params = {k: v for k, v in self._card_metadata.items() if k != "schema"}
        if params:
            lines.append("## Generation parameters")
            lines.append("")
            for key, value in params.items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")
        lines.append("## Rows per entity")
        lines.append("")
        for entity, count in self._row_counts.items():
            lines.append(f"- **{entity}**: {count}")
        lines.append("")
        (self.output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")
