"""The :class:`Exporter` interface every concrete exporter implements.

Interface shape
---------------
The pipeline streams generation as a sequence of ``(entity_name, batch)`` pairs:
structural generation produces a batch, semantic generation fills its ``llm``
fields, and (eventually) curation accepts or rejects rows — batch by batch, never
as whole-dataset phases. The exporter is the sink at the end of that loop.

Rather than have the exporter *consume* an async iterator itself, the interface is
a passive, incremental :meth:`Exporter.write` call: the pipeline owns the batch
loop (it must also interleave curation and build a run summary), and simply hands
each completed batch to the exporter as it becomes ready. The exporter appends that
batch to its output immediately and holds no more than one batch in memory.

An :class:`Exporter` is a context manager so it can own resources (open file
handles, database connections) across many :meth:`write` calls and flush/close them
deterministically. Concrete exporters open their targets lazily on first write and
release them in :meth:`close`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import TracebackType
from typing import Any


class Exporter(ABC):
    """Incremental sink for generated rows, grouped per entity.

    Implementations receive rows in batches through :meth:`write` and must not
    buffer the whole dataset: a batch is expected to be appended to durable output
    (or streamed onward) before the next batch arrives. Use the exporter as a
    context manager so :meth:`close` always runs::

        with SomeExporter(...) as exporter:
            for entity, batch in pipeline_batches:
                exporter.write(entity, batch)
    """

    @abstractmethod
    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s output.

        Called once per completed batch. Successive calls for the same entity must
        append — never truncate — so batches written earlier remain present.

        Args:
            entity: The entity these rows belong to. Rows of different entities are
                kept separate (e.g. one file, table, or split per entity).
            rows: The batch of row dicts to append. May be empty.
        """

    @abstractmethod
    def close(self) -> None:
        """Flush and release any resources held (files, connections).

        Must be idempotent: calling it twice is safe.
        """

    def __enter__(self) -> "Exporter":
        """Enter the exporter's context, returning ``self``."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the exporter on context exit, even if the body raised."""
        self.close()
