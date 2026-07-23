"""The :class:`Exporter` interface every concrete exporter implements.

The pipeline hands each completed ``(entity, batch)`` to :meth:`Exporter.write`, which
appends it immediately and holds no more than one batch in memory. An exporter is a
context manager so :meth:`close` (success) or :meth:`abort` (failure) runs automatically.

``close`` commits the run — flushing files and, for a publishing sink, uploading. ``abort``
releases resources without committing, so a crash mid-run never publishes a partial
dataset. :meth:`__exit__` routes to ``abort`` when the ``with`` body raised, else ``close``.
The default ``abort`` calls ``close``, which is right for a file exporter; only a sink whose
``close`` publishes needs to override it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import TracebackType
from typing import Any


class Exporter(ABC):
    """Incremental sink for generated rows, grouped per entity.

    Use as a context manager so the run is finalised or aborted automatically::

        with SomeExporter(...) as exporter:
            for entity, batch in pipeline_batches:
                exporter.write(entity, batch)
    """

    @abstractmethod
    def write(self, entity: str, rows: Sequence[dict[str, Any]]) -> None:
        """Append ``rows`` to ``entity``'s output (append, never truncate).

        Args:
            entity: The entity these rows belong to; entities are kept separate.
            rows: The batch of row dicts to append. May be empty.
        """

    @abstractmethod
    def close(self) -> None:
        """Finalise a successful run: flush, release resources, and commit output.

        Only called when the run finished without raising. Must be idempotent.
        """

    def abort(self) -> None:
        """Release resources after a failed run without committing. Must be idempotent.

        The default calls :meth:`close`; a sink whose ``close`` publishes must override
        this to tear down without publishing.
        """
        self.close()

    def __enter__(self) -> "Exporter":
        """Enter the exporter's context, returning ``self``."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Finalise on a clean exit; abort (no commit) if the ``with`` body raised."""
        if exc_type is not None:
            self.abort()
        else:
            self.close()
