"""Batch-level diversity metrics for a set of accepted ``llm`` values.

Where dedup catches *pairs* of near-identical values, diversity measures how alike a
whole batch is, catching a bland, repetitive batch in which no two rows are close
enough to be duplicates. It is a reporting signal only: it never discards rows. It
runs per ``(entity, field)`` batch and its metrics always land in the run summary.

It computes pairwise cosine similarity over the batch's unit-normalised embeddings
and reports the mean and median of the upper triangle (each unordered pair once,
self-pairs excluded). A batch is flagged low-diversity when the mean pairwise
similarity exceeds a configurable threshold.

The embedding model is injected via the :class:`~sdg.curation.dedup.EmbeddingModel`
protocol dedup uses, so tests share one lightweight stub and stay offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .dedup import EmbeddingModel, _normalize, default_embedding_model

_DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
_DEFAULT_THRESHOLD = 0.85


@dataclass(frozen=True)
class DiversityMetrics:
    """Diversity metrics for one ``(entity, field)`` batch.

    Attributes:
        entity: The entity the batch belongs to.
        field: The ``llm`` field the batch belongs to.
        count: Number of values measured.
        mean_similarity: Mean pairwise cosine similarity (0.0 when ``count < 2``).
        median_similarity: Median pairwise cosine similarity (0.0 when ``count < 2``).
        threshold: The mean-similarity threshold used for the low-diversity flag.
        low_diversity: True when ``mean_similarity`` exceeds ``threshold``.
    """

    entity: str
    field: str
    count: int
    mean_similarity: float
    median_similarity: float
    threshold: float
    low_diversity: bool


class DiversityAnalyzer:
    """Computes per-batch diversity metrics from embedding similarity.

    Attributes:
        threshold: Mean pairwise similarity above which a batch is flagged.
    """

    def __init__(
        self,
        *,
        model: Optional[EmbeddingModel] = None,
        model_name: str = _DEFAULT_MODEL_NAME,
        threshold: float = _DEFAULT_THRESHOLD,
    ) -> None:
        """Build a diversity analyzer.

        Args:
            model: The embedding model to use. ``None`` builds the default lazily-
                loaded ``sentence-transformers`` model; tests inject a stub.
            model_name: Model identifier for the default model (ignored when ``model``
                is provided).
            threshold: Mean pairwise similarity above which the batch is flagged
                low-diversity. Must lie in ``[0.0, 1.0]``.

        Raises:
            ValueError: If ``threshold`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0] (got {threshold})")
        self._model = model if model is not None else default_embedding_model(model_name)
        self.threshold = threshold

    def analyze(self, entity: str, field: str, values: list[str]) -> DiversityMetrics:
        """Compute diversity metrics for one batch of values.

        A batch of fewer than two values has no pair to compare, so it reports zero
        similarity and is never flagged.

        Args:
            entity: The entity the batch belongs to.
            field: The ``llm`` field the batch belongs to.
            values: The accepted values for this ``(entity, field)`` batch.

        Returns:
            The batch's :class:`DiversityMetrics`.
        """
        count = len(values)
        if count < 2:
            return DiversityMetrics(
                entity=entity,
                field=field,
                count=count,
                mean_similarity=0.0,
                median_similarity=0.0,
                threshold=self.threshold,
                low_diversity=False,
            )

        matrix = np.asarray(self._model.encode(values), dtype=np.float64)
        unit = np.vstack([_normalize(row) for row in matrix])
        similarity = unit @ unit.T
        # Upper triangle excluding the diagonal: each unordered pair exactly once.
        pairs = similarity[np.triu_indices(count, k=1)]
        mean = float(np.mean(pairs))
        median = float(np.median(pairs))
        return DiversityMetrics(
            entity=entity,
            field=field,
            count=count,
            mean_similarity=mean,
            median_similarity=median,
            threshold=self.threshold,
            low_diversity=mean > self.threshold,
        )
