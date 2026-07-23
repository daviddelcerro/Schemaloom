"""Batch-level diversity metrics for a set of accepted ``llm`` values.

Where dedup catches near-identical *pairs*, this measures how alike a whole batch is. It
is reporting-only (never discards rows): the mean/median pairwise cosine similarity over
the batch's unit-normalised embeddings, flagged low-diversity above a threshold. The
embedding model is injected (the same protocol dedup uses) so tests stay offline.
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
            model: Embedding model; ``None`` builds the default lazy model (tests inject a stub).
            model_name: Identifier for the default model (ignored when ``model`` is given).
            threshold: Mean pairwise similarity in ``[0.0, 1.0]`` above which a batch is flagged.

        Raises:
            ValueError: If ``threshold`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0] (got {threshold})")
        self._model = model if model is not None else default_embedding_model(model_name)
        self.threshold = threshold

    def analyze(self, entity: str, field: str, values: list[str]) -> DiversityMetrics:
        """Compute diversity metrics for one batch (fewer than two values reports zero).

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
