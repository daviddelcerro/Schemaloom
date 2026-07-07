"""Unit tests for batch-level diversity metrics.

The embedding model is a hand-built stub so the tests are deterministic and offline.
Homogeneous and varied batches are crafted from fixed vectors to assert the flag and
the reported metrics without a real model download.
"""

from __future__ import annotations

import numpy as np

from sdg.curation.diversity import DiversityAnalyzer


class DictEmbeddingModel:
    """Returns a fixed vector per known string; raises on anything unmapped."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = {text: np.asarray(vec, dtype=np.float64) for text, vec in vectors.items()}

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vectors[text] for text in texts])


# Three nearly-identical vectors (a homogeneous batch) and three orthogonal ones.
_VECTORS = {
    "h1": [1.0, 0.02, 0.0],
    "h2": [1.0, 0.0, 0.02],
    "h3": [0.99, 0.01, 0.01],
    "v1": [1.0, 0.0, 0.0],
    "v2": [0.0, 1.0, 0.0],
    "v3": [0.0, 0.0, 1.0],
}


def _analyzer(threshold: float = 0.85) -> DiversityAnalyzer:
    return DiversityAnalyzer(model=DictEmbeddingModel(_VECTORS), threshold=threshold)


def test_homogeneous_batch_is_flagged() -> None:
    metrics = _analyzer().analyze("post", "body", ["h1", "h2", "h3"])
    assert metrics.low_diversity
    assert metrics.mean_similarity > 0.85
    assert metrics.count == 3


def test_varied_batch_is_not_flagged() -> None:
    metrics = _analyzer().analyze("post", "body", ["v1", "v2", "v3"])
    assert not metrics.low_diversity
    assert metrics.mean_similarity < 0.1


def test_single_value_batch_is_not_flagged() -> None:
    metrics = _analyzer().analyze("post", "body", ["v1"])
    assert not metrics.low_diversity
    assert metrics.count == 1
    assert metrics.mean_similarity == 0.0


def test_metrics_carry_entity_and_field() -> None:
    metrics = _analyzer().analyze("email", "subject", ["v1", "v2"])
    assert metrics.entity == "email"
    assert metrics.field == "subject"
    assert metrics.threshold == 0.85


def test_median_is_reported() -> None:
    metrics = _analyzer().analyze("post", "body", ["h1", "h2", "h3"])
    assert 0.0 <= metrics.median_similarity <= 1.0
