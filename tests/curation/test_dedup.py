"""Unit tests for embedding-based semantic de-duplication.

The embedding model is a hand-built stub mapping known strings to fixed vectors, so
the tests are deterministic, offline, and fast — no real model download. This lets us
craft exact near-duplicate and orthogonal relationships and assert the cosine-
threshold and per-(entity, field) scoping behaviour precisely.
"""

from __future__ import annotations

import numpy as np

from sdg.curation.dedup import SemanticDeduplicator


class DictEmbeddingModel:
    """Returns a fixed vector per known string; raises on anything unmapped."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = {text: np.asarray(vec, dtype=np.float64) for text, vec in vectors.items()}

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vectors[text] for text in texts])


# "a1" and "a2" point almost the same way (cosine ~0.99); "b" is orthogonal to both.
_VECTORS = {
    "a1": [1.0, 0.0],
    "a2": [0.99, 0.141],
    "b": [0.0, 1.0],
}


def _dedup(threshold: float = 0.92) -> SemanticDeduplicator:
    return SemanticDeduplicator(model=DictEmbeddingModel(_VECTORS), threshold=threshold)


def test_near_duplicate_is_flagged() -> None:
    dedup = _dedup()
    first = dedup.check("post", "body", "a1")
    assert not first.is_duplicate
    dedup.register("post", "body", first.embedding)

    second = dedup.check("post", "body", "a2")
    assert second.is_duplicate
    assert second.similarity > 0.92


def test_distinct_value_is_not_flagged() -> None:
    dedup = _dedup()
    first = dedup.check("post", "body", "a1")
    dedup.register("post", "body", first.embedding)

    distinct = dedup.check("post", "body", "b")
    assert not distinct.is_duplicate
    assert distinct.similarity < 0.5


def test_first_value_never_duplicates_itself() -> None:
    dedup = _dedup()
    result = dedup.check("post", "body", "a1")
    assert not result.is_duplicate
    assert result.similarity == 0.0


def test_scoping_two_fields_do_not_cross_flag() -> None:
    # The same near-duplicate text registered under one field must not suppress the
    # other field, even though their embeddings are nearly identical.
    dedup = _dedup()
    subject = dedup.check("post", "subject", "a1")
    dedup.register("post", "subject", subject.embedding)

    body = dedup.check("post", "body", "a2")
    assert not body.is_duplicate  # different field -> different store


def test_scoping_two_entities_do_not_cross_flag() -> None:
    dedup = _dedup()
    email = dedup.check("email", "body", "a1")
    dedup.register("email", "body", email.embedding)

    ticket = dedup.check("ticket", "body", "a2")
    assert not ticket.is_duplicate  # different entity -> different store


def test_threshold_is_respected() -> None:
    # With a threshold above the near-duplicate similarity, it is no longer a duplicate.
    dedup = _dedup(threshold=0.999)
    first = dedup.check("post", "body", "a1")
    dedup.register("post", "body", first.embedding)
    second = dedup.check("post", "body", "a2")
    assert not second.is_duplicate
