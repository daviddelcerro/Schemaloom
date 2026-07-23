"""Unit tests for embedding-based semantic de-duplication, via a fixed-vector stub model."""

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


def test_check_does_not_store_its_own_value() -> None:
    # check() must be pure: re-checking the same value without register() must stay 0.0
    # (a store-before-compare bug would report a 1.000 self-match).
    dedup = _dedup()
    first = dedup.check("post", "body", "a1")
    assert not first.is_duplicate
    assert first.similarity == 0.0

    again = dedup.check("post", "body", "a1")
    assert not again.is_duplicate
    assert again.similarity == 0.0  # would be 1.000 if the first check had stored it


def test_rejected_attempt_is_not_registered_for_the_next_attempt() -> None:
    # Curation retry path: a rejected first candidate is never register()ed, so the
    # near-identical second candidate ("a2" vs "a1", ~0.99) must not be flagged.
    dedup = _dedup()
    first = dedup.check("post", "body", "a1")
    assert not first.is_duplicate  # empty store -> clean
    # First attempt rejected downstream: register() is intentionally NOT called.

    second = dedup.check("post", "body", "a2")
    assert not second.is_duplicate
    assert second.similarity == 0.0  # 0.99 if the rejected attempt had poisoned the store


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
