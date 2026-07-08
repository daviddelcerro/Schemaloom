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


def test_check_does_not_store_its_own_value() -> None:
    # check() must be pure: it may never register the value it is checking. A
    # self-comparison bug (eagerly storing before comparing) would make the *next*
    # check of the same value report an exact 1.000 self-match. Re-checking the
    # identical value without an intervening register() proves the store stayed empty.
    dedup = _dedup()
    first = dedup.check("post", "body", "a1")
    assert not first.is_duplicate
    assert first.similarity == 0.0

    again = dedup.check("post", "body", "a1")
    assert not again.is_duplicate
    assert again.similarity == 0.0  # would be 1.000 if the first check had stored it


def test_rejected_attempt_is_not_registered_for_the_next_attempt() -> None:
    # Mirrors the curation retry path: a first candidate is checked and then rejected
    # downstream (validation/consistency), so the pipeline never calls register(); a
    # second candidate is then checked. "a1" and "a2" are near-identical (cosine ~0.99,
    # above the 0.92 threshold), so if the rejected first attempt had leaked into the
    # store the second would be flagged. It must not be: only accepted values are stored.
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
