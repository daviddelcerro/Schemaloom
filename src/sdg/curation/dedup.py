"""Embedding-based semantic de-duplication of generated ``llm`` field values.

Catches near-identical free text that exact matching misses, via cosine similarity.
Similarity is compared only within the same ``(entity, field)`` (unrelated fields must
not cross-suppress). The embedding model is injected (default: ``sentence-transformers``
``all-MiniLM-L6-v2``; tests use a stub).

Each new value is compared against every prior accepted value for its ``(entity, field)``
— an O(n) scan, fine for the target sizes; a very large run would want an ANN index
behind this interface.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np

_DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
_DEFAULT_THRESHOLD = 0.92
# Guards against dividing by zero when normalising a degenerate (all-zero) vector.
_NORM_EPSILON = 1e-12


@runtime_checkable
class EmbeddingModel(Protocol):
    """The interface embedding-based curation goes through.

    Compatible with ``sentence_transformers.SentenceTransformer`` (its ``encode`` takes a
    list of strings and returns a 2-D array), so the real model and a test stub both fit.
    """

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one embedding row per input string as a 2-D float array."""
        ...


class _LazySentenceTransformer:
    """Loads a ``sentence-transformers`` model on first use (never at import)."""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Optional[EmbeddingModel] = None

    def _resolve(self) -> EmbeddingModel:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # lazy, optional dep

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._resolve().encode(texts), dtype=np.float64)


def default_embedding_model(model_name: str = _DEFAULT_MODEL_NAME) -> EmbeddingModel:
    """Return the default lazily-loaded ``sentence-transformers`` embedding model.

    Args:
        model_name: The ``sentence-transformers`` model identifier to load.

    Returns:
        An :class:`EmbeddingModel` that loads the underlying weights on first encode.
    """
    return _LazySentenceTransformer(model_name)


def _embed_one(model: EmbeddingModel, text: str) -> np.ndarray:
    """Embed a single string and return a unit-normalised 1-D vector."""
    matrix = np.asarray(model.encode([text]), dtype=np.float64)
    return _normalize(matrix[0])


def _normalize(vector: np.ndarray) -> np.ndarray:
    """Scale ``vector`` to unit length so a dot product equals cosine similarity."""
    norm = float(np.linalg.norm(vector))
    return vector / (norm + _NORM_EPSILON)


@dataclass(frozen=True)
class DedupResult:
    """The outcome of checking one value against previously accepted values.

    Attributes:
        is_duplicate: True when similarity to some accepted value exceeded the
            threshold.
        similarity: The highest cosine similarity found (0.0 when nothing was stored
            yet for this ``(entity, field)``).
        embedding: The value's unit-normalised embedding, so a caller that accepts the
            row can register it without re-embedding.
    """

    is_duplicate: bool
    similarity: float
    embedding: np.ndarray


class SemanticDeduplicator:
    """Flags near-duplicate values within each ``(entity, field)`` by cosine similarity.

    Accepted embeddings are stored per ``(entity, field)`` and never compared across
    keys, so unrelated fields cannot cross-suppress each other.

    Attributes:
        threshold: Cosine similarity strictly above which a value is a duplicate.
    """

    def __init__(
        self,
        *,
        model: Optional[EmbeddingModel] = None,
        model_name: str = _DEFAULT_MODEL_NAME,
        threshold: float = _DEFAULT_THRESHOLD,
    ) -> None:
        """Build a deduplicator.

        Args:
            model: Embedding model; ``None`` builds the default lazy model (tests inject a stub).
            model_name: Identifier for the default model (ignored when ``model`` is given).
            threshold: Cosine similarity in ``[0.0, 1.0]`` above which a value is a duplicate.

        Raises:
            ValueError: If ``threshold`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0] (got {threshold})")
        self._model = model if model is not None else default_embedding_model(model_name)
        self.threshold = threshold
        # (entity, field) -> stacked unit-normalised embeddings of accepted values.
        self._store: dict[tuple[str, str], list[np.ndarray]] = {}

    def check(self, entity: str, field: str, value: str) -> DedupResult:
        """Check ``value`` against accepted values for ``(entity, field)`` only.

        Does not record the value; the caller :meth:`register`s it only after the whole
        row passes every gate, so a later-rejected value never poisons the store.

        Args:
            entity: The entity the value belongs to.
            field: The ``llm`` field the value belongs to.
            value: The generated text to check.

        Returns:
            A :class:`DedupResult` with the duplicate verdict, the peak similarity, and
            the value's embedding (for a subsequent :meth:`register`).
        """
        embedding = _embed_one(self._model, value)
        stored = self._store.get((entity, field))
        if not stored:
            return DedupResult(is_duplicate=False, similarity=0.0, embedding=embedding)
        similarities = np.asarray(stored, dtype=np.float64) @ embedding
        peak = float(np.max(similarities))
        return DedupResult(
            is_duplicate=peak > self.threshold, similarity=peak, embedding=embedding
        )

    def register(self, entity: str, field: str, embedding: np.ndarray) -> None:
        """Record an accepted value's embedding so later values dedup against it.

        Args:
            entity: The entity the accepted value belongs to.
            field: The ``llm`` field the accepted value belongs to.
            embedding: The unit-normalised embedding from the value's
                :class:`DedupResult`.
        """
        self._store.setdefault((entity, field), []).append(embedding)
