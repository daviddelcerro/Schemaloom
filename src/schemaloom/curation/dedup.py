"""Similarity-based de-duplication of generated ``llm`` field values.

Catches near-identical free text that exact matching misses, via cosine similarity.
Similarity is compared only within the same ``(entity, field)`` (unrelated fields must
not cross-suppress). The embedding model is injected (default: ``sentence-transformers``
``all-MiniLM-L6-v2``, or :mod:`schemaloom.curation.lexical` when the ``embeddings`` extra is not
installed; tests use a stub).

Each new value is compared against every prior accepted value for its ``(entity, field)``
— an O(n) scan, fine for the target sizes; a very large run would want an ANN index
behind this interface.
"""

from __future__ import annotations

import gc
import importlib.util
import threading
import unicodedata
import weakref
from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np

from .lexical import LEXICAL_DEDUP_THRESHOLD, LexicalModel

_DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
_DEFAULT_THRESHOLD = 0.92

# How similarity was measured; reported so a run on the fallback never passes for a full one.
METHOD_EMBEDDINGS = "embeddings"
METHOD_LEXICAL = "lexical"
# Guards against dividing by zero when normalising a degenerate (all-zero) vector.
_NORM_EPSILON = 1e-12

# Short values — titles, names, subjects — sit in a blind spot between the two diversity
# defences: cosine reads "Clockwork Heist" and "Clockwork Cartography" as different, and
# the phrase detector needs five words where these have two. A measured run produced five
# of six game titles opening "Clockwork" and four of six route names opening "Granite",
# and neither gate discarded a single row. So short values also get a lexical rule.
_DEFAULT_SHORT_MAX_WORDS = 6
_DEFAULT_OPENING_CHARS = 4
_DEFAULT_OPENING_MIN = 3
_DEFAULT_OPENING_SHARE = 0.5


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
    """Loads a ``sentence-transformers`` model on first use (never at import).

    Runs in different threads may share one instance, so loading and encoding take a lock:
    two first uses must not load twice, and the library does not promise that encoding is
    thread-safe.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._lock = threading.Lock()

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one float32 embedding row per text, the precision the model produces."""
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer  # lazy, optional dep

                self._model = SentenceTransformer(self._model_name)
            # One text at a time: padding a batch to its longest text costs far more memory
            # than the weights, and on CPU it saves at most a few milliseconds per text.
            return np.asarray(self._model.encode(texts, batch_size=1), dtype=np.float32)

    def __del__(self) -> None:
        # The library's model sits in a reference cycle, and the collector can take many runs
        # to reach it: without this, a server piles up one dead model per run.
        if self._model is not None:
            self._model = None
            gc.collect()


# Weak, so components and concurrent runs share one model while any of them uses it, and an
# idle server keeps none: loading it again takes a fraction of a second.
_live_models: weakref.WeakValueDictionary[str, _LazySentenceTransformer] = (
    weakref.WeakValueDictionary()
)
_live_models_lock = threading.Lock()


def default_embedding_model(model_name: str = _DEFAULT_MODEL_NAME) -> EmbeddingModel:
    """Return the best similarity model this installation can run.

    Args:
        model_name: The ``sentence-transformers`` model identifier to load.

    Returns:
        An :class:`EmbeddingModel` that loads the underlying weights on first encode, the
        same instance for every caller while one of them still holds it, or a
        :class:`~schemaloom.curation.lexical.LexicalModel` when ``sentence-transformers`` is not
        installed. An installed but broken package still raises on first encode: that is a
        fault to fix, not a choice to fall back from.
    """
    # find_spec looks the package up without importing it (and torch with it).
    if importlib.util.find_spec("sentence_transformers") is None:
        return LexicalModel()
    with _live_models_lock:
        model = _live_models.get(model_name)
        if model is None:
            model = _live_models[model_name] = _LazySentenceTransformer(model_name)
        return model


def similarity_method(model: EmbeddingModel) -> str:
    """Return :data:`METHOD_LEXICAL` for the fallback model, else :data:`METHOD_EMBEDDINGS`."""
    return METHOD_LEXICAL if isinstance(model, LexicalModel) else METHOD_EMBEDDINGS


def _embed_one(model: EmbeddingModel, text: str) -> np.ndarray:
    """Embed a single string and return a unit-normalised 1-D vector.

    Keeps the model's own precision: these vectors are stored for the whole run, and widening
    float32 embeddings to float64 would double the store without adding information.
    """
    matrix = np.asarray(model.encode([text]))
    return _normalize(matrix[0])


def _normalize(vector: np.ndarray) -> np.ndarray:
    """Scale ``vector`` to unit length so a dot product equals cosine similarity."""
    norm = float(np.linalg.norm(vector))
    return vector / (norm + _NORM_EPSILON)


def _opening(value: str, chars: int) -> str:
    """Return a value's normalised leading characters, or ``""`` if there are too few.

    Characters rather than words, so the rule reads a language that does not space its
    words the same way it reads one that does. Case, accents and punctuation are folded
    away so ``"Clockwork Heist"`` and ``"clockwork-cartography"`` share an opening.
    """
    decomposed = unicodedata.normalize("NFKD", value.strip().casefold())
    kept = [character for character in decomposed if character.isalnum()]
    return "".join(kept[:chars]) if len(kept) >= chars else ""


class _VectorStore:
    """Accepted vectors of one field in a single array that doubles as it fills.

    Comparing against a list would copy every stored vector into a new array on each check.
    """

    def __init__(self, first: np.ndarray) -> None:
        self._rows = np.empty((16, first.shape[0]), dtype=first.dtype)
        self._count = 0
        self.add(first)

    def add(self, vector: np.ndarray) -> None:
        """Append one vector."""
        if self._count == len(self._rows):
            grown = np.empty((2 * self._count, self._rows.shape[1]), dtype=self._rows.dtype)
            grown[: self._count] = self._rows
            self._rows = grown
        self._rows[self._count] = vector
        self._count += 1

    def remove(self, vector: np.ndarray) -> None:
        """Drop one stored copy of ``vector``, if there is one."""
        matches = np.flatnonzero((self._rows[: self._count] == vector).all(axis=1))
        if matches.size:
            self._count -= 1
            self._rows[matches[0]] = self._rows[self._count]

    def peak_similarity(self, vector: np.ndarray) -> float:
        """Return the highest dot product between ``vector`` and the stored ones."""
        if self._count == 0:
            return 0.0
        return float(np.max(self._rows[: self._count] @ vector))


@dataclass(frozen=True)
class DedupResult:
    """The outcome of checking one value against previously accepted values.

    Attributes:
        is_duplicate: True when similarity to some accepted value exceeded the
            threshold, or when a short value repeated an already-dominant opening.
        similarity: The highest cosine similarity found (0.0 when nothing was stored
            yet for this ``(entity, field)``).
        embedding: The value's unit-normalised embedding, so a caller that accepts the
            row can register it without re-embedding.
        reason: Why the value was rejected, when the cause was not cosine similarity.
            ``None`` leaves the caller to describe the similarity itself.
    """

    is_duplicate: bool
    similarity: float
    embedding: np.ndarray
    reason: Optional[str] = None


class SemanticDeduplicator:
    """Flags near-duplicate values within each ``(entity, field)`` by cosine similarity.

    Accepted embeddings are stored per ``(entity, field)`` and never compared across
    keys, so unrelated fields cannot cross-suppress each other.

    Attributes:
        threshold: Cosine similarity strictly above which a value is a duplicate.
        similarity_method: ``"embeddings"``, or ``"lexical"`` on the degraded fallback.
    """

    def __init__(
        self,
        *,
        model: Optional[EmbeddingModel] = None,
        model_name: str = _DEFAULT_MODEL_NAME,
        threshold: Optional[float] = None,
        short_max_words: int = _DEFAULT_SHORT_MAX_WORDS,
        opening_chars: int = _DEFAULT_OPENING_CHARS,
        opening_min: int = _DEFAULT_OPENING_MIN,
        opening_share: float = _DEFAULT_OPENING_SHARE,
    ) -> None:
        """Build a deduplicator.

        Args:
            model: Embedding model; ``None`` uses the shared default (tests inject a stub).
            model_name: Identifier for the default model (ignored when ``model`` is given).
            threshold: Cosine similarity in ``[0.0, 1.0]`` above which a value is a duplicate;
                ``None`` uses the default calibrated for the model in use.
            short_max_words: Values with at most this many words get the opening rule; longer
                prose is left to cosine and the phrase detector.
            opening_chars: How many leading characters make up the opening compared.
            opening_min: How many accepted values must already share an opening before it can
                reject anything, so a small batch is never judged on one or two values.
            opening_share: Fraction of the field's accepted values an opening must reach to
                start rejecting.

        Raises:
            ValueError: If ``threshold`` or ``opening_share`` is outside ``[0.0, 1.0]``.
        """
        model = model if model is not None else default_embedding_model(model_name)
        self.similarity_method = similarity_method(model)
        if threshold is None:
            lexical = self.similarity_method == METHOD_LEXICAL
            threshold = LEXICAL_DEDUP_THRESHOLD if lexical else _DEFAULT_THRESHOLD
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0] (got {threshold})")
        if not 0.0 <= opening_share <= 1.0:
            raise ValueError(f"opening_share must be in [0.0, 1.0] (got {opening_share})")
        self._model = model
        self.threshold = threshold
        self.short_max_words = short_max_words
        self.opening_chars = opening_chars
        self.opening_min = opening_min
        self.opening_share = opening_share
        # (entity, field) -> unit-normalised embeddings of accepted values.
        self._store: dict[tuple[str, str], _VectorStore] = {}
        # (entity, field) -> how many accepted short values began with each opening.
        self._openings: dict[tuple[str, str], dict[str, int]] = {}

    def check(self, entity: str, field: str, value: str) -> DedupResult:
        """Check ``value`` against accepted values for ``(entity, field)`` only.

        Does not record the value; the caller :meth:`register`s it once it passes every gate,
        and :meth:`unregister`s it if its row ends up discarded.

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
        peak = 0.0
        if stored is not None:
            peak = stored.peak_similarity(embedding)
            if peak > self.threshold:
                return DedupResult(is_duplicate=True, similarity=peak, embedding=embedding)
        crowded = self._crowded_opening(entity, field, value)
        if crowded is not None:
            return DedupResult(
                is_duplicate=True, similarity=peak, embedding=embedding, reason=crowded
            )
        return DedupResult(is_duplicate=False, similarity=peak, embedding=embedding)

    def _crowded_opening(self, entity: str, field: str, value: str) -> Optional[str]:
        """Return why a short value's opening is already over-used, or ``None``.

        Deliberately blunt: it cannot tell a naming convention (every pharmacy really is
        called "Farmacia X") from a model that ran out of ideas, because nothing lexical
        can. It waits for an opening to both repeat ``opening_min`` times and dominate
        ``opening_share`` of the field before rejecting, and every bound is a constructor
        argument, so a schema that genuinely wants a shared prefix can raise them.
        """
        if len(value.split()) > self.short_max_words:
            return None
        opening = _opening(value, self.opening_chars)
        counts = self._openings.get((entity, field))
        if not opening or not counts:
            return None
        seen, total = counts.get(opening, 0), sum(counts.values())
        if seen < self.opening_min or seen < total * self.opening_share:
            return None
        return (
            f"opening {opening!r} already begins {seen} of {total} accepted values for "
            f"this field; short values need distinct openings"
        )

    def register(self, entity: str, field: str, embedding: np.ndarray, value: str = "") -> None:
        """Record an accepted value so later values dedup against it.

        Args:
            entity: The entity the accepted value belongs to.
            field: The ``llm`` field the accepted value belongs to.
            embedding: The unit-normalised embedding from the value's
                :class:`DedupResult`.
            value: The accepted text. Omitting it keeps the embedding store correct but
                leaves the opening rule with nothing to compare against.
        """
        stored = self._store.get((entity, field))
        if stored is None:
            self._store[(entity, field)] = _VectorStore(embedding)
        else:
            stored.add(embedding)
        if value and len(value.split()) <= self.short_max_words:
            opening = _opening(value, self.opening_chars)
            if opening:
                counts = self._openings.setdefault((entity, field), {})
                counts[opening] = counts.get(opening, 0) + 1

    def unregister(self, entity: str, field: str, embedding: np.ndarray, value: str = "") -> None:
        """Forget a value whose row was discarded, so it blocks no later one.

        Args:
            entity: The entity the value belongs to.
            field: The ``llm`` field the value belongs to.
            embedding: The embedding it was registered with.
            value: The text it was registered with.
        """
        stored = self._store.get((entity, field))
        if stored is not None:
            stored.remove(embedding)
        counts = self._openings.get((entity, field), {})
        opening = _opening(value, self.opening_chars)
        if len(value.split()) <= self.short_max_words and counts.get(opening):
            counts[opening] -= 1
