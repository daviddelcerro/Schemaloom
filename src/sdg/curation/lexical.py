"""Lexical similarity: the fallback used when the ``embeddings`` extra is not installed.

Represents a text by its character n-grams, hashed into a fixed-size vector, so it satisfies
the same ``EmbeddingModel`` protocol as a sentence-transformers model and the dedup and
diversity code needs no second path. It sees shared wording, not shared meaning: a copy with
a few words changed is caught, a paraphrase is not. Runs that use it say so.
"""

from __future__ import annotations

import unicodedata
import zlib
from collections import Counter

import numpy as np

# Five separated near-copies from merely similar texts best when measured on past outputs:
# distinct long texts peaked at 0.64, copies with a tenth of their words changed began at 0.83.
_NGRAM_LENGTH = 5
# Hashing noise between unrelated texts is about 1/sqrt(dim), far below any threshold here,
# while keeping one stored value at 16 KB.
_DIMENSIONS = 2048


def normalize_text(text: str) -> str:
    """Fold case, accents and punctuation away, leaving words separated by single spaces."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    kept = (
        char if char.isalnum() else " " for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join("".join(kept).split())


# Lexical cosine runs lower than embedding cosine, so the embedding thresholds do not carry
# over. Both come from the measurement above (batch means peaked at 0.45).
LEXICAL_DEDUP_THRESHOLD = 0.80
LEXICAL_DIVERSITY_THRESHOLD = 0.60


class LexicalModel:
    """Encodes texts as hashed, sublinearly weighted character n-gram counts.

    Characters rather than words, so it works unchanged on languages that do not space
    their words and tolerates inflection and typos.
    """

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one vector per text as a 2-D float array."""
        matrix = np.zeros((len(texts), _DIMENSIONS), dtype=np.float64)
        for row, text in enumerate(texts):
            # Padding makes word boundaries part of the n-grams.
            padded = f" {normalize_text(text)} "
            counts = Counter(
                padded[start : start + _NGRAM_LENGTH]
                for start in range(max(1, len(padded) - _NGRAM_LENGTH + 1))
            )
            for ngram, count in counts.items():
                # crc32, not hash(): the latter is salted per process and would make runs
                # irreproducible. One bit picks the sign so collisions cancel out on average.
                digest = zlib.crc32(ngram.encode("utf-8"))
                sign = 1.0 if digest & 1 else -1.0
                matrix[row, (digest >> 1) % _DIMENSIONS] += sign * (1.0 + np.log(count))
        return matrix
