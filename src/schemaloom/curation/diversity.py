"""Batch-level diversity metrics for a set of accepted ``llm`` values.

Where dedup catches near-identical *pairs*, this measures how alike a whole batch is. It
is reporting-only (never discards rows), and it measures two different things:

* **Cosine similarity** — mean/median over the batch's unit-normalised embeddings, flagged
  above a threshold. The embedding model is injected (the same protocol dedup uses) so
  tests stay offline.
* **Repeated phrases** — how many values share a literal n-gram. Cosine is a *global*
  measure and misses a clause the model reuses verbatim inside texts that differ
  everywhere else: six of eight incident reports blamed "an unexpected hydraulic pressure
  warning" while the batch's mean similarity sat at 0.61, nowhere near any threshold,
  because the flight numbers, cities and delays around that clause pulled the vectors
  apart.

Phrases whose words come from the rows' own structural values are excluded. Two issues of
the same project naming that project is the schema working; the metric is only interested
in filler the model brought by itself.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np

from .dedup import (
    _DEFAULT_MODEL_NAME,
    METHOD_LEXICAL,
    EmbeddingModel,
    _normalize,
    default_embedding_model,
    similarity_method,
)
from .lexical import LEXICAL_DIVERSITY_THRESHOLD
from .names import RecurringName, recurring_names

_DEFAULT_THRESHOLD = 0.85
_DEFAULT_PHRASE_LENGTH = 5
_DEFAULT_REPETITION_RATIO = 0.25
# Sliding windows over one reused clause all cross the threshold together; report a handful
# of distinct ones rather than every offset of the same sentence.
_MAX_REPORTED_PHRASES = 3
# Letters only: digits and punctuation vary freely between rows and would split real matches.
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)


@dataclass(frozen=True)
class RepeatedPhrase:
    """One literal n-gram shared by several values of a batch.

    Attributes:
        phrase: The repeated words, lowercased and whitespace-normalised.
        values: How many of the batch's values contain it.
    """

    phrase: str
    values: int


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
        repeated_phrases: Literal n-grams shared by enough values to report, most shared
            first. Empty when nothing repeats.
        repetition_minimum: How many values had to share a phrase, or a name, for it to be
            reported.
        recurring_names: Invented names shared by enough values to report, most shared first.
            Empty when no name recurs.
    """

    entity: str
    field: str
    count: int
    mean_similarity: float
    median_similarity: float
    threshold: float
    low_diversity: bool
    repeated_phrases: tuple[RepeatedPhrase, ...] = ()
    repetition_minimum: int = 0
    recurring_names: tuple[RecurringName, ...] = ()

    @property
    def repetitive(self) -> bool:
        """True when at least one phrase was shared by enough values to report."""
        return bool(self.repeated_phrases)


class DiversityAnalyzer:
    """Computes per-batch diversity metrics from embedding similarity.

    Attributes:
        threshold: Mean pairwise similarity above which a batch is flagged.
        similarity_method: ``"embeddings"``, or ``"lexical"`` on the degraded fallback.
    """

    def __init__(
        self,
        *,
        model: Optional[EmbeddingModel] = None,
        model_name: str = _DEFAULT_MODEL_NAME,
        threshold: Optional[float] = None,
        phrase_length: int = _DEFAULT_PHRASE_LENGTH,
        repetition_ratio: float = _DEFAULT_REPETITION_RATIO,
    ) -> None:
        """Build a diversity analyzer.

        Args:
            model: Embedding model; ``None`` uses the shared default (tests inject a stub).
            model_name: Identifier for the default model (ignored when ``model`` is given).
            threshold: Mean pairwise similarity in ``[0.0, 1.0]`` above which a batch is flagged;
                ``None`` uses the default calibrated for the model in use.
            phrase_length: Words per n-gram compared across values. Must be at least two:
                single words repeat for grammatical reasons and say nothing.
            repetition_ratio: Fraction of a batch that must share a phrase before it is
                reported, floored at two values.

        Raises:
            ValueError: If ``threshold`` or ``repetition_ratio`` is outside ``[0.0, 1.0]``,
                or ``phrase_length`` is below two.
        """
        model = model if model is not None else default_embedding_model(model_name)
        self.similarity_method = similarity_method(model)
        if threshold is None:
            lexical = self.similarity_method == METHOD_LEXICAL
            threshold = LEXICAL_DIVERSITY_THRESHOLD if lexical else _DEFAULT_THRESHOLD
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be in [0.0, 1.0] (got {threshold})")
        if not 0.0 <= repetition_ratio <= 1.0:
            raise ValueError(f"repetition_ratio must be in [0.0, 1.0] (got {repetition_ratio})")
        if phrase_length < 2:
            raise ValueError(f"phrase_length must be at least 2 (got {phrase_length})")
        self._model = model
        self.threshold = threshold
        self.phrase_length = phrase_length
        self.repetition_ratio = repetition_ratio

    def analyze(
        self,
        entity: str,
        field: str,
        values: list[str],
        *,
        structural_values: Iterable[object] = (),
        prompt: str = "",
        embeddings: Optional[Sequence[np.ndarray]] = None,
    ) -> DiversityMetrics:
        """Compute diversity metrics for one batch (fewer than two values reports zero).

        Args:
            entity: The entity the batch belongs to.
            field: The ``llm`` field the batch belongs to.
            values: The accepted values for this ``(entity, field)`` batch.
            structural_values: Values the rows already carry (their own fields and those of
                the rows they relate to). Any phrase built from these words is the schema
                being honoured, not the model repeating itself, so it is not reported.
            prompt: The field's prompt template. A name it contains was asked for, not invented,
                so it is not reported. Its words do not excuse a repeated phrase, because
                most of them are ordinary ones.
            embeddings: Unit-normalised embeddings of ``values``, in the same order and from
                this analyzer's model, when the caller already has them. ``None`` computes them.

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

        minimum = max(2, math.ceil(count * self.repetition_ratio))
        # Read twice below, and a generator would be spent by the first.
        structural_values = list(structural_values)
        phrases = self._repeated_phrases(values, structural_values, minimum)
        names = recurring_names(values, [*structural_values, prompt], minimum=minimum)
        if embeddings is None:
            matrix = np.asarray(self._model.encode(values), dtype=np.float64)
            unit = np.vstack([_normalize(row) for row in matrix])
        else:
            unit = np.asarray(embeddings, dtype=np.float64)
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
            repeated_phrases=phrases,
            repetition_minimum=minimum,
            recurring_names=names,
        )

    def _repeated_phrases(
        self,
        values: Sequence[str],
        structural_values: Iterable[object],
        minimum: int,
    ) -> tuple[RepeatedPhrase, ...]:
        """Find n-grams shared by ``minimum`` values and not derived from the rows' data."""
        # Which values each phrase appears in, not just how many: a phrase repeated inside
        # one text is style, not batch-level repetition, and the index sets are what lets
        # one reused sentence collapse to one finding below.
        appearances: dict[str, set[int]] = {}
        for position, value in enumerate(values):
            for phrase in self._ngrams(value):
                appearances.setdefault(phrase, set()).add(position)
        if not appearances:
            return ()

        known = {word for value in structural_values for word in _WORD.findall(str(value).lower())}
        ordered = sorted(
            (
                (phrase, rows)
                for phrase, rows in appearances.items()
                if len(rows) >= minimum and not set(phrase.split()) & known
            ),
            key=lambda pair: (-len(pair[1]), pair[0]),
        )

        # A reused sentence yields one n-gram per offset. Two windows belong to the same
        # finding when they overlap in words (adjacent offsets) or land on exactly the same
        # rows (distant offsets of one template). Report the family once, not once per window.
        kept: list[tuple[str, set[int]]] = []
        overlap = self.phrase_length - 2
        for phrase, rows in ordered:
            words = set(phrase.split())
            if any(
                len(words & set(other.split())) >= overlap or rows == other_rows
                for other, other_rows in kept
            ):
                continue
            kept.append((phrase, rows))
            if len(kept) == _MAX_REPORTED_PHRASES:
                break
        return tuple(RepeatedPhrase(phrase=phrase, values=len(rows)) for phrase, rows in kept)

    def _ngrams(self, value: str) -> set[str]:
        """Return the distinct word n-grams of one value."""
        words = _WORD.findall(value.lower())
        length = self.phrase_length
        return {" ".join(words[i : i + length]) for i in range(len(words) - length + 1)}
