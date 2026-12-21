"""Unit tests for batch-level diversity metrics, via a fixed-vector stub model."""

from __future__ import annotations

import numpy as np
import pytest

from schemaloom.curation.diversity import DiversityAnalyzer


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


# ---------------------------------------------------------------------------
# Repeated phrases: what cosine similarity over whole texts cannot see
# ---------------------------------------------------------------------------


class ZeroEmbeddingModel:
    """Orthogonal vectors for any input: cosine says "diverse", whatever the words."""

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.eye(len(texts), dtype=np.float64)


def _phrase_analyzer(**kwargs: object) -> DiversityAnalyzer:
    return DiversityAnalyzer(model=ZeroEmbeddingModel(), **kwargs)


# The measured defect: six of eight incident reports blamed the same cause while the
# surrounding flight numbers, cities and delays kept the mean similarity at 0.61.
_REPORTS = [
    "Flight 708 from Pinedafort to Kathrynshire had a 171-minute delay "
    "due to an unexpected hydraulic pressure warning found before boarding.",
    "Flight 527 from South Aaronton to Frankmouth incurred 199 minutes "
    "due to an unexpected hydraulic pressure warning during the safety inspection.",
    "Flight 254 left West Brittanyfurt for Port Jeffrey 55 minutes late "
    "due to an unexpected hydraulic pressure warning raised at the gate.",
    "Flight 124 from Millerview to Francischester lost 99 minutes when a bird strike "
    "forced a full airframe inspection before departure.",
]


def test_reused_clause_is_reported_although_cosine_calls_the_batch_diverse() -> None:
    metrics = _phrase_analyzer().analyze("incident_reports", "description", _REPORTS)

    assert not metrics.low_diversity  # orthogonal vectors: similarity sees nothing
    assert metrics.repetitive
    top = metrics.repeated_phrases[0]
    assert "unexpected hydraulic pressure" in top.phrase
    assert top.values == 3


def test_a_phrase_the_rows_own_data_forces_is_not_repetition() -> None:
    """Two issues of one project both naming that project is the schema, not filler."""
    texts = [
        "The integrated global extranet project fails to release its thread locks.",
        "The integrated global extranet project drops payloads under high load.",
    ]

    without = _phrase_analyzer().analyze("issues", "description", texts)
    with_context = _phrase_analyzer().analyze(
        "issues", "description", texts, structural_values=["Integrated global extranet"]
    )

    assert without.repetitive
    assert not with_context.repetitive


def test_overlapping_windows_of_one_clause_report_once() -> None:
    metrics = _phrase_analyzer().analyze("incident_reports", "description", _REPORTS)

    # "due to an unexpected hydraulic" and "to an unexpected hydraulic pressure" are the
    # same problem seen through a sliding window.
    phrases = [phrase.phrase for phrase in metrics.repeated_phrases]
    assert len(phrases) == len(set(phrases))
    assert sum("hydraulic" in phrase for phrase in phrases) == 1


def test_a_phrase_below_the_batch_ratio_is_not_reported() -> None:
    shared = "the quick brown fox jumps"
    texts = [f"{shared} number {n}." for n in range(2)] + [f"unrelated text {n}." for n in range(8)]

    metrics = _phrase_analyzer(repetition_ratio=0.5).analyze("e", "f", texts)

    assert metrics.repetition_minimum == 5
    assert not metrics.repetitive


def test_a_clause_repeated_inside_one_value_is_not_batch_repetition() -> None:
    texts = ["the same clause twice, the same clause twice.", "something entirely different."]

    assert not _phrase_analyzer().analyze("e", "f", texts).repetitive


_EMAILS = [
    "Hi Ana, please ask Priya about Atlas before Friday.",
    "Hi Luis, Priya will send the Atlas numbers on Monday.",
    "Hi Marta, Priya and Marcus own the Atlas rollout.",
    "Hi Pedro, the budget is approved and nothing else changes.",
]


def test_a_name_the_model_keeps_inventing_is_reported_with_how_many_values_use_it() -> None:
    metrics = _phrase_analyzer().analyze(
        "email", "body", _EMAILS, structural_values=["Ana", "Luis", "Marta", "Pedro"]
    )

    assert [(n.name, n.values) for n in metrics.recurring_names] == [("Atlas", 3), ("Priya", 3)]


def test_a_name_the_rows_own_data_carries_is_not_reported() -> None:
    metrics = _phrase_analyzer().analyze(
        "email", "body", _EMAILS, structural_values=["Priya Raman", "Atlas"]
    )

    assert metrics.recurring_names == ()


def test_invalid_phrase_settings_are_rejected() -> None:
    for kwargs in ({"phrase_length": 1}, {"repetition_ratio": 1.5}):
        try:
            _phrase_analyzer(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} should have been rejected")


# ---------------------------------------------------------------------------
# Model selection: with and without the embeddings extra
# ---------------------------------------------------------------------------


def test_without_the_extra_diversity_is_judged_by_wording(without_embeddings: None) -> None:
    analyzer = DiversityAnalyzer()
    same = "The parcel reached the customer two days late because of heavy snow on route {}."
    varied = [
        "The parcel arrived two days late after heavy snow closed the mountain road.",
        "Please reset my password, the recovery link has expired again.",
        "Our finance team needs a corrected invoice before Friday.",
    ]

    assert analyzer.similarity_method == "lexical"
    assert analyzer.analyze("t", "body", [same.format(n) for n in (4, 7, 9)]).low_diversity
    assert not analyzer.analyze("t", "body", varied).low_diversity


def test_with_the_extra_diversity_uses_the_embedding_model(with_embeddings: list[str]) -> None:
    analyzer = DiversityAnalyzer()

    assert analyzer.similarity_method == "embeddings"
    assert analyzer.threshold == 0.85
    assert analyzer.analyze("t", "body", ["one", "two"]).mean_similarity == 0.0


def test_given_embeddings_replace_encoding_and_give_the_same_metrics() -> None:
    values = ["h1", "h2", "v1"]
    analyzer = _analyzer()
    expected = analyzer.analyze("post", "body", values)
    raw = analyzer._model.encode(values)
    unit = [row / np.linalg.norm(row) for row in raw]

    analyzer._model = None  # encoding again would fail
    metrics = analyzer.analyze("post", "body", values, embeddings=unit)
    assert metrics.mean_similarity == pytest.approx(expected.mean_similarity)
    assert metrics.median_similarity == pytest.approx(expected.median_similarity)


def test_a_name_from_the_prompt_is_not_reported_but_a_phrase_still_is() -> None:
    values = [
        "We told Northwind and Priya that the order is late again today.",
        "Sadly Northwind and Priya heard that the order is late again.",
    ]

    metrics = _phrase_analyzer().analyze(
        "post", "body", values, prompt="Write to Northwind about the order that is late."
    )

    assert [n.name for n in metrics.recurring_names] == ["Priya"]
    assert metrics.repeated_phrases
