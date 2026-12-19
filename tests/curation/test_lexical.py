"""Unit tests for the lexical similarity fallback (:mod:`schemaloom.curation.lexical`)."""

from __future__ import annotations

import numpy as np
import pytest

from schemaloom.curation.dedup import EmbeddingModel
from schemaloom.curation.lexical import LEXICAL_DEDUP_THRESHOLD, LexicalModel, normalize_text


def _cosine(first: str, second: str) -> float:
    vectors = LexicalModel().encode([first, second])
    return float(
        vectors[0] @ vectors[1] / (np.linalg.norm(vectors[0]) * np.linalg.norm(vectors[1]))
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Ana   GARCÍA! ", "ana garcia"),
        ("late-fee: $30", "late fee 30"),
        ("", ""),
        ("!!!", ""),
    ],
)
def test_normalize_text_folds_case_accents_punctuation_and_whitespace(
    text: str, expected: str
) -> None:
    assert normalize_text(text) == expected


def test_lexical_model_satisfies_embedding_protocol() -> None:
    assert isinstance(LexicalModel(), EmbeddingModel)


def test_encode_returns_one_row_per_text() -> None:
    matrix = LexicalModel().encode(["first text", "second text"])
    assert matrix.dtype == np.float64
    assert matrix.ndim == 2 and matrix.shape[0] == 2


def test_encode_of_empty_list_has_no_rows() -> None:
    assert LexicalModel().encode([]).shape[0] == 0


def test_encoding_is_reproducible() -> None:
    model = LexicalModel()
    assert np.array_equal(
        model.encode(["the same text twice"])[0], model.encode(["the same text twice"])[0]
    )


def test_case_accents_and_punctuation_do_not_change_similarity() -> None:
    assert _cosine("Ana García llegó tarde.", "ana garcia llego tarde") == pytest.approx(1.0)


def test_near_copy_stays_above_the_dedup_threshold() -> None:
    paragraph = (
        "The warehouse team reviewed the shipment schedule before the meeting and agreed that the "
        "delivery window should move to the afternoon so that the drivers could arrive before the "
        "stores closed for the evening. Everyone agreed to send the updated plan to the regional "
        "manager, who would confirm the new times with each supplier and report the results back to "
        "the operations group the following morning."
    )
    changed = (
        paragraph.replace("warehouse", "office")
        .replace("shipment", "parcel")
        .replace("afternoon", "noon")
    )
    assert _cosine(paragraph, changed) > LEXICAL_DEDUP_THRESHOLD


def test_unrelated_paragraphs_score_low() -> None:
    first = (
        "The recipe calls for a slow oven, a heavy pan and a patient cook, because the dough needs "
        "several hours to rise before it can be shaped and baked into a loaf that will cool on a rack."
    )
    second = (
        "The quarterly report summarised the budget, listed the outstanding invoices and asked the "
        "board to approve the new hiring plan for the engineering department before the fiscal year ends."
    )
    assert _cosine(first, second) < 0.5


def test_paraphrase_without_shared_words_is_not_caught() -> None:
    """The documented limit of the fallback: it sees shared wording, not shared meaning."""
    assert _cosine("The shipment arrived late.", "Our parcel got here behind schedule.") < (
        LEXICAL_DEDUP_THRESHOLD
    )


def test_unspaced_language_still_scores_by_shared_characters() -> None:
    base = "配送が予定より三日遅れて到着しました。"
    changed = "配送が予定より四日遅れて到着しました。"
    unrelated = "返品の手続きについて教えてください。"
    assert _cosine(base, changed) > _cosine(base, unrelated)


@pytest.mark.parametrize("text", ["", "!!!"])
def test_blank_text_encodes_to_finite_values(text: str) -> None:
    assert np.isfinite(LexicalModel().encode([text])).all()
