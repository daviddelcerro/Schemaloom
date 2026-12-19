"""Unit tests for embedding-based semantic de-duplication, via a fixed-vector stub model."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from schemaloom.curation.dedup import SemanticDeduplicator, default_embedding_model
from schemaloom.curation.diversity import DiversityAnalyzer
from schemaloom.curation.lexical import LEXICAL_DEDUP_THRESHOLD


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


class OrthogonalEmbeddingModel:
    """Gives every distinct string its own axis, so cosine never flags anything.

    Isolates the lexical opening rule: whatever it rejects, the embeddings did not.
    """

    _DIM = 64

    def __init__(self) -> None:
        self._index: dict[str, int] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self._DIM), dtype=np.float64)
        for row, text in enumerate(texts):
            matrix[row, self._index.setdefault(text, len(self._index)) % self._DIM] = 1.0
        return matrix


def _lexical(**overrides: object) -> SemanticDeduplicator:
    return SemanticDeduplicator(model=OrthogonalEmbeddingModel(), **overrides)


def _accept_all(dedup: SemanticDeduplicator, values: list[str]) -> list[str]:
    """Feed values through check/register in order; return the ones that were accepted."""
    accepted = []
    for value in values:
        result = dedup.check("game", "title", value)
        if not result.is_duplicate:
            dedup.register("game", "title", result.embedding, value)
            accepted.append(value)
    return accepted


def test_short_values_sharing_an_opening_are_rejected() -> None:
    """The measured defect: five of six generated game titles began "Clockwork"."""
    titles = [
        "Clockwork Conspiracy: Gears of Greed",
        "Clockwork Cartography",
        "Clockwork Heist",
        "Clockwork Conundrum",
        "Clockwork Syndicate",
        "Throne of Whispers",
    ]

    accepted = _accept_all(_lexical(), titles)

    assert accepted == titles[:3] + ["Throne of Whispers"]


def test_the_rejection_reason_names_the_opening_not_a_cosine() -> None:
    dedup = _lexical()
    _accept_all(dedup, ["Granite Whispers", "Granite Symphony", "Granite Shroud"])

    result = dedup.check("game", "title", "Granite Phantoms")

    assert result.is_duplicate
    assert result.reason is not None
    assert "'gran'" in result.reason


def test_an_opening_below_the_minimum_is_left_alone() -> None:
    """Two values may share an opening: a naming convention is not a defect."""
    values = ["Omepranor", "Omeprotect", "Ibuflam"]

    assert _accept_all(_lexical(), values) == values


def test_a_minority_opening_survives_a_larger_field() -> None:
    """Three shared openings out of ten is under the share, so nothing is rejected."""
    shared = [f"Alpha {n}" for n in range(3)]
    varied = [
        "Boreal cut",
        "Cinder rise",
        "Delta arc",
        "Ember fall",
        "Fjord line",
        "Gale mark",
        "Harbour end",
    ]

    assert _accept_all(_lexical(), shared + varied) == shared + varied


def test_long_prose_is_left_to_cosine_and_the_phrase_detector() -> None:
    """The rule is for names and titles; long text opening alike is not evidence."""
    values = [
        f"The station reported an unusual reading on the {n}th of the month, well outside"
        f" the seasonal range recorded in previous years."
        for n in range(5)
    ]

    assert _accept_all(_lexical(), values) == values


def test_the_opening_rule_reads_a_language_without_spaces() -> None:
    """Being character-based rather than word-based, it works with no spaces at all."""
    values = ["特製味噌ラーメン", "特製味噌つけ麺", "特製味噌まぜそば", "特製味噌担々麺"]

    assert _accept_all(_lexical(), values) == values[:3]


def test_the_opening_length_is_the_knob_for_a_dense_script() -> None:
    """Four characters of Japanese carry about as much as four English words.

    ``特製味噌`` and ``特製醤油`` already differ by the default opening, so a script that
    packs more meaning per character wants a shorter one — which is why the length is an
    argument rather than a constant.
    """
    values = ["特製味噌ラーメン", "特製醤油ラーメン", "特製塩ラーメン", "特製豚骨ラーメン"]

    assert _accept_all(_lexical(), values) == values
    assert _accept_all(_lexical(opening_chars=2), values) == values[:3]


def test_thresholds_are_tunable_for_a_schema_that_wants_a_shared_prefix() -> None:
    values = ["Farmacia Central", "Farmacia del Prado", "Farmacia Nueva", "Farmacia Sur"]

    assert _accept_all(_lexical(opening_min=99), values) == values


def test_opening_share_outside_the_unit_interval_is_rejected() -> None:
    with pytest.raises(ValueError, match="opening_share"):
        _lexical(opening_share=1.5)


# ---------------------------------------------------------------------------
# Model selection: with and without the embeddings extra
# ---------------------------------------------------------------------------

_NOTICE = (
    "The invoice for the March maintenance visit is still unpaid, so the account team has "
    "paused new work orders until the payment arrives and the balance is settled."
)


def test_without_the_extra_dedup_falls_back_to_wording(without_embeddings: None) -> None:
    dedup = SemanticDeduplicator()
    dedup.register("ticket", "body", dedup.check("ticket", "body", _NOTICE).embedding, _NOTICE)

    assert dedup.similarity_method == "lexical"
    assert dedup.threshold == LEXICAL_DEDUP_THRESHOLD
    assert dedup.check("ticket", "body", _NOTICE.replace("March", "April")).is_duplicate
    assert not dedup.check(
        "ticket", "body", "The printer on the second floor jams whenever it prints on both sides."
    ).is_duplicate


def test_with_the_extra_dedup_uses_the_embedding_model(with_embeddings: list[str]) -> None:
    dedup = SemanticDeduplicator()

    assert dedup.similarity_method == "embeddings"
    assert dedup.threshold == 0.92
    assert with_embeddings == []  # loading the weights waits for the first value
    dedup.check("ticket", "body", _NOTICE)
    assert with_embeddings == ["all-MiniLM-L6-v2"]


def test_default_components_share_one_loaded_model(with_embeddings: list[str]) -> None:
    dedup, diversity = SemanticDeduplicator(), DiversityAnalyzer()

    dedup.check("ticket", "body", _NOTICE)
    diversity.analyze("ticket", "body", ["one", "two"])

    assert with_embeddings == ["all-MiniLM-L6-v2"]


def test_concurrent_first_use_loads_the_model_once(
    with_embeddings: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs on the API server share the process, so their first values can race."""
    fake = sys.modules["sentence_transformers"].SentenceTransformer
    load = fake.__init__

    def slow_load(self: object, name: str) -> None:
        time.sleep(0.05)  # wide enough for every thread to arrive while the first one loads
        load(self, name)

    monkeypatch.setattr(fake, "__init__", slow_load)
    runs = [SemanticDeduplicator() for _ in range(4)]

    with ThreadPoolExecutor(len(runs)) as pool:
        list(pool.map(lambda run: run.check("ticket", "body", _NOTICE), runs))

    assert with_embeddings == ["all-MiniLM-L6-v2"]


def test_the_model_is_freed_with_its_last_user(
    with_embeddings: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real model is part of a reference cycle, so dropping it is not enough."""
    fake = sys.modules["sentence_transformers"].SentenceTransformer
    load = fake.__init__
    loaded: list[weakref.ref] = []

    def cyclic_load(self: object, name: str) -> None:
        load(self, name)
        self.card = self  # type: ignore[attr-defined]
        loaded.append(weakref.ref(self))

    monkeypatch.setattr(fake, "__init__", cyclic_load)
    dedup = SemanticDeduplicator()
    dedup.check("ticket", "body", _NOTICE)
    assert loaded[0]() is not None

    del dedup

    assert loaded[0]() is None


def test_stored_embeddings_keep_the_precision_of_the_model(with_embeddings: list[str]) -> None:
    assert default_embedding_model().encode(["one"]).dtype == np.float32
    assert SemanticDeduplicator().check("ticket", "body", _NOTICE).embedding.dtype == np.float32


def test_an_explicit_threshold_wins_on_the_fallback(without_embeddings: None) -> None:
    assert SemanticDeduplicator(threshold=0.5).threshold == 0.5


def test_importing_the_package_never_imports_the_embedding_library() -> None:
    """Deferred import: start-up must not pay for torch, nor fail without it."""
    code = (
        "import sys, schemaloom, schemaloom.interfaces.api; "
        "sys.exit(any(name in sys.modules for name in ('sentence_transformers', 'torch')))"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}

    assert subprocess.run([sys.executable, "-c", code], env=env, check=False).returncode == 0


def test_every_stored_value_is_still_compared_after_the_store_grows() -> None:
    class OneHot:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.eye(64, dtype=np.float32)[[int(text) for text in texts]]

    dedup = SemanticDeduplicator(model=OneHot())
    for number in range(40):
        result = dedup.check("e", "f", str(number))
        assert not result.is_duplicate
        dedup.register("e", "f", result.embedding)

    assert all(dedup.check("e", "f", str(number)).is_duplicate for number in range(40))
    assert not dedup.check("e", "f", "41").is_duplicate


def test_an_unregistered_value_blocks_nothing() -> None:
    class OneHot:
        def encode(self, texts: list[str]) -> np.ndarray:
            return np.eye(8, dtype=np.float32)[[int(text[-1]) for text in texts]]

    dedup = SemanticDeduplicator(model=OneHot())
    values = [f"Clockwork {number}" for number in range(3)]
    for value in values:
        dedup.register("e", "f", dedup.check("e", "f", value).embedding, value)
    assert "opening" in (dedup.check("e", "f", "Clockwork 5").reason or "")

    dedup.unregister("e", "f", dedup.check("e", "f", values[0]).embedding, values[0])
    assert not dedup.check("e", "f", values[0]).is_duplicate
    assert not dedup.check("e", "f", "Clockwork 5").is_duplicate
    assert dedup.check("e", "f", values[2]).is_duplicate

    for value in values[1:]:
        dedup.unregister("e", "f", dedup.check("e", "f", value).embedding, value)
    assert dedup.check("e", "f", values[1]).similarity == 0.0
