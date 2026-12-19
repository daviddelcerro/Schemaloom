"""Fixtures shared across the suite: an installation with and without the embeddings extra."""

from __future__ import annotations

import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def no_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the developer's own ``.env`` out of every test."""
    monkeypatch.setattr("schemaloom.generators.llm.load_env_file", lambda: None)


@pytest.fixture
def without_embeddings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``sentence_transformers`` look uninstalled, whatever this environment has."""
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)


@pytest.fixture
def with_embeddings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make ``sentence_transformers`` look installed, offline; returns the models loaded.

    Every distinct text gets its own axis, so nothing distinct is ever a duplicate.
    """
    loaded: list[str] = []

    class FakeSentenceTransformer:
        def __init__(self, name: str) -> None:
            loaded.append(name)
            self._index: dict[str, int] = {}

        def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
            matrix = np.zeros((len(texts), 256))
            for row, text in enumerate(texts):
                matrix[row, self._index.setdefault(text, len(self._index))] = 1.0
            return matrix

    module = ModuleType("sentence_transformers")
    module.__spec__ = ModuleSpec("sentence_transformers", loader=None)
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return loaded
