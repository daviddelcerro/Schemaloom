"""Tests for the public library surface (:mod:`sdg`): what ``__all__`` promises is importable."""

from __future__ import annotations

import sdg


def test_everything_in_all_is_actually_exported() -> None:
    missing = [name for name in sdg.__all__ if not hasattr(sdg, name)]

    assert missing == []


def test_version_is_reported() -> None:
    assert sdg.__version__


def test_a_run_can_be_configured_and_launched_from_the_package_root() -> None:
    """The documented library entry point: build a RunConfig, splat it into the pipeline."""
    kwargs = sdg.RunConfig(provider="ollama", model="llama3").to_pipeline_kwargs()

    assert callable(sdg.generate_dataset)
    assert kwargs["provider_config"].model == "llama3"
