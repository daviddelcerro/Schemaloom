"""Tests for the public library surface (:mod:`sdg`): what ``__all__`` promises is importable."""

from __future__ import annotations

import asyncio
from typing import Any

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


def test_a_schema_can_be_drafted_from_the_package_root() -> None:
    class _Stub:
        async def generate(self, prompt: str, **kwargs: Any) -> str:
            return "name: x\nentities: {a: {count: 1, fields: {b: {generation_type: faker, provider: word}}}}"

    result = asyncio.run(sdg.draft_schema("anything", sdg.SchemaInitConfig(), provider=_Stub()))

    assert result.valid
