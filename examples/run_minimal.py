"""Throwaway manual smoke test for the minimal generation pipeline.

This is NOT the CLI (that is a future task under ``sdg.interfaces.cli``); it is a
hand-run script to exercise :func:`sdg.pipeline.generate_dataset` end to end against
a real provider and eyeball the output.

Default provider is **Ollama**, which runs locally and needs no API key — start it
first (e.g. ``ollama serve`` with a model pulled: ``ollama pull llama3``). Swapping
to a hosted provider is a one-line change to ``PROVIDER_CONFIG`` below (set
``provider``/``model`` to e.g. ``"openai"``/``"gpt-4o-mini"``, ``"anthropic"``/
``"claude-3-5-sonnet-latest"``, or ``"gemini"``/``"gemini-1.5-flash"``); the key is
read by litellm from its standard environment variable and never handled here.

Run from the repo root::

    python examples/run_minimal.py
"""

from __future__ import annotations

from pathlib import Path

from sdg.generators.llm import LLMGenerationConfig
from sdg.pipeline import generate_dataset

# One-line provider swap: change provider/model here. Ollama needs no API key.
PROVIDER_CONFIG = LLMGenerationConfig(
    provider="ollama",
    model="qwen3:8b",
    temperature=0.7,
    max_concurrency=4,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCHEMA_PATH = _REPO_ROOT / "examples" / "schemas" / "emails.yaml"
_OUTPUT_DIR = _REPO_ROOT / "out"


def main() -> None:
    """Generate the example emails dataset and print a short summary."""
    if not _SCHEMA_PATH.exists():
        raise SystemExit(f"example schema not found: {_SCHEMA_PATH}")

    summary = generate_dataset(
        _SCHEMA_PATH,
        _OUTPUT_DIR,
        seed=42,
        provider_config=PROVIDER_CONFIG,
    )

    print(f"Output directory : {summary.output_dir}")
    print(f"Total rows       : {summary.total_rows}")
    for entity, count in summary.rows_per_entity.items():
        print(f"  - {entity}: {count} rows -> {summary.output_dir / f'{entity}.jsonl'}")
    print(f"Failures         : {summary.failure_count}")
    for failure in summary.failures:
        print(
            f"  ! entity={failure.entity!r} row={failure.row_index} "
            f"field={failure.field!r} providers_tried="
            f"{[a.provider for a in failure.attempts]}"
        )


if __name__ == "__main__":
    main()
