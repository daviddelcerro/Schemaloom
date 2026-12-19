"""Throwaway manual smoke test for the minimal generation pipeline.

This is not the CLI (see ``schemaloom.interfaces.cli``); it is a
hand-run script to exercise :func:`schemaloom.pipeline.generate_dataset` end to end against
a real provider and eyeball the output.

The default is Qwen4-35B-A3B on a self-hosted OpenAI-compatible server: set
``OPENAI_BASE_URL`` to its URL and ``OPENAI_API_KEY`` to its key (any non-empty value if
it checks none). Swapping is a one-line change to ``PROVIDER_CONFIG`` below (set
``provider``/``model`` to e.g. ``"ollama"``/``"llama3"`` for a local Ollama, which needs no
key, ``"openai"``/``"gpt-4o-mini"``, ``"anthropic"``/
``"claude-5-sonnet-latest"``, or ``"gemini"``/``"gemini-3.5-flash-lite"``); the key is
read by litellm from its standard environment variable and never handled here.

Run from the repo root::

    python examples/run_minimal.py
"""

from __future__ import annotations

import logging
from pathlib import Path

from schemaloom.generators.endpoint import DEFAULT_MODEL, DEFAULT_PROVIDER
from schemaloom.generators.llm import LLMGenerationConfig
from schemaloom.pipeline import generate_dataset

# One-line provider swap: change provider/model here.
PROVIDER_CONFIG = LLMGenerationConfig(
    provider=DEFAULT_PROVIDER,
    model=DEFAULT_MODEL,
    temperature=0.7,
    max_concurrency=4,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCHEMA_PATH = _REPO_ROOT / "examples" / "schemas" / "emails.yaml"
_OUTPUT_DIR = _REPO_ROOT / "out"


def main() -> None:
    """Generate the example emails dataset and print a short summary."""
    # Application-side logging setup so the library's INFO progress logs are visible
    # (each curated row, every regeneration, every discard). Bump to DEBUG to also see
    # the per-gate pass/fail of every field.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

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

    # Fraction of llm fields that failed the consistency gate on their first attempt.
    rate = summary.consistency_first_attempt_failure_rate
    if rate is None:
        print("Consistency (1st attempt): no fields reached the consistency gate")
    else:
        print(
            f"Consistency (1st attempt): "
            f"{summary.consistency_first_attempt_failures}/"
            f"{summary.consistency_first_attempt_evaluated} fields failed ({rate:.1%})"
        )


if __name__ == "__main__":
    main()
