"""The run-configuration surface shared by every interface.

One :class:`RunConfig` describes a run; the CLI, the library and the REST layer all build
one and hand :meth:`RunConfig.to_pipeline_kwargs` to
:func:`sdg.pipeline.generate_dataset`. That single mapping is what keeps the three
interfaces from drifting: a knob added here is available to all of them, and one that
cannot be expressed here belongs nowhere.

Secrets: this object never carries a provider API key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from .generators.llm import LLMGenerationConfig

DEFAULT_BATCH_SIZE = 50


@dataclass
class RunConfig:
    """The knobs a single run maps onto :func:`sdg.pipeline.generate_dataset`.

    Attributes:
        seed: Structural-generation seed override; ``None`` keeps the schema's seed.
        row_overrides: Per-entity row-count overrides, applied to the loaded schema.
        provider: LLM provider name passed to ``litellm`` (e.g. ``"ollama"``).
        model: Model name within that provider.
        output_format: Export format identifier (``jsonl``, ``csv``, ``json``, ``parquet``,
            ``hf``, ``sql``).
        output_target: Destination for the publishing formats — a Hub repo (``owner/name``)
            for ``hf``, a SQLAlchemy URL for ``sql``. ``None`` keeps both local: a
            ``save_to_disk`` dataset and a SQLite file in the output directory. Ignored by
            the file formats.
        batch_size: Rows per generation/curation/export batch.
        check_plausibility: Audit each structural batch for impossible field combinations
            (one extra LLM call per batch). Reports in the run summary; never discards.
    """

    seed: Optional[int] = None
    row_overrides: dict[str, int] = field(default_factory=dict)
    provider: str = "ollama"
    model: str = "llama3"
    output_format: str = "jsonl"
    output_target: Optional[str] = None
    batch_size: int = DEFAULT_BATCH_SIZE
    check_plausibility: bool = False

    def to_pipeline_kwargs(self) -> dict[str, Any]:
        """Return this config as keyword arguments for :func:`generate_dataset`.

        The schema path and output directory are not included: they are the run's two
        positional arguments and every interface resolves them its own way.

        Returns:
            Keyword arguments to splat into ``generate_dataset``.
        """
        return {
            "seed": self.seed,
            "row_overrides": dict(self.row_overrides),
            "provider_config": LLMGenerationConfig(provider=self.provider, model=self.model),
            "batch_size": self.batch_size,
            "output_format": self.output_format,
            "output_target": self.output_target,
            "check_plausibility": self.check_plausibility,
        }
