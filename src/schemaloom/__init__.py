"""Public library API: the same pipeline the CLI and the web UI drive.

Everything exported here is the stable surface; anything else is an implementation
detail that may move. A one-shot generation is::

    import schemaloom

    summary = schemaloom.generate_dataset(
        "schema.yaml",
        "out",
        **schemaloom.RunConfig(api_base="http://localhost:8080/v1").to_pipeline_kwargs(),
    )
    print(summary.format_summary())

:class:`RunConfig` is the shared configuration surface — the CLI, this API and the REST
layer all express a run as one — so no interface can grow behaviour the others cannot.

Secrets: no entry point here accepts a provider API key; credentials are read from the
providers' standard environment variables.
"""

from importlib.metadata import PackageNotFoundError, version

from .config import RunConfig
from .exporters.ddl import schema_ddl
from .generators.llm import LLMGenerationConfig
from .pipeline import DiscardRecord, GenerationSummary, generate_dataset
from .runs import RunManager, RunStatus
from .schema import (
    Schema,
    SchemaValidationError,
    list_templates,
    load_schema,
    load_schema_from_dict,
)
from .schema_init import SchemaDraftResult, SchemaInitConfig, draft_schema

try:
    __version__ = version("schemaloom")
except PackageNotFoundError:  # source checkout without an install
    __version__ = "0.0.0.dev0"

__all__ = [
    "DiscardRecord",
    "GenerationSummary",
    "LLMGenerationConfig",
    "RunConfig",
    "RunManager",
    "RunStatus",
    "Schema",
    "SchemaDraftResult",
    "SchemaInitConfig",
    "SchemaValidationError",
    "__version__",
    "draft_schema",
    "generate_dataset",
    "list_templates",
    "load_schema",
    "load_schema_from_dict",
    "schema_ddl",
]
