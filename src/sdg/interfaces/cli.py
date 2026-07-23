"""Command-line interface for the synthetic data generator.

The CLI is a thin wrapper over the same pipeline the library and API drive: it maps
command-line flags onto :func:`sdg.pipeline.generate_dataset` and
:func:`sdg.schema.loader.load_schema`, adding no generation or curation logic of its
own. There are two commands:

- ``sdg generate <schema_path>`` — run the full pipeline and write the dataset.
- ``sdg validate <schema_path>`` — load and validate a schema only, reporting its
  entity and per-entity field generation order.

Progress: ``generate`` reuses the pipeline's existing INFO-level logging rather than
building a second progress mechanism. ``--quiet`` raises the threshold to warnings,
``--verbose`` lowers it to the pipeline's per-gate DEBUG output.

Error handling: any failure at the CLI boundary is reported as a single clean line
(no traceback) and exits non-zero. ``--debug`` re-raises so the full traceback is
shown, for troubleshooting.

Secrets: this module never reads, prints, or accepts provider API keys. The provider
name and model are selected here; ``litellm`` reads credentials from its standard
environment variables downstream.
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import typer

from ..generators.llm import LLMGenerationConfig
from ..pipeline import GenerationSummary, generate_dataset
from ..schema.loader import SchemaValidationError, load_schema
from ..schema.models import Schema

app = typer.Typer(
    name="sdg",
    help="Domain-agnostic synthetic dataset generator.",
    no_args_is_help=True,
    add_completion=False,
)

_LOG_HANDLER_NAME = "sdg-cli"


class Provider(str, Enum):
    """A supported LLM provider name, passed through to ``litellm``.

    The set mirrors the providers the semantic layer documents (Ollama for local
    models, plus the three hosted providers). Adding a provider is extending this
    enum; nothing else in the CLI branches on the value.
    """

    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class OutputFormat(str, Enum):
    """A supported export format.

    Each member maps to one pipeline exporter. This enum exists so a new format is added
    by extending it, not by widening a free-form string; its values are the same strings
    the pipeline's exporter mapping keys on.
    """

    JSONL = "jsonl"
    CSV = "csv"
    JSON = "json"
    PARQUET = "parquet"
    HF = "hf"


def _configure_logging(*, quiet: bool, verbose: bool) -> None:
    """Route the pipeline's ``sdg`` logging to stderr at the requested level.

    Library code never calls ``logging.basicConfig``; the CLI is the application, so
    it installs the handler here. ``--quiet`` and ``--verbose`` are mutually adjusted
    into a single level. The handler is named and de-duplicated so repeated in-process
    invocations (e.g. under a test runner) do not stack handlers.

    Args:
        quiet: Suppress progress (show warnings and errors only).
        verbose: Show the pipeline's per-gate DEBUG output.
    """
    if quiet:
        level = logging.WARNING
    elif verbose:
        level = logging.DEBUG
    else:
        level = logging.INFO

    logger = logging.getLogger("sdg")
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers = [h for h in logger.handlers if h.name != _LOG_HANDLER_NAME]

    handler = logging.StreamHandler()  # stderr; keeps stdout clean for the summary
    handler.name = _LOG_HANDLER_NAME
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)


def _parse_row_overrides(rows: Optional[list[str]]) -> dict[str, int]:
    """Parse repeatable ``--rows entity=N`` options into a mapping.

    Args:
        rows: The raw ``entity=N`` strings, or ``None``.

    Returns:
        A mapping of entity name to its overriding positive row count. Empty when no
        override is given.

    Raises:
        typer.BadParameter: If any entry is malformed or its count is not a positive
            integer.
    """
    overrides: dict[str, int] = {}
    for item in rows or []:
        name, sep, raw = item.partition("=")
        name = name.strip()
        if not sep or not name:
            raise typer.BadParameter(
                f"expected 'entity=N', got {item!r}", param_hint="--rows"
            )
        try:
            count = int(raw)
        except ValueError:
            raise typer.BadParameter(
                f"row count for {name!r} must be an integer, got {raw!r}",
                param_hint="--rows",
            ) from None
        if count <= 0:
            raise typer.BadParameter(
                f"row count for {name!r} must be a positive integer, got {count}",
                param_hint="--rows",
            )
        overrides[name] = count
    return overrides


def _fail(message: str) -> None:
    """Print a single-line error to stderr and exit non-zero."""
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=1)


@app.command()
def generate(
    schema_path: Path = typer.Argument(
        ..., help="Path to the schema file (YAML or JSON)."
    ),
    output_dir: Path = typer.Option(
        Path("./out"),
        "--output-dir",
        "-o",
        help="Directory to write the per-entity output files into.",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed for structural generation; overrides the schema's seed.",
    ),
    provider: Provider = typer.Option(
        Provider.OLLAMA,
        "--provider",
        help="LLM provider for free-text fields (only used if the schema has llm fields).",
    ),
    model: str = typer.Option(
        "llama3",
        "--model",
        help="Model name within the chosen provider.",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.JSONL,
        "--format",
        help="Export format.",
    ),
    rows: Optional[list[str]] = typer.Option(
        None,
        "--rows",
        help="Per-entity row-count override, e.g. --rows person=20 (repeatable).",
    ),
    quiet: bool = typer.Option(
        False, "--quiet", help="Suppress progress output (warnings and errors only)."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", help="Show detailed per-gate curation progress (DEBUG)."
    ),
    debug: bool = typer.Option(
        False, "--debug", help="Re-raise errors with a full traceback."
    ),
) -> None:
    """Generate a curated dataset from a schema and write it to disk.

    Exits non-zero if the run delivers zero usable rows for any entity (a real
    failure); a partial run that discards some rows but delivers at least one per
    entity is a success.
    """
    try:
        row_overrides = _parse_row_overrides(rows)
        provider_config = LLMGenerationConfig(provider=provider.value, model=model)
        _configure_logging(quiet=quiet, verbose=verbose)
        summary = generate_dataset(
            schema_path,
            output_dir,
            seed=seed,
            row_overrides=row_overrides,
            provider_config=provider_config,
            output_format=output_format.value,
        )
    except typer.Exit:
        raise
    except FileNotFoundError as exc:
        if debug:
            raise
        _fail(str(exc))
        return  # unreachable; keeps type-checkers aware _fail exits
    except SchemaValidationError as exc:
        if debug:
            raise
        _report_schema_errors(exc)
        raise typer.Exit(code=1)
    except Exception as exc:  # noqa: BLE001 - CLI boundary: no raw traceback by default
        if debug:
            raise
        _fail(str(exc))
        return

    typer.echo(summary.format_summary())
    _enforce_delivery(summary)


def _enforce_delivery(summary: GenerationSummary) -> None:
    """Exit non-zero if any entity delivered zero rows; otherwise return.

    Args:
        summary: The completed run summary.
    """
    empty = [
        entity
        for entity in summary.rows_requested
        if summary.rows_per_entity.get(entity, 0) == 0
    ]
    if empty:
        _fail(f"no usable rows delivered for: {', '.join(empty)}")


@app.command()
def validate(
    schema_path: Path = typer.Argument(
        ..., help="Path to the schema file (YAML or JSON)."
    ),
    debug: bool = typer.Option(
        False, "--debug", help="Re-raise errors with a full traceback."
    ),
) -> None:
    """Validate a schema and report its entity and field generation order.

    No generation is run and no provider is contacted. Exits non-zero if the schema
    cannot be loaded or fails validation, printing the aggregated, human-readable
    validation errors.
    """
    try:
        schema = load_schema(schema_path)
    except FileNotFoundError as exc:
        if debug:
            raise
        _fail(str(exc))
        return
    except SchemaValidationError as exc:
        if debug:
            raise
        _report_schema_errors(exc)
        raise typer.Exit(code=1)
    except Exception as exc:  # noqa: BLE001 - CLI boundary: no raw traceback by default
        if debug:
            raise
        _fail(str(exc))
        return

    _report_valid_schema(schema)


def _report_schema_errors(exc: SchemaValidationError) -> None:
    """Print the aggregated, human-readable schema validation errors to stderr."""
    typer.secho("Error: schema validation failed:", fg=typer.colors.RED, err=True)
    for message in exc.messages:
        typer.secho(f"  - {message}", fg=typer.colors.RED, err=True)


def _report_valid_schema(schema: Schema) -> None:
    """Print a readable summary of a valid schema's structure and generation order."""
    entity_order = schema.entity_order()
    field_count = sum(len(entity.fields) for entity in schema.entities.values())

    typer.secho(f"Schema {schema.name!r} is valid.", fg=typer.colors.GREEN)
    typer.echo(f"  entities: {len(schema.entities)}")
    typer.echo(f"  fields:   {field_count}")

    typer.echo("")
    typer.echo("Entity generation order:")
    for position, entity_name in enumerate(entity_order, start=1):
        typer.echo(f"  {position}. {entity_name}")

    typer.echo("")
    typer.echo("Field generation order (per entity):")
    for entity_name in entity_order:
        order = " -> ".join(schema.field_order(entity_name))
        typer.echo(f"  {entity_name}: {order}")


if __name__ == "__main__":  # pragma: no cover - module entry point
    app()
