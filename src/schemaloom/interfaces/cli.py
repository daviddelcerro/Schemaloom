"""Command-line interface: a thin typer wrapper over the same pipeline.

Flags are collected into the shared :class:`~schemaloom.config.RunConfig` — the same object the
REST layer and the library build — so the three interfaces express exactly the same run.

Four commands: ``schemaloom init <description>`` drafts a schema with an LLM; ``schemaloom
validate <schema_path>`` only loads and validates a schema, reporting its generation order;
``schemaloom ddl <schema_path>`` prints the SQL that creates its tables; ``schemaloom generate <schema_path>`` runs the full pipeline and writes the dataset. ``init``
and ``generate`` reuse the library's INFO logging (``--quiet``/``--verbose`` shift the level).
CLI-boundary failures print one clean line and exit non-zero; ``--debug`` re-raises the
traceback.

Secrets: never reads, prints, or accepts provider API keys; credentials are read from the
providers' standard environment variables.
"""

from __future__ import annotations

import asyncio
import logging
from enum import Enum
from pathlib import Path
from typing import Optional

import typer

from ..config import DEFAULT_BATCH_SIZE, RunConfig
from ..exporters.ddl import schema_ddl
from ..generators.endpoint import API_BASE_ENV_VARS, DEFAULT_MODEL, DEFAULT_PROVIDER
from ..generators.structural import generation_problems
from ..pipeline import GenerationSummary, generate_dataset
from ..schema.loader import SchemaValidationError, load_schema
from ..schema.models import Schema
from ..schema_init import SchemaInitConfig, draft_schema, format_draft_error

app = typer.Typer(
    name="schemaloom",
    help="Domain-agnostic synthetic dataset generator.",
    no_args_is_help=True,
    add_completion=False,
)

_LOG_HANDLER_NAME = "schemaloom-cli"


class Provider(str, Enum):
    """A supported LLM provider name."""

    OLLAMA = "ollama"
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class OutputFormat(str, Enum):
    """A supported export format; each member maps to one pipeline exporter."""

    JSONL = "jsonl"
    CSV = "csv"
    JSON = "json"
    PARQUET = "parquet"
    HF = "hf"
    SQL = "sql"


class Dialect(str, Enum):
    """A SQL dialect ``schemaloom ddl`` can write."""

    SQLITE = "sqlite"
    POSTGRESQL = "postgresql"


def _configure_logging(*, quiet: bool, verbose: bool) -> None:
    """Route the pipeline's ``schemaloom`` logging to stderr at the requested level.

    The handler is named and de-duplicated so repeated in-process invocations do not stack
    handlers.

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

    logger = logging.getLogger("schemaloom")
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
            raise typer.BadParameter(f"expected 'entity=N', got {item!r}", param_hint="--rows")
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
def init(
    description: str = typer.Argument(..., help="What the dataset should contain, in plain words."),
    output: Path = typer.Option(
        Path("schema.yaml"), "--output", "-o", help="File to write the drafted schema to."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite the output file if it exists."),
    provider: Provider = typer.Option(
        Provider(DEFAULT_PROVIDER), "--provider", help="LLM provider that drafts the schema."
    ),
    model: str = typer.Option(
        DEFAULT_MODEL, "--model", help="Model name within the chosen provider."
    ),
    api_base: Optional[str] = typer.Option(
        None,
        "--api-base",
        help=(
            "Base URL of the provider's endpoint, e.g. a local OpenAI-compatible server. "
            f"Falls back to {API_BASE_ENV_VARS[0]} for --provider openai. Never put a key in it."
        ),
    ),
    max_attempts: int = typer.Option(
        3,
        "--max-attempts",
        min=1,
        max=10,
        help="Drafts to try; each one is asked to fix the previous one's errors.",
    ),
    quiet: bool = typer.Option(
        False, "--quiet", help="Suppress progress output (warnings and errors only)."
    ),
    debug: bool = typer.Option(False, "--debug", help="Re-raise errors with a full traceback."),
) -> None:
    """Draft a schema from a description and write it to a file.

    If no draft validates, the last one is still written, with its errors listed, so that it
    can be fixed by hand; the command then exits non-zero.
    """
    # Checked first: a draft can take minutes, and must not be lost to a name clash.
    if output.exists() and not force:
        _fail(f"{output} already exists; choose another --output or pass --force")
    try:
        config = SchemaInitConfig(
            provider=provider.value, model=model, api_base=api_base, max_attempts=max_attempts
        )
        _configure_logging(quiet=quiet, verbose=False)
        result = asyncio.run(draft_schema(description, config))
        if result.schema:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(result.schema + "\n", encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 - CLI boundary: no raw traceback by default
        if debug:
            raise
        _fail(str(exc))
        return

    if not result.valid:
        typer.secho(
            f"Error: no valid schema after {result.attempts_used} attempt(s):",
            fg=typer.colors.RED,
            err=True,
        )
        for error in result.errors:
            typer.secho(f"  {format_draft_error(error)}", fg=typer.colors.RED, err=True)
        if result.schema:
            typer.secho(f"The last draft is in {output}.", err=True)
        raise typer.Exit(code=1)
    typer.secho(f"Schema written to {output}.", fg=typer.colors.GREEN)
    typer.echo(f"Check it with: schemaloom validate {output}")


@app.command()
def generate(
    schema_path: Path = typer.Argument(..., help="Path to the schema file (YAML or JSON)."),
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
        Provider(DEFAULT_PROVIDER),
        "--provider",
        help="LLM provider for free-text fields (only used if the schema has llm fields).",
    ),
    model: str = typer.Option(
        DEFAULT_MODEL,
        "--model",
        help="Model name within the chosen provider.",
    ),
    api_base: Optional[str] = typer.Option(
        None,
        "--api-base",
        help=(
            "Base URL of the provider's endpoint, e.g. a local OpenAI-compatible server. "
            f"Falls back to {API_BASE_ENV_VARS[0]} for --provider openai. Never put a key in it."
        ),
    ),
    reasoning: bool = typer.Option(
        False,
        "--reasoning/--no-reasoning",
        help="Let a self-hosted model think before writing each field (slower).",
    ),
    output_format: OutputFormat = typer.Option(
        OutputFormat.JSONL,
        "--format",
        help="Export format.",
    ),
    target: Optional[str] = typer.Option(
        None,
        "--target",
        help=(
            "Destination for a publishing format: a Hub repo (owner/name) for --format hf, "
            "a SQLAlchemy URL for --format sql (anything but a SQLite file needs the sql "
            "extra). Omit to stay local."
        ),
    ),
    rows: Optional[list[str]] = typer.Option(
        None,
        "--rows",
        help="Per-entity row-count override, e.g. --rows person=20 (repeatable).",
    ),
    batch_size: int = typer.Option(
        DEFAULT_BATCH_SIZE,
        "--batch-size",
        min=1,
        help="Rows generated, curated and written at a time.",
    ),
    check_plausibility: bool = typer.Option(
        False,
        "--check-plausibility",
        help=(
            "Audit each batch for impossible field combinations (one extra LLM call per "
            "batch). Reported in the summary; no row is discarded."
        ),
    ),
    quiet: bool = typer.Option(
        False, "--quiet", help="Suppress progress output (warnings and errors only)."
    ),
    verbose: bool = typer.Option(
        False, "--verbose", help="Show detailed per-gate curation progress (DEBUG)."
    ),
    debug: bool = typer.Option(False, "--debug", help="Re-raise errors with a full traceback."),
) -> None:
    """Generate a curated dataset from a schema and write it to disk.

    Exits non-zero if the run delivers zero usable rows for any entity (a real
    failure); a partial run that discards some rows but delivers at least one per
    entity is a success.
    """
    try:
        # The same RunConfig the API and library express, so the three cannot drift.
        config = RunConfig(
            seed=seed,
            row_overrides=_parse_row_overrides(rows),
            provider=provider.value,
            model=model,
            api_base=api_base,
            reasoning=reasoning,
            output_format=output_format.value,
            output_target=target,
            batch_size=batch_size,
            check_plausibility=check_plausibility,
        )
        _configure_logging(quiet=quiet, verbose=verbose)
        summary = generate_dataset(schema_path, output_dir, **config.to_pipeline_kwargs())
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
        entity for entity in summary.rows_requested if summary.rows_per_entity.get(entity, 0) == 0
    ]
    if empty:
        _fail(f"no usable rows delivered for: {', '.join(empty)}")


@app.command()
def validate(
    schema_path: Path = typer.Argument(..., help="Path to the schema file (YAML or JSON)."),
    debug: bool = typer.Option(False, "--debug", help="Re-raise errors with a full traceback."),
) -> None:
    """Validate a schema and report its entity and field generation order.

    Warns, without failing, about what would stop a run: derived fields that only a Python caller
    could compute, and too few rows or values. No generation is run and no provider is contacted.
    Exits non-zero if the schema cannot be loaded or fails validation, printing the validation
    errors.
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


@app.command()
def ddl(
    schema_path: Path = typer.Argument(..., help="Path to the schema file (YAML or JSON)."),
    dialect: Dialect = typer.Option(
        Dialect.SQLITE,
        "--dialect",
        help="SQL dialect; postgresql needs the sql extra.",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="File to write to, in UTF-8. Omit to print the SQL."
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite the output file if it exists."),
    debug: bool = typer.Option(False, "--debug", help="Re-raise errors with a full traceback."),
) -> None:
    """Print the CREATE TABLE statements of a schema.

    They are the tables that --format sql writes to, with their primary keys, foreign keys and
    NOT NULL columns. No data is generated and no provider is contacted.
    """
    try:
        sql = schema_ddl(load_schema(schema_path), dialect.value)
        if output is None:
            typer.echo(sql, nl=False)
            return
        if output.exists() and not force:
            raise FileExistsError(f"{output} already exists; use --force to overwrite it")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(sql, encoding="utf-8")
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
    typer.echo(f"DDL written to {output}")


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

    for problem in generation_problems(schema):
        typer.secho(
            f"Warning: {problem['entity']}.{problem['field']}: {problem['message']}",
            fg=typer.colors.YELLOW,
            err=True,
        )


if __name__ == "__main__":  # pragma: no cover - module entry point
    app()
