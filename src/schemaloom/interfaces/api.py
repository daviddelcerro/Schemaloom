"""FastAPI application: REST endpoints + SSE progress streaming over the run lifecycle.

A thin adapter over :mod:`schemaloom.runs` (and :mod:`schemaloom.init_runs`): it maps request
bodies onto the same :class:`~schemaloom.runs.RunConfig` the CLI/library express, starts runs
through a process-wide manager, and exposes their state, SSE progress stream, cancellation, output
files, the schema DSL catalog and templates, and schema-drafting runs. It reimplements no
generation, curation, or run logic.

Secrets: the request body never accepts a provider API key, and no key is ever placed in a
response, error, or log. Provider credentials come from the server environment only.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .. import __version__
from ..exporters.ddl import schema_ddl
from ..generators.endpoint import (
    API_BASE_ENV_VARS,
    DEFAULT_MODEL,
    DEFAULT_PROVIDER,
    is_loopback,
    resolve_api_base,
    validate_api_base,
)
from ..generators.structural import generation_problems
from ..init_runs import InitRunManager, init_run_to_dict
from ..runs import RunConfig, RunManager, run_to_dict
from ..schema.dsl import dsl_catalog
from ..schema.loader import Schema, SchemaValidationError, load_schema_from_dict
from ..schema.templates import list_templates
from ..schema_init import SchemaInitConfig
from .cli import Dialect, OutputFormat, Provider

app = FastAPI(
    title="Schemaloom",
    version=__version__,
    summary="Start, observe, and cancel synthetic-dataset generation runs.",
)

# Dev-only CORS: the Vite dev server is a distinct origin, so the browser needs an explicit
# allowance.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Runs live in memory for this process's lifetime; one manager backs every request.
manager = RunManager()

# Schema-drafting runs have their own manager (see schemaloom.init_runs).
init_manager = InitRunManager()


class CreateRunRequest(BaseModel):
    """Body for ``POST /runs``.

    Exactly one schema source must be given (``schema`` inline or ``schema_path`` on the
    server); the rest map onto :class:`~schemaloom.runs.RunConfig`. No API-key field.

    Attributes:
        inline_schema: Inline schema (parsed mapping or raw YAML/JSON string); JSON key
            ``schema``.
        schema_path: Path to a schema file on the server.
        rows: Per-entity row-count overrides.
        seed: Structural-generation seed override.
        provider: LLM provider name (from the shared provider enum).
        model: Model name within the provider.
        api_base: Base URL of the provider's endpoint (see :func:`_checked_api_base` for what
            a client may name).
        reasoning: Let the model think before writing each field.
        output_format: Export format.
        output_target: Destination for a publishing format — a Hub repo for ``hf``, a
            SQLAlchemy URL for ``sql``; ``None`` keeps the output local.
        batch_size: Rows per batch.
        check_plausibility: Audit each batch for impossible field combinations; reported in
            the summary, never a cause of rejection.
    """

    model_config = ConfigDict(populate_by_name=True)

    inline_schema: Union[dict[str, Any], str, None] = Field(default=None, alias="schema")
    schema_path: Optional[str] = None
    rows: dict[str, int] = Field(default_factory=dict)
    seed: Optional[int] = None
    provider: Provider = Provider(DEFAULT_PROVIDER)
    model: str = DEFAULT_MODEL
    api_base: Optional[str] = None
    reasoning: bool = False
    output_format: OutputFormat = OutputFormat.JSONL
    output_target: Optional[str] = None
    batch_size: int = Field(default=50, gt=0)
    check_plausibility: bool = False


def _checked_api_base(provider: Provider, api_base: Optional[str]) -> Optional[str]:
    """Return a client's ``api_base`` if the server may call it, else raise ``422``.

    The server authenticates with its own environment keys, so calling an arbitrary
    client-chosen host would hand it those keys. Only this machine, or the URL the operator
    already configured in the environment, is accepted.
    """
    try:
        cleaned = validate_api_base(api_base)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if cleaned is None or is_loopback(cleaned) or cleaned == resolve_api_base(provider.value):
        return cleaned
    raise HTTPException(
        status_code=422,
        detail=(
            "api_base must point at this machine; to use a remote endpoint set "
            f"{API_BASE_ENV_VARS[0]} in the server environment"
        ),
    )


class ValidateSchemaRequest(BaseModel):
    """Body for ``POST /validate`` — just the inline schema; no run-configuration fields.

    Attributes:
        inline_schema: Inline schema (parsed mapping or raw YAML/JSON string); JSON key
            ``schema``.
    """

    model_config = ConfigDict(populate_by_name=True)

    inline_schema: Union[dict[str, Any], str, None] = Field(default=None, alias="schema")


def _parse_inline_schema(inline_schema: Union[dict[str, Any], str, None]) -> Any:
    """Return a parsed schema mapping from inline content, failing with ``422``.

    Args:
        inline_schema: A parsed mapping, a raw YAML/JSON string, or ``None``.

    Returns:
        The parsed mapping (or whatever the YAML parser yielded).

    Raises:
        HTTPException: ``422`` if no schema is given or a string cannot be parsed.
    """
    if inline_schema is None:
        raise HTTPException(status_code=422, detail="a schema is required: pass 'schema'")
    if isinstance(inline_schema, str):
        try:
            return yaml.safe_load(inline_schema)  # a JSON string is valid YAML too
        except yaml.YAMLError as exc:
            raise HTTPException(status_code=422, detail=f"invalid schema: {exc}") from exc
    return inline_schema


def _load_inline_schema(inline_schema: Union[dict[str, Any], str, None]) -> Schema:
    """Return the validated inline schema, failing with ``422`` and one record per problem."""
    data = _parse_inline_schema(inline_schema)
    try:
        return load_schema_from_dict(data)
    except SchemaValidationError as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors}) from exc


def _schema_to_validation_report(schema: Schema) -> dict[str, Any]:
    """Build the success payload for ``POST /validate`` from a validated schema.

    Mirrors ``schemaloom validate`` and adds per-field ``generation_type`` and per-entity relations
    for the dependency-graph view.

    Args:
        schema: A schema that has already passed validation.

    Returns:
        A JSON-serialisable report of the schema's structure and generation order.
    """
    entity_order = schema.entity_order()
    field_count = sum(len(entity.fields) for entity in schema.entities.values())

    entities: dict[str, Any] = {}
    for name in entity_order:
        entity = schema.entities[name]
        entities[name] = {
            # Surfaced so the run-configuration form can pre-fill each entity's row input.
            "count": entity.count,
            "field_order": schema.field_order(name),
            "fields": {
                fname: {"generation_type": field.generation_type}
                for fname, field in entity.fields.items()
            },
            "relations": {rname: {"entity": rel.entity} for rname, rel in entity.relations.items()},
        }

    return {
        "name": schema.name,
        "entity_count": len(schema.entities),
        "field_count": field_count,
        "entity_order": entity_order,
        "entities": entities,
        # Valid as a schema, but a run started from here would fail.
        "warnings": generation_problems(schema),
    }


@app.post("/validate")
async def validate_schema(request: ValidateSchemaRequest) -> dict[str, Any]:
    """Validate an inline schema without starting a run.

    Calls the schema loader only. Returns ``200`` with the structural summary (enriched for
    the UI's dependency graph), or ``422`` with structured per-problem errors.
    """
    return _schema_to_validation_report(_load_inline_schema(request.inline_schema))


class SchemaDdlRequest(ValidateSchemaRequest):
    """Body for ``POST /schema/ddl``: the inline schema and the SQL dialect to write."""

    dialect: Dialect = Dialect.SQLITE


@app.post("/schema/ddl")
def get_schema_ddl(request: SchemaDdlRequest) -> dict[str, str]:
    """Return the ``CREATE TABLE`` statements of an inline schema, without starting a run.

    Returns ``200`` with ``dialect`` and ``sql``; ``422`` with structured per-problem errors if
    the schema is invalid, or with a message if the server lacks the extra the dialect needs.
    """
    schema = _load_inline_schema(request.inline_schema)
    try:
        sql = schema_ddl(schema, request.dialect.value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"dialect": request.dialect.value, "sql": sql}


# ---------------------------------------------------------------------------
# Schema DSL catalog and templates
# ---------------------------------------------------------------------------


@app.get("/schema/dsl")
async def get_dsl_catalog() -> dict[str, Any]:
    """Return a catalog of the schema DSL, introspected from the real field models.

    Per discriminator tag: its fields with rendered type, requiredness, and description, plus
    the relation-constraint grammar. A memoised pass-through to :mod:`schemaloom.schema.dsl` (shared
    with the schema-drafting prompt).
    """
    return dsl_catalog()


@app.get("/schema/templates")
async def get_schema_templates() -> list[dict[str, Any]]:
    """Return the built-in schema templates: ``name``, ``description``, and YAML ``content``.

    A memoised pass-through to :func:`schemaloom.schema.templates.list_templates`.
    """
    return list_templates()


# ---------------------------------------------------------------------------
# Schema init: draft a schema from a natural-language description
# ---------------------------------------------------------------------------


class InitSchemaRequest(BaseModel):
    """Body for ``POST /schema/init``; no API-key field.

    Attributes:
        description: The natural-language description to draft a schema for.
        provider: LLM provider name (the shared provider enum).
        model: Model name within the provider.
        api_base: Base URL of the provider's endpoint, under the same limits as a run's.
        max_attempts: How many drafts the self-correction loop may produce (bounded).
    """

    description: str = Field(min_length=1)
    provider: Provider = Provider(DEFAULT_PROVIDER)
    model: str = DEFAULT_MODEL
    api_base: Optional[str] = None
    max_attempts: int = Field(default=3, ge=1, le=10)


@app.post("/schema/init", status_code=201)
async def create_schema_init(request: InitSchemaRequest) -> dict[str, Any]:
    """Start a schema-drafting run and return its initial state (``201``).

    Drafts from ``description``, re-prompting with each draft's own errors until it validates
    or the budget is exhausted. Observe at ``GET /schema/init/{id}[/events]``.
    """
    config = SchemaInitConfig(
        provider=request.provider.value,
        model=request.model,
        api_base=_checked_api_base(request.provider, request.api_base),
        max_attempts=request.max_attempts,
    )
    run = init_manager.start(request.description, config)
    return init_run_to_dict(run)


@app.get("/schema/init/{init_id}")
async def get_schema_init(init_id: str) -> dict[str, Any]:
    """Return one init run's current state, or ``404`` if unknown.

    An exhausted run is ``completed`` with ``result.valid == false`` (not ``failed``), still
    carrying its last draft and errors.
    """
    run = init_manager.get(init_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown schema init run: {init_id}")
    return init_run_to_dict(run)


@app.get("/schema/init/{init_id}/events")
async def stream_schema_init_events(init_id: str) -> StreamingResponse:
    """Stream an init run's progress as Server-Sent Events.

    Each event is ``data: <json>\\n\\n``; the stream ends after the terminal
    ``init_completed`` event. Returns ``404`` if unknown.
    """
    if init_manager.get(init_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown schema init run: {init_id}")

    async def event_stream() -> Any:
        async for event in init_manager.subscribe(init_id):
            # default=str keeps serialisation robust to any non-JSON-native field value.
            yield f"data: {json.dumps(event.to_dict(), default=str)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


def _resolve_schema_path(request: CreateRunRequest) -> str:
    """Return a filesystem path for the run's schema, validating inline content first.

    An inline schema is validated then materialised to a temp file (the pipeline loads from
    a path); a server-side ``schema_path`` is checked for existence.

    Args:
        request: The parsed request body.

    Returns:
        A path the run can generate from.

    Raises:
        HTTPException: ``422`` if no schema (or both sources) are given, the inline schema
            is unparsable or invalid, or the given path does not exist.
    """
    if request.inline_schema is not None and request.schema_path is not None:
        raise HTTPException(
            status_code=422,
            detail="provide either 'schema' (inline) or 'schema_path', not both",
        )
    if request.schema_path is not None:
        if not Path(request.schema_path).exists():
            raise HTTPException(
                status_code=422, detail=f"schema file not found: {request.schema_path}"
            )
        return request.schema_path
    if request.inline_schema is None:
        raise HTTPException(
            status_code=422,
            detail="a schema is required: pass 'schema' (inline) or 'schema_path'",
        )

    data = request.inline_schema
    if isinstance(data, str):
        try:
            data = yaml.safe_load(data)  # a JSON string is valid YAML too
        except yaml.YAMLError as exc:
            raise HTTPException(status_code=422, detail=f"invalid schema: {exc}") from exc
    try:
        load_schema_from_dict(data)  # validate before starting a run
    except SchemaValidationError as exc:
        raise HTTPException(status_code=422, detail={"schema_errors": exc.messages}) from exc

    # Dump as YAML, not JSON: safe_load turns unquoted dates into date objects json can't
    # serialise, and this matches how a real schema file is loaded downstream.
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="schemaloom-schema-")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle)
    return path


@app.post("/runs", status_code=201)
async def create_run(request: CreateRunRequest) -> dict[str, Any]:
    """Start a run and return its initial state (``201``)."""
    api_base = _checked_api_base(request.provider, request.api_base)
    schema_path = _resolve_schema_path(request)
    config = RunConfig(
        seed=request.seed,
        row_overrides=request.rows,
        provider=request.provider.value,
        model=request.model,
        api_base=api_base,
        reasoning=request.reasoning,
        output_format=request.output_format.value,
        output_target=request.output_target,
        batch_size=request.batch_size,
        check_plausibility=request.check_plausibility,
    )
    run = manager.start(schema_path, config)
    return run_to_dict(run)


@app.get("/runs")
async def list_runs() -> list[dict[str, Any]]:
    """List every run (no pagination)."""
    return [run_to_dict(run) for run in manager.list()]


@app.get("/runs/{run_id}")
async def get_run(run_id: str) -> dict[str, Any]:
    """Return one run's current state, or ``404`` if unknown."""
    run = manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")
    return run_to_dict(run)


@app.post("/runs/{run_id}/cancel")
async def cancel_run(run_id: str) -> dict[str, Any]:
    """Request graceful cancellation.

    Returns the updated run, ``404`` if unknown, or ``409`` if no longer cancellable.
    """
    run = manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")
    if not manager.cancel(run_id):
        raise HTTPException(
            status_code=409,
            detail=f"run {run_id} is not in a cancellable state ({run.status.value})",
        )
    return run_to_dict(manager.get(run_id))  # type: ignore[arg-type]


@app.get("/runs/{run_id}/events")
async def stream_events(run_id: str) -> StreamingResponse:
    """Stream a run's progress as Server-Sent Events.

    Each event is ``data: <json>\\n\\n``; the stream ends after the terminal
    ``run_completed`` event. Returns ``404`` if unknown.
    """
    if manager.get(run_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")

    async def event_stream() -> Any:
        async for event in manager.subscribe(run_id):
            # default=str keeps serialisation robust to any non-JSON-native field value.
            yield f"data: {json.dumps(event.to_dict(), default=str)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Media type per output-file extension; unlisted extensions fall back to a generic binary type.
_MEDIA_TYPES = {
    ".json": "application/json",
    ".csv": "text/csv",
    ".jsonl": "application/x-ndjson",
}


def _list_output_files(output_dir: Optional[Path]) -> list[Path]:
    """Return the run's output files (regular files only), or ``[]`` if none/no dir."""
    if output_dir is None or not output_dir.is_dir():
        return []
    return sorted(p for p in output_dir.iterdir() if p.is_file())


@app.get("/runs/{run_id}/files")
async def list_run_files(run_id: str) -> dict[str, Any]:
    """List the files a run has produced so far.

    Works mid-run (exporters flush per batch), so the listing may be partial; ``run_status``
    lets a client label a partial download. ``404`` only if the run is unknown; no output yet
    yields an empty ``files`` list.
    """
    run = manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")
    files = [
        {"filename": p.name, "entity": p.stem, "size_bytes": p.stat().st_size}
        for p in _list_output_files(run.output_dir)
    ]
    return {"run_status": run.status.value, "files": files}


# GET streams the file; HEAD lets a client probe existence before downloading. HEAD is kept out of
# the OpenAPI document because it would share GET's operation ID, which FastAPI warns about.
@app.get("/runs/{run_id}/files/{filename}")
@app.head("/runs/{run_id}/files/{filename}", include_in_schema=False)
async def download_run_file(run_id: str, filename: str) -> FileResponse:
    """Stream one of a run's output files as a download.

    ``filename`` is matched against the exact set of files in this run's output directory,
    never path-joined against user input, so traversal attempts match nothing and return
    ``404`` (which also avoids leaking whether such a path exists elsewhere).
    """
    run = manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")
    match = next((p for p in _list_output_files(run.output_dir) if p.name == filename), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"no such file for run {run_id}: {filename}")
    media_type = _MEDIA_TYPES.get(match.suffix.lower(), "application/octet-stream")
    return FileResponse(match, media_type=media_type, filename=match.name)
