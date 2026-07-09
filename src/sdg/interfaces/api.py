"""FastAPI application: REST endpoints + SSE progress streaming over the run lifecycle.

This is a thin adapter over :mod:`sdg.runs`. It maps HTTP request bodies onto the same
:class:`~sdg.runs.RunConfig` the CLI and library express, starts runs through a single
process-wide :class:`~sdg.runs.RunManager`, and exposes their state, progress stream, and
cancellation. It reimplements no generation, curation, or run logic.

Endpoints:

- ``POST /runs`` — start a run from an inline schema (for a hosted UI with no filesystem)
  or a server-side schema path; returns the created run (``201``).
- ``GET /runs`` — list all runs.
- ``GET /runs/{id}`` — a run's current state (polling always works; SSE is not the only
  way to learn the outcome).
- ``GET /runs/{id}/events`` — Server-Sent Events progress stream, terminated by a final
  ``run_completed`` event so clients stop listening.
- ``POST /runs/{id}/cancel`` — request graceful cancellation.
- ``GET /runs/{id}/files`` — list the output files a run has produced (partial mid-run).
- ``GET /runs/{id}/files/{filename}`` — download one output file of the run.
- ``GET /schema/dsl`` — a catalog of the schema DSL (fields per discriminator tag),
  introspected from the real ``schema.models`` definitions so it can never drift.

Secrets: the request body **never** accepts a provider API key, and no key is ever placed
in a response, error, or log. Provider credentials come from the server environment only
(``litellm`` standard variables), read downstream — exactly as for the CLI. The provider
is a named enum (reused from the CLI) so the design is not built around one global key.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional, Union, get_args, get_origin

import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from ..runs import RunConfig, RunManager, run_to_dict
from ..schema.loader import Schema, SchemaValidationError, load_schema_from_dict
from ..schema.models import FakerField, FieldDef
from .cli import OutputFormat, Provider

app = FastAPI(
    title="Synthetic Data Generator",
    summary="Start, observe, and cancel synthetic-dataset generation runs.",
)

# Dev-only CORS: the Vite dev server (default http://localhost:5173) is a distinct origin
# from this API, so the browser needs an explicit allowance to call it. This is scoped to
# local development; the production origin policy is a future decision (the frontend is
# served from a fixed origin, or reverse-proxied, at deploy time) — see docs/decisions.md.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Runs live in memory for the lifetime of this process (see sdg.runs for the persistence
# non-goal). One manager backs every request.
manager = RunManager()


class CreateRunRequest(BaseModel):
    """Body for ``POST /runs``.

    Exactly one schema source must be given: ``schema`` (inline content, for a hosted UI
    with no server filesystem) or ``schema_path`` (a path on the server, for self-hosted
    use). The remaining fields map onto :class:`~sdg.runs.RunConfig`. There is deliberately
    **no API-key field**: provider credentials come from the server environment.

    Attributes:
        inline_schema: Inline schema content, as a parsed mapping or a raw YAML/JSON
            string. Exposed as the JSON key ``schema``.
        schema_path: Path to a schema file on the server.
        rows: Per-entity row-count overrides.
        seed: Structural-generation seed override.
        provider: LLM provider name (from the shared provider enum).
        model: Model name within the provider.
        output_format: Export format.
        batch_size: Rows per batch.
    """

    model_config = ConfigDict(populate_by_name=True)

    inline_schema: Union[dict[str, Any], str, None] = Field(default=None, alias="schema")
    schema_path: Optional[str] = None
    rows: dict[str, int] = Field(default_factory=dict)
    seed: Optional[int] = None
    provider: Provider = Provider.OLLAMA
    model: str = "llama3"
    output_format: OutputFormat = OutputFormat.JSONL
    batch_size: int = Field(default=50, gt=0)


class ValidateSchemaRequest(BaseModel):
    """Body for ``POST /validate``.

    Reuses the exact inline-schema shape of :class:`CreateRunRequest`: the JSON key
    ``schema`` carries either a parsed mapping or a raw YAML/JSON string. Validation
    never runs a job, so none of the run-configuration fields appear here.

    Attributes:
        inline_schema: Inline schema content, as a parsed mapping or a raw YAML/JSON
            string. Exposed as the JSON key ``schema``.
    """

    model_config = ConfigDict(populate_by_name=True)

    inline_schema: Union[dict[str, Any], str, None] = Field(default=None, alias="schema")


def _parse_inline_schema(inline_schema: Union[dict[str, Any], str, None]) -> Any:
    """Return a parsed schema mapping from inline content, failing with ``422``.

    Args:
        inline_schema: A parsed mapping, a raw YAML/JSON string, or ``None``.

    Returns:
        The parsed mapping (or whatever the YAML parser yielded, for downstream
        validation to reject with a precise message).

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


def _schema_to_validation_report(schema: Schema) -> dict[str, Any]:
    """Build the success payload for ``POST /validate`` from a validated schema.

    Mirrors the information ``sdg validate`` prints (entity/field counts, entity and
    per-entity field generation order) and adds, per field, its ``generation_type`` and,
    per entity, its relations — the two extras the dependency-graph view needs to colour
    field nodes and draw entity-to-entity arrows.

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
            # The schema's own row count is surfaced so the run-configuration form can
            # pre-fill each entity's row input without re-parsing the schema itself.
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
    }


@app.post("/validate")
async def validate_schema(request: ValidateSchemaRequest) -> dict[str, Any]:
    """Validate an inline schema without starting a run.

    Calls the schema loader only (no :class:`~sdg.runs.RunManager`, no generation). On
    success returns ``200`` with the same structural summary ``sdg validate`` reports,
    enriched with per-field ``generation_type`` and per-entity relations for the UI's
    dependency graph. On failure returns ``422`` with structured, per-problem errors
    (``entity``/``field``/``key``/``message``) rather than a single formatted string.
    """
    data = _parse_inline_schema(request.inline_schema)
    try:
        schema = load_schema_from_dict(data)
    except SchemaValidationError as exc:
        raise HTTPException(status_code=422, detail={"errors": exc.errors}) from exc
    return _schema_to_validation_report(schema)


# ---------------------------------------------------------------------------
# DSL catalog (introspected from the real schema models, never transcribed)
# ---------------------------------------------------------------------------

# Simple, wire-friendly names for the Python types the DSL field models use. bool is
# checked before int would matter because lookup is by exact type, so ``bool`` maps to
# "boolean" rather than being mistaken for an integer.
_TYPE_NAMES: dict[type, str] = {
    str: "string",
    bool: "boolean",
    int: "integer",
    float: "float",
    datetime: "datetime",
}

# The only relation constraint grammar the schema loader accepts today. Surfaced here so
# the frontend has a single source of truth for this fact (see Constraint in schema.models).
_CONSTRAINT_GRAMMAR: dict[str, Any] = {
    "supported": ["!= <relation_name>"],
    "note": (
        "Relation constraints support only inequality against a sibling relation of the "
        "same entity, written '!= <relation_name>' (e.g. '!= sender')."
    ),
}


def _render_type(annotation: Any) -> str:
    """Render a pydantic field annotation as a simple, wire-friendly type name.

    ``Optional[X]`` is unwrapped to ``X``; ``Literal[...]`` reports the type of its
    members (the DSL literals are all strings, so they render as ``"string"``); any
    ``list[...]`` renders as ``"list"``. Unknown types fall back to their lowercased
    class name so the catalog degrades gracefully rather than crashing.

    Args:
        annotation: The ``FieldInfo.annotation`` of a schema field.

    Returns:
        A short type name such as ``"string"``, ``"integer"``, ``"list"``, etc.
    """
    origin = get_origin(annotation)
    if origin is Union:
        members = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(members) == 1:
            return _render_type(members[0])
        return "union"
    if origin is Literal:
        values = get_args(annotation)
        return _render_type(type(values[0])) if values else "string"
    if origin is list:
        return "list"
    if isinstance(annotation, type):
        if annotation in _TYPE_NAMES:
            return _TYPE_NAMES[annotation]
        return annotation.__name__.lower()
    return str(annotation)


def _iter_tagged_members(field_def: Any) -> Any:
    """Yield ``(tag, model)`` pairs from the ``FieldDef`` discriminated union.

    Walks the ``Annotated[Union[Annotated[Model, Tag(...)], ...], Discriminator]``
    structure declared in :mod:`sdg.schema.models`, so the catalog is derived from the
    real union membership: adding, removing, or renaming a tagged field model changes
    this output automatically.

    Args:
        field_def: The ``FieldDef`` annotated union type.

    Yields:
        Tuples of the discriminator tag string and the pydantic model bound to it.
    """
    union_type, _discriminator = get_args(field_def)
    for member in get_args(union_type):
        model, *metadata = get_args(member)
        tag = next(meta.tag for meta in metadata if hasattr(meta, "tag"))
        yield tag, model


@lru_cache(maxsize=1)
def _dsl_catalog() -> dict[str, Any]:
    """Build the DSL catalog once by introspecting the real schema field models.

    The payload is static per backend build (it depends only on the model definitions,
    never on request state), so it is computed a single time and memoised.

    Returns:
        A JSON-serialisable catalog: per discriminator tag, its ordered field list; plus
        the relation-constraint grammar note.
    """
    tags: dict[str, Any] = {}
    for tag, model in _iter_tagged_members(FieldDef):
        fields: list[dict[str, Any]] = []
        for name, info in model.model_fields.items():
            entry: dict[str, Any] = {
                # The alias is the key a user writes in the DSL (e.g. ``from`` for
                # DerivedRule.from_fields); fall back to the field name otherwise.
                "name": info.alias or name,
                "type": _render_type(info.annotation),
                "required": info.is_required(),
                # None where phase 1 has not yet added a Field(description=...) — emitted
                # as null, never fabricated.
                "description": info.description,
            }
            if model is FakerField and name == "provider":
                # Provider values are not enumerated here: pulling the live Faker provider
                # list is deferred to separate future work. Flag it as an open string.
                entry["closed_list"] = False
            fields.append(entry)
        tags[tag] = {"fields": fields}
    return {"tags": tags, "constraint_grammar": _CONSTRAINT_GRAMMAR}


@app.get("/schema/dsl")
async def get_dsl_catalog() -> dict[str, Any]:
    """Return a catalog of the schema DSL, introspected from the real field models.

    For each discriminator tag (``faker``, ``llm``, ``normal``, ``uniform``,
    ``categorical``, ``datetime_distribution``, ``derived``) the response lists the
    model's fields with their rendered type, whether they are required, and their
    description (``null`` where none is declared yet). Also includes the supported
    relation-constraint grammar. The payload is static per backend build and memoised.
    """
    return _dsl_catalog()


def _resolve_schema_path(request: CreateRunRequest) -> str:
    """Return a filesystem path for the run's schema, validating inline content first.

    An inline schema is validated (fail fast with ``422`` and the aggregated,
    human-readable messages) and then materialised to a temp file, because the pipeline
    loads schemas from a path. A server-side ``schema_path`` is checked for existence.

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

    # Dump as YAML, not JSON: yaml.safe_load turns unquoted dates into date objects,
    # which json can't serialise. YAML round-trips them and matches how a real schema
    # file is loaded downstream.
    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="sdg-schema-")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle)
    return path


@app.post("/runs", status_code=201)
async def create_run(request: CreateRunRequest) -> dict[str, Any]:
    """Start a run and return its initial state (``201``)."""
    schema_path = _resolve_schema_path(request)
    config = RunConfig(
        seed=request.seed,
        row_overrides=request.rows,
        provider=request.provider.value,
        model=request.model,
        output_format=request.output_format.value,
        batch_size=request.batch_size,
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

    Returns the updated run, ``404`` if unknown, or ``409`` if the run is no longer in a
    cancellable state (already completed, failed, or cancelled).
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

    Each event is emitted as ``data: <json>\\n\\n``; the stream ends after the terminal
    ``run_completed`` event. Returns ``404`` if the run is unknown.
    """
    if manager.get(run_id) is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")

    async def event_stream() -> Any:
        async for event in manager.subscribe(run_id):
            # default=str keeps serialisation robust to any non-JSON-native field value.
            yield f"data: {json.dumps(event.to_dict(), default=str)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Media type per output-file extension. Downloads outside this map fall back to a generic
# binary type so the browser saves rather than renders them.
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

    Works mid-run — exporters flush per batch — so the listing may be partial; the
    ``run_status`` field lets a client label an in-progress download as partial rather
    than treat an incomplete listing as an error. Returns ``404`` only if the run itself
    is unknown; a run that has not started producing output yields an empty ``files``
    list, not an error.
    """
    run = manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")
    files = [
        {"filename": p.name, "entity": p.stem, "size_bytes": p.stat().st_size}
        for p in _list_output_files(run.output_dir)
    ]
    return {"run_status": run.status.value, "files": files}


# GET streams the file; HEAD lets a client probe existence (the frontend does this before a
# download so a stale link surfaces as an inline error instead of navigating to an error page).
@app.api_route("/runs/{run_id}/files/{filename}", methods=["GET", "HEAD"])
async def download_run_file(run_id: str, filename: str) -> FileResponse:
    """Stream one of a run's output files as a download.

    ``filename`` is validated against the exact set of files present in *this run's* own
    output directory — never resolved as a path join against user input — so a
    traversal attempt (``../``) or any name that is not a real file in this run matches
    nothing and returns ``404``. The ``404`` (rather than ``400``) also avoids leaking
    whether such a path exists elsewhere on the server.
    """
    run = manager.get(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"unknown run: {run_id}")
    match = next((p for p in _list_output_files(run.output_dir) if p.name == filename), None)
    if match is None:
        raise HTTPException(status_code=404, detail=f"no such file for run {run_id}: {filename}")
    media_type = _MEDIA_TYPES.get(match.suffix.lower(), "application/octet-stream")
    return FileResponse(match, media_type=media_type, filename=match.name)
