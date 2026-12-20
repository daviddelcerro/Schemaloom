// Typed (via JSDoc) fetch client — the single place the UI talks to the FastAPI backend.
// Components never call `fetch` directly; they import these functions so the API contract
// lives in one file. Only `validateSchema` is fully wired today; the run-lifecycle
// functions are intentionally minimal stubs so the next task can flesh them out without
// re-deriving the base URL, error handling, or the SSE wiring.

// Base URL is configurable for deploys; defaults to the local backend during dev.
const BASE_URL = import.meta.env?.VITE_API_URL ?? "http://localhost:8000";

/**
 * @typedef {Object} FieldInfo
 * @property {string} generation_type  One of "faker" | "rule" | "llm".
 *
 * @typedef {Object} EntityInfo
 * @property {number} count                    Schema's own row count (form pre-fill).
 * @property {string[]} field_order            Field names in generation order.
 * @property {Object.<string, FieldInfo>} fields
 * @property {Object.<string, {entity: string}>} relations
 *
 * @typedef {Object} ValidationReport
 * @property {string} name
 * @property {number} entity_count
 * @property {number} field_count
 * @property {string[]} entity_order
 * @property {Object.<string, EntityInfo>} entities
 * @property {{entity: string, field: string, message: string}[]} warnings
 *   Fields that are valid in the schema but that a run from this UI could not generate.
 *
 * @typedef {Object} SchemaError
 * @property {?string} entity
 * @property {?string} field
 * @property {?string} key
 * @property {string} message
 *
 * @typedef {{ok: true, report: ValidationReport} | {ok: false, errors: SchemaError[]}} ValidationResult
 */

/**
 * Validate a schema without starting a run (POST /validate).
 *
 * On success resolves to the structural report; on a validation failure resolves to the
 * list of structured per-problem errors (never throws for a 422). Network/other failures
 * reject.
 *
 * @param {string} content  Raw YAML or JSON schema text.
 * @returns {Promise<ValidationResult>}
 */
export async function validateSchema(content) {
  const response = await fetch(`${BASE_URL}/validate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ schema: content }),
  });

  const data = await response.json().catch(() => ({}));
  if (response.ok) {
    return { ok: true, report: data };
  }

  // 422 carries structured errors under detail.errors; other failures carry a string.
  const detail = data?.detail;
  if (detail && typeof detail === "object" && Array.isArray(detail.errors)) {
    return { ok: false, errors: detail.errors };
  }
  const message = typeof detail === "string" ? detail : "Schema validation failed.";
  return { ok: false, errors: [{ entity: null, field: null, key: null, message }] };
}

/**
 * Get the CREATE TABLE statements of a schema (POST /schema/ddl). Starts no run.
 *
 * Same contract as `validateSchema`: a 422 resolves to the list of errors. A message with no
 * schema location, such as a server without the `sql` extra, resolves to `message` instead,
 * because nothing in the editor's text can fix it.
 *
 * @param {string} content  Raw YAML or JSON schema text.
 * @param {"sqlite"|"postgresql"} dialect
 * @returns {Promise<{ok: true, sql: string} | {ok: false, errors: SchemaError[], message: ?string}>}
 */
export async function getSchemaDdl(content, dialect) {
  const response = await fetch(`${BASE_URL}/schema/ddl`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ schema: content, dialect }),
  });
  const data = await response.json().catch(() => ({}));
  if (response.ok) {
    return { ok: true, sql: data.sql };
  }
  const { detail } = data;
  if (Array.isArray(detail?.errors)) {
    return { ok: false, errors: detail.errors, message: null };
  }
  const message = typeof detail === "string" ? detail : `Could not write the DDL (${response.status}).`;
  return { ok: false, errors: [], message };
}

/**
 * @typedef {Object} DslFieldInfo
 * @property {string} name          DSL key a user writes (the alias, e.g. "from").
 * @property {string} type          Rendered type ("string"|"integer"|"float"|"boolean"|"list"|"datetime"|...).
 * @property {boolean} required
 * @property {?string} description  Human-readable doc, or null where the backend has none.
 * @property {boolean} [closed_list] Only on faker.provider: false (values are not enumerated yet).
 *
 * @typedef {Object} DslTagInfo
 * @property {DslFieldInfo[]} fields
 *
 * @typedef {Object} DslCatalog
 * @property {Object.<string, DslTagInfo>} tags               Keyed by discriminator tag.
 * @property {{supported: string[], note: string}} constraint_grammar
 */

/**
 * Fetch the schema DSL catalog (GET /schema/dsl).
 *
 * The payload is static per backend build (introspected from the schema models), so callers
 * fetch it once and cache it. Rejects on network/other failure so the caller can degrade the
 * assisted-editing features gracefully rather than block editing.
 *
 * @returns {Promise<DslCatalog>}
 */
export async function getDslCatalog() {
  const response = await fetch(`${BASE_URL}/schema/dsl`);
  if (!response.ok) {
    throw new Error(`Failed to fetch the DSL catalog (${response.status})`);
  }
  return response.json();
}

/**
 * @typedef {Object} SchemaTemplate
 * @property {string} name         Template id/stem (e.g. "iot_sensors").
 * @property {string} description  One-line summary of the DSL features it demonstrates.
 * @property {string} content      Raw YAML text, ready to drop into the editor as-is.
 */

/**
 * Fetch the built-in schema templates (GET /schema/templates).
 *
 * Static per backend build (the same package data the drafting prompt uses as few-shot
 * examples), so callers fetch it once and cache it — same contract as `getDslCatalog`.
 * Rejects on network/other failure so the caller can keep the editor usable without it.
 *
 * @returns {Promise<SchemaTemplate[]>} Templates in catalog order; the first is the default.
 */
export async function getSchemaTemplates() {
  const response = await fetch(`${BASE_URL}/schema/templates`);
  if (!response.ok) {
    throw new Error(`Failed to fetch schema templates (${response.status})`);
  }
  return response.json();
}

/**
 * @typedef {Object} SchemaInitResult
 * @property {boolean} valid          Whether the final draft passed validation.
 * @property {string} schema          The final draft's YAML text (kept even when invalid).
 * @property {number} attempts_used
 * @property {SchemaError[]} errors   Remaining errors, in the loader's enriched shape.
 *
 * @typedef {Object} SchemaInitRun
 * @property {string} id
 * @property {"pending"|"running"|"completed"|"failed"|"cancelled"} status
 * @property {string} description
 * @property {{provider: string, model: string, temperature: number, max_attempts: number}} config
 * @property {?SchemaInitResult} result  Null until terminal, and on a failed (crashed) run.
 * @property {?string} error            Crash message on a failed run.
 */

/**
 * Start a schema-drafting run (POST /schema/init).
 *
 * The body carries the natural-language description and the provider/model to draft with.
 * There is deliberately no API-key field: credentials come from the server environment.
 * A 422 (empty description, out-of-range attempts) rejects with the backend's message.
 *
 * @param {{description: string, provider?: string, model?: string, api_base?: string, max_attempts?: number}} body
 * @returns {Promise<SchemaInitRun>} The created init run (status "pending"/"running").
 */
export async function createSchemaInit(body) {
  const response = await fetch(`${BASE_URL}/schema/init`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const detail = data?.detail;
    const message =
      typeof detail === "string"
        ? detail
        : Array.isArray(detail) && detail[0]?.msg
          ? detail[0].msg
          : `Failed to start schema drafting (${response.status})`;
    throw new Error(message);
  }
  return response.json();
}

/**
 * Fetch a schema-drafting run's current state (GET /schema/init/{id}).
 *
 * The polling counterpart of the event stream: the same body the stream's terminal event
 * describes, so the outcome is knowable without SSE.
 *
 * @param {string} id
 * @returns {Promise<SchemaInitRun>}
 */
export async function getSchemaInit(id) {
  const response = await fetch(`${BASE_URL}/schema/init/${encodeURIComponent(id)}`);
  if (!response.ok) {
    throw new Error(`Failed to fetch schema init run ${id} (${response.status})`);
  }
  return response.json();
}

/**
 * Subscribe to a schema-drafting run's SSE stream (GET /schema/init/{id}/events).
 *
 * Same framing as `subscribeToRunEvents`, with `init_completed` as the terminal event.
 * The backend retains and replays init events, so subscribing after the POST never misses
 * an attempt and no client-side de-duplication is needed.
 *
 * @param {string} id
 * @param {(event: Object) => void} onEvent
 * @param {(error: Event) => void} [onError]
 * @returns {() => void} Unsubscribe function that closes the stream.
 */
export function subscribeToSchemaInitEvents(id, onEvent, onError) {
  const source = new EventSource(`${BASE_URL}/schema/init/${encodeURIComponent(id)}/events`);
  let done = false;
  source.onmessage = (message) => {
    let event;
    try {
      event = JSON.parse(message.data);
    } catch {
      return; // ignore a malformed frame rather than tearing down the stream
    }
    onEvent(event);
    if (event.event_type === "init_completed") {
      done = true;
      source.close();
    }
  };
  source.onerror = (error) => {
    // EventSource fires `error` on normal close too; only report an unexpected drop.
    if (!done && source.readyState === EventSource.CLOSED) {
      onError?.(error);
    }
  };
  return () => {
    done = true;
    source.close();
  };
}

/**
 * Start a run (POST /runs). Minimal stub — see the run-configuration task.
 * @param {Object} config  Body matching the backend CreateRunRequest shape.
 * @returns {Promise<Object>} The created run's initial state.
 */
export async function createRun(config) {
  const response = await fetch(`${BASE_URL}/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
  });
  if (!response.ok) {
    // A rejected setting (e.g. a base URL the server won't call) explains itself in detail.
    const { detail } = await response.json().catch(() => ({}));
    throw new Error(
      typeof detail === "string" ? detail : `Failed to start run (${response.status})`,
    );
  }
  return response.json();
}

/**
 * Fetch a run's current state (GET /runs/{id}). Minimal stub.
 * @param {string} id
 * @returns {Promise<Object>}
 */
export async function getRun(id) {
  const response = await fetch(`${BASE_URL}/runs/${id}`);
  if (!response.ok) {
    throw new Error(`Failed to fetch run ${id} (${response.status})`);
  }
  return response.json();
}

/**
 * Cancel a run (POST /runs/{id}/cancel).
 *
 * Resolves to the updated run on success. A 409 (run no longer cancellable) is surfaced as
 * a resolved `{ conflict: true, run }` rather than a throw, so the UI can reconcile its
 * optimistic "cancelling" state without treating an expected race as an error. Other
 * non-2xx responses reject.
 *
 * @param {string} id
 * @returns {Promise<{conflict?: boolean, run: Object}>}
 */
export async function cancelRun(id) {
  const response = await fetch(`${BASE_URL}/runs/${id}/cancel`, { method: "POST" });
  const data = await response.json().catch(() => ({}));
  if (response.ok) {
    return { run: data };
  }
  if (response.status === 409) {
    return { conflict: true, run: data };
  }
  throw new Error(`Failed to cancel run ${id} (${response.status})`);
}

/**
 * @typedef {Object} RunFile
 * @property {string} filename    Name of the output file (e.g. "person.csv").
 * @property {string} entity      Entity the file holds (the filename without extension).
 * @property {number} size_bytes  Current size on disk (grows mid-run).
 *
 * @typedef {Object} RunFilesResponse
 * @property {string} run_status  The run's status, so a mid-run listing can be labelled partial.
 * @property {RunFile[]} files
 */

/**
 * List a run's output files (GET /runs/{id}/files).
 *
 * Safe mid-run: exporters flush per batch, so this can return a partial listing; the
 * `run_status` field says whether the run is still going. Rejects on network/other failure.
 *
 * @param {string} id
 * @returns {Promise<RunFilesResponse>}
 */
export async function listRunFiles(id) {
  const response = await fetch(`${BASE_URL}/runs/${id}/files`);
  if (!response.ok) {
    throw new Error(`Failed to list files for run ${id} (${response.status})`);
  }
  return response.json();
}

/**
 * Build the download URL for one of a run's output files (GET /runs/{id}/files/{filename}).
 *
 * Returned as a plain URL for a real anchor navigation — the endpoint needs no auth headers,
 * so a link download is simpler and more robust than a fetch-then-blob dance.
 *
 * @param {string} id
 * @param {string} filename
 * @returns {string}
 */
export function runFileUrl(id, filename) {
  return `${BASE_URL}/runs/${encodeURIComponent(id)}/files/${encodeURIComponent(filename)}`;
}

/**
 * Subscribe to a run's SSE progress stream (GET /runs/{id}/events).
 *
 * Invokes `onEvent` per parsed event; the backend ends the stream with a terminal
 * `run_completed` event, so this closes the connection then to avoid EventSource's
 * automatic reconnect. `onError` (optional) is called if the connection drops before the
 * terminal event; the caller should reconcile via `getRun` in that case.
 *
 * @param {string} id
 * @param {(event: Object) => void} onEvent
 * @param {(error: Event) => void} [onError]
 * @returns {() => void} Unsubscribe function that closes the stream.
 */
export function subscribeToRunEvents(id, onEvent, onError) {
  const source = new EventSource(`${BASE_URL}/runs/${id}/events`);
  let done = false;
  source.onmessage = (message) => {
    let event;
    try {
      event = JSON.parse(message.data);
    } catch {
      return; // ignore a malformed frame rather than tearing down the stream
    }
    onEvent(event);
    if (event.event_type === "run_completed") {
      done = true;
      source.close();
    }
  };
  source.onerror = (error) => {
    // EventSource fires `error` on normal close too; only report an unexpected drop.
    if (!done && source.readyState === EventSource.CLOSED) {
      onError?.(error);
    }
  };
  return () => {
    done = true;
    source.close();
  };
}
