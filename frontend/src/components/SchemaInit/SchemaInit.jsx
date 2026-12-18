import { useEffect, useRef, useState } from "react";

import {
  createSchemaInit,
  getSchemaInit,
  subscribeToSchemaInitEvents,
} from "../../api/client.js";
import ProviderModelFields, {
  DEFAULT_MODEL,
  DEFAULT_PROVIDER,
  apiBaseError,
  inputClass,
} from "../common/ProviderModelFields.jsx";

// "Generate from a description": the second way to get a starting schema, next to the template
// picker. It POSTs to /schema/init and streams the drafting run's attempts — the backend drafts,
// validates, and re-prompts itself with its own errors until the schema validates or the attempt
// budget runs out.
//
// The retry history is rendered as a growing vertical list rather than one line replaced in
// place: a small local model burning three attempts is normal, and seeing *why* each draft was
// rejected is the point. The final draft is always handed up, valid or not — the editor's
// existing error panel (with its quick-fixes) is where the remaining issues get resolved, so
// this component deliberately renders no error list of its own.
//
// max_attempts is not exposed: the backend's default (3) is the only budget the UI commissions.
// Cancellation is not offered either — there is no endpoint to call.

/**
 * @param {Object} props
 * @param {(draft: {schema: string, valid: boolean, errors: import("../../api/client.js").SchemaError[]}) => void} props.onDrafted
 *   Called once the run reaches a terminal state with a draft — including an invalid one.
 * @param {() => boolean} [props.confirmReplace]
 *   Asked *before* the request goes out, so a dirty editor is defended up front rather than by
 *   a dialog that pops up minutes later when the draft lands. Returning false aborts.
 */
export default function SchemaInit({ onDrafted, confirmReplace }) {
  const [description, setDescription] = useState("");
  const [provider, setProvider] = useState(DEFAULT_PROVIDER);
  const [model, setModel] = useState(DEFAULT_MODEL[DEFAULT_PROVIDER]);
  const [apiBase, setApiBase] = useState("");
  const [modelEdited, setModelEdited] = useState(false);
  // status: "idle" | "starting" | "running" | "done" | "error"
  const [status, setStatus] = useState("idle");
  const [attempts, setAttempts] = useState([]);
  const [error, setError] = useState(null);
  const [streamDropped, setStreamDropped] = useState(false);
  const unsubscribeRef = useRef(null);
  const doneRef = useRef(false);

  // Close the stream if the editor unmounts mid-draft; the run keeps going server-side, but
  // nothing here is listening any more.
  useEffect(() => () => unsubscribeRef.current?.(), []);

  const busy = status === "starting" || status === "running";
  const canGenerate =
    description.trim() !== "" && model.trim() !== "" && apiBaseError(apiBase) === null && !busy;

  function finish(payload) {
    if (doneRef.current) return;
    doneRef.current = true;
    unsubscribeRef.current?.();
    unsubscribeRef.current = null;

    // A crash (`failed`) carries no schema; anything else that somehow ends without one is
    // reported the same way rather than silently doing nothing.
    if (!payload.schema) {
      setError(payload.error || "Schema drafting ended without a draft.");
      setStatus("error");
      return;
    }
    setStatus("done");
    onDrafted({
      schema: payload.schema,
      valid: Boolean(payload.valid),
      errors: payload.errors ?? [],
    });
  }

  function handleEvent(event) {
    const { event_type: type, payload } = event;
    if (type === "attempt_started") {
      setStatus("running");
      setAttempts((prev) => [
        ...prev,
        { attempt: payload.attempt, maxAttempts: payload.max_attempts, state: "running" },
      ]);
    } else if (type === "attempt_result") {
      setAttempts((prev) =>
        prev.map((entry) =>
          entry.attempt === payload.attempt
            ? {
                ...entry,
                state: "done",
                valid: payload.valid,
                errorCount: payload.error_count,
              }
            : entry,
        ),
      );
    } else if (type === "init_completed") {
      finish(payload);
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!canGenerate) return;
    if (confirmReplace && !confirmReplace()) return;

    unsubscribeRef.current?.();
    doneRef.current = false;
    setAttempts([]);
    setError(null);
    setStreamDropped(false);
    setStatus("starting");

    let run;
    try {
      run = await createSchemaInit({
        description: description.trim(),
        provider,
        model: model.trim(),
        ...(apiBase.trim() !== "" && { api_base: apiBase.trim() }),
      });
    } catch (err) {
      setError(err.message || "Could not start schema drafting.");
      setStatus("error");
      return;
    }

    setStatus("running");
    // Init events are retained and replayed, so subscribing after the POST cannot miss the
    // first attempt — no hydrate-then-subscribe dance is needed here (unlike run progress).
    unsubscribeRef.current = subscribeToSchemaInitEvents(run.id, handleEvent, async () => {
      // Stream dropped before the terminal event: reconcile once by polling.
      if (doneRef.current) return;
      setStreamDropped(true);
      try {
        const state = await getSchemaInit(run.id);
        if (state.status === "completed" && state.result) {
          finish({ ...state.result, status: state.status, error: state.error });
        } else if (state.status === "failed" || state.status === "cancelled") {
          finish({ schema: null, error: state.error });
        }
      } catch {
        /* leave the dropped notice up; the run is still knowable by polling later */
      }
    });
  }

  return (
    <form
      onSubmit={handleSubmit}
      aria-label="Generate schema from a description"
      className="flex flex-col gap-3 border-t border-line-divider pt-4"
    >
      <div>
        <h3 className="text-body font-semibold text-ink-primary">Generate from a description</h3>
        <p className="text-caption text-ink-tertiary">
          The model drafts a schema, validates it, and re-drafts against its own errors. Review
          the result before running it.
        </p>
      </div>

      <div className="flex flex-col gap-1.5">
        <label htmlFor="init-description" className="text-caption text-ink-secondary">
          Description
        </label>
        <textarea
          id="init-description"
          rows={3}
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          disabled={busy}
          placeholder="Support tickets: customers, agents, and tickets with an LLM-written subject and description."
          className={inputClass(false, "resize-y disabled:opacity-60")}
        />
      </div>

      <ProviderModelFields
        idPrefix="init"
        provider={provider}
        model={model}
        onProviderChange={(next, defaultModel) => {
          setProvider(next);
          if (!modelEdited) setModel(defaultModel);
        }}
        onModelChange={(value) => {
          setModel(value);
          setModelEdited(true);
        }}
        modelError={model.trim() === "" ? "Model is required." : null}
        apiBase={apiBase}
        onApiBaseChange={setApiBase}
      />

      {attempts.length > 0 && <AttemptList attempts={attempts} />}

      {streamDropped && status === "running" && (
        <p className="border-l-[3px] border-warning bg-warning-muted px-2.5 py-1.5 text-caption text-ink-secondary">
          Live updates dropped. Still drafting — the result will appear when it lands.
        </p>
      )}

      {error && (
        <p
          role="alert"
          className="border-l-[3px] border-error bg-error-muted px-2.5 py-1.5 text-body text-ink-primary"
        >
          {error}
        </p>
      )}

      <div>
        <button
          type="submit"
          disabled={!canGenerate}
          className="rounded-md border border-line-strong bg-accent-muted px-4 py-2 text-caption font-semibold text-accent-light transition hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
        >
          {busy ? "Generating…" : "Generate schema"}
        </button>
      </div>
    </form>
  );
}

// The retry history: one row per attempt, appended as it starts and completed in place when its
// result arrives. Colour is never the only cue — every row says what happened in words.
function AttemptList({ attempts }) {
  return (
    <ol
      aria-live="polite"
      aria-label="Drafting attempts"
      className="flex flex-col gap-1 rounded-md border border-line bg-surface-inset px-3 py-2"
    >
      {attempts.map((entry) => (
        <li key={entry.attempt} className="flex items-baseline gap-2 text-caption">
          <span className="font-mono text-ink-tertiary">
            {String(entry.attempt).padStart(2, "0")}
          </span>
          <span className="font-mono text-ink-secondary">
            Attempt {entry.attempt}/{entry.maxAttempts}
          </span>
          <span className={attemptToneClass(entry)}>{attemptLabel(entry)}</span>
        </li>
      ))}
    </ol>
  );
}

function attemptLabel(entry) {
  if (entry.state === "running") return "drafting…";
  if (entry.valid) return "valid";
  const n = entry.errorCount ?? 0;
  return `${n} issue${n === 1 ? "" : "s"} found`;
}

function attemptToneClass(entry) {
  if (entry.state === "running") return "text-ink-secondary";
  return entry.valid ? "text-success" : "text-warning";
}
