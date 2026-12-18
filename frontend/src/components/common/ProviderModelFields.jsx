// The provider/model/base-URL trio, shared by every surface that commissions an LLM call: the run
// configuration form (POST /runs) and the schema-drafting panel (POST /schema/init). Both
// backend bodies take the same provider enum and a free-text model, so they take the same
// control here — one component, so the two can't drift apart.
//
// It never renders an API-key field: credentials come from the server environment (or, on the
// hosted demo, from a session the UI does not own). No code path here touches a secret.

/** The default pairing: an open-weights model on a self-hosted OpenAI-compatible server. */
export const DEFAULT_PROVIDER = "openai";

/** Provider enum, mirroring the backend's shared `Provider`. */
export const PROVIDERS = ["ollama", "openai", "anthropic", "gemini"];

/**
 * Sensible starting model per provider, only as an editable default — the field stays free
 * text so any model the server has configured works.
 */
export const DEFAULT_MODEL = {
  ollama: "llama3",
  openai: "Qwen/Qwen4-35B-A3B",
  anthropic: "claude-3-5-haiku",
  gemini: "gemini-3.5-flash-lite",
};

/**
 * Shared input styling: `--bg-inset` body, `--border-default` at rest, `--error` when invalid,
 * and a visible focus ring (never removed).
 *
 * @param {boolean} hasError
 * @param {string} [extra]  Additional utility classes.
 * @returns {string}
 */
export function inputClass(hasError, extra = "") {
  return [
    "rounded-md border bg-surface-inset px-2.5 py-1.5 text-body text-ink-primary",
    "placeholder:text-ink-tertiary",
    "focus:outline focus:outline-2 focus:outline-offset-0 focus:outline-line-focus",
    hasError ? "border-error" : "border-line",
    extra,
  ]
    .filter(Boolean)
    .join(" ");
}

/**
 * One inline field-level error: `--error` left border, no filled red block.
 *
 * @param {Object} props
 * @param {string} [props.entity]  Optional mono-rendered subject of the error.
 * @param {string} props.message
 */
export function FieldError({ entity, message }) {
  return (
    <p className="mt-1.5 border-l-[3px] border-error pl-2 text-caption text-error">
      {entity && <span className="font-mono">{entity}: </span>}
      {message}
    </p>
  );
}

/**
 * Why a base URL can't be sent, or null when it can (empty means "server default"). Only the
 * shape is checked here; which hosts the server agrees to call is the backend's decision.
 *
 * @param {string} value
 * @returns {?string}
 */
export function apiBaseError(value) {
  const trimmed = value.trim();
  return trimmed === "" || /^https?:\/\/[^\s/]+/.test(trimmed)
    ? null
    : "Use an http(s) URL, e.g. http://localhost:8080/v1.";
}

/**
 * Provider select + model text input side by side, with the endpoint's base URL below.
 *
 * The model auto-follows the provider's default until the user edits it once; after that the
 * choice is theirs and a provider switch leaves it alone. That "edited" bit is owned by the
 * caller so this component stays controlled and stateless.
 *
 * @param {Object} props
 * @param {string} props.idPrefix   Unique per instance — two of these can share a page.
 * @param {string} props.provider
 * @param {string} props.model
 * @param {(provider: string, defaultModel: string) => void} props.onProviderChange
 *   Called with the picked provider and that provider's default model, so the caller can
 *   decide whether to adopt the default (it hasn't been edited) or keep the current model.
 * @param {(model: string) => void} props.onModelChange
 * @param {?string} [props.modelError]  Rendered under the pair when set.
 * @param {string} props.apiBase        Base URL of the endpoint; empty uses the server's own.
 * @param {(apiBase: string) => void} props.onApiBaseChange
 */
export default function ProviderModelFields({
  idPrefix,
  provider,
  model,
  onProviderChange,
  onModelChange,
  modelError = null,
  apiBase,
  onApiBaseChange,
}) {
  const providerId = `${idPrefix}-provider`;
  const modelId = `${idPrefix}-model`;
  const apiBaseId = `${idPrefix}-api-base`;
  const baseError = apiBaseError(apiBase);

  return (
    <div>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <div className="flex flex-col gap-1.5">
          <label htmlFor={providerId} className="text-body text-ink-secondary">
            Provider
          </label>
          <select
            id={providerId}
            value={provider}
            onChange={(e) => onProviderChange(e.target.value, DEFAULT_MODEL[e.target.value] ?? "")}
            className={inputClass(false)}
          >
            {PROVIDERS.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>

        <div className="flex flex-col gap-1.5">
          <label htmlFor={modelId} className="text-body text-ink-secondary">
            Model
          </label>
          <input
            id={modelId}
            type="text"
            value={model}
            onChange={(e) => onModelChange(e.target.value)}
            aria-invalid={Boolean(modelError)}
            className={inputClass(Boolean(modelError), "font-mono text-code")}
          />
        </div>
      </div>
      {modelError && <FieldError message={modelError} />}

      <div className="mt-4 flex flex-col gap-1.5">
        <label htmlFor={apiBaseId} className="text-body text-ink-secondary">
          Base URL <span className="text-ink-tertiary">(optional)</span>
        </label>
        <input
          id={apiBaseId}
          type="text"
          spellCheck="false"
          placeholder="http://localhost:8080/v1"
          value={apiBase}
          onChange={(e) => onApiBaseChange(e.target.value)}
          aria-invalid={Boolean(baseError)}
          aria-describedby={`${apiBaseId}-hint`}
          className={inputClass(Boolean(baseError), "font-mono text-code")}
        />
        <p id={`${apiBaseId}-hint`} className="text-caption text-ink-tertiary">
          Where a local model is served. Empty uses the server environment, then the
          provider&apos;s own endpoint.
        </p>
        {baseError && <FieldError message={baseError} />}
      </div>
    </div>
  );
}
