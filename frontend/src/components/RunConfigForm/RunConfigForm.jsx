import { useMemo, useState } from "react";

import { createRun } from "../../api/client.js";

// The run-configuration form. It maps directly onto the backend's POST /runs body — the
// same RunConfig the CLI and library express — so no interface grows behaviour the others
// can't. It never touches provider credentials: those live server-side.

const PROVIDERS = ["ollama", "openai", "anthropic", "gemini"];

// Sensible starting model per provider, only as an editable default — the field is free
// text so any model the server has configured works.
const DEFAULT_MODEL = {
  ollama: "llama3",
  openai: "gpt-4o-mini",
  anthropic: "claude-3-5-haiku",
  gemini: "gemini-1.5-flash",
};

const DEFAULT_BATCH_SIZE = 50;

// Implemented export formats only. Value is the string the backend's exporter map keys on;
// label is what the segmented control shows.
const OUTPUT_FORMATS = [
  ["jsonl", "JSONL"],
  ["csv", "CSV"],
  ["json", "JSON"],
];

/**
 * @param {Object} props
 * @param {import("../../api/client.js").ValidationReport} props.report
 *   The last successful validation report — its `entity_order` drives the row inputs and
 *   each entity's `count` pre-fills them. Reused as-is; the form never re-derives it.
 * @param {string} props.schemaContent
 *   The exact schema text that produced `report`. Sent inline to POST /runs so generation
 *   runs against what the user validated, not a re-fetch.
 * @param {(run: Object) => void} props.onRunStarted
 *   Called with the created run once POST /runs returns, handing off to the progress view.
 */
export default function RunConfigForm({ report, schemaContent, onRunStarted }) {
  const entityOrder = report.entity_order;

  // Row counts start from each entity's own schema count; the user may override any of
  // them. Keyed by entity name, stored as strings so the input can be cleared mid-edit.
  const [rows, setRows] = useState(() =>
    Object.fromEntries(entityOrder.map((name) => [name, String(report.entities[name].count)])),
  );
  const [provider, setProvider] = useState("ollama");
  const [model, setModel] = useState(DEFAULT_MODEL.ollama);
  const [modelEdited, setModelEdited] = useState(false);
  const [outputFormat, setOutputFormat] = useState("jsonl");
  const [seed, setSeed] = useState("");
  const [batchSize, setBatchSize] = useState(String(DEFAULT_BATCH_SIZE));
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState(null);

  const rowErrors = useMemo(() => validateRows(rows, entityOrder), [rows, entityOrder]);
  const seedError = seed.trim() !== "" && !isNonNegativeInt(seed) ? "Seed must be a whole number." : null;
  const batchError =
    batchSize.trim() !== "" && !isPositiveInt(batchSize) ? "Batch size must be a positive whole number." : null;
  const modelError = model.trim() === "" ? "Model is required." : null;

  const hasErrors =
    Object.keys(rowErrors).length > 0 || seedError !== null || batchError !== null || modelError !== null;

  function handleProviderChange(next) {
    setProvider(next);
    // Track whether the user has customised the model; only auto-swap the default if not.
    if (!modelEdited) {
      setModel(DEFAULT_MODEL[next] ?? "");
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (hasErrors || submitting) {
      return;
    }
    setSubmitting(true);
    setSubmitError(null);

    // Send the full row map (all entities). config.rows on the returned run is then
    // complete, which the progress view relies on for requested counts.
    const body = {
      schema: schemaContent,
      rows: Object.fromEntries(entityOrder.map((name) => [name, Number(rows[name])])),
      provider,
      model: model.trim(),
      output_format: outputFormat,
    };
    if (seed.trim() !== "") {
      body.seed = Number(seed);
    }
    if (batchSize.trim() !== "") {
      body.batch_size = Number(batchSize);
    }

    try {
      const run = await createRun(body);
      onRunStarted(run);
    } catch (err) {
      setSubmitError(err.message || "Could not start the run.");
      setSubmitting(false);
    }
  }

  return (
    <section aria-label="Run configuration" className="max-w-[720px]">
      <div className="mb-3">
        <h2 className="text-heading font-semibold text-ink-primary">Run configuration</h2>
        <p className="text-caption text-ink-secondary">
          Rows are pre-filled from the schema. Override any entity, pick a provider, then start
          the run.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-5 rounded-lg border border-line bg-surface p-5"
      >
        <fieldset disabled={submitting} className="contents">
          <div>
            <legend className="mb-2 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
              Rows per entity
            </legend>
            <div className="flex flex-col gap-2">
              {entityOrder.map((name, index) => (
                <div key={name} className="flex items-center gap-3">
                  <span
                    aria-hidden="true"
                    className="w-6 shrink-0 text-right font-mono text-caption text-ink-tertiary"
                  >
                    {String(index + 1).padStart(2, "0")}
                  </span>
                  <label
                    htmlFor={`rows-${name}`}
                    className="flex-1 truncate font-mono text-code text-ink-primary"
                  >
                    {name}
                  </label>
                  <div className="flex flex-col items-end">
                    <input
                      id={`rows-${name}`}
                      type="number"
                      min="1"
                      step="1"
                      inputMode="numeric"
                      value={rows[name]}
                      onChange={(e) => setRows((prev) => ({ ...prev, [name]: e.target.value }))}
                      aria-invalid={Boolean(rowErrors[name])}
                      className={inputClass(Boolean(rowErrors[name]), "w-28 text-right")}
                    />
                  </div>
                </div>
              ))}
            </div>
            {Object.entries(rowErrors).map(([name, message]) => (
              <FieldError key={name} entity={name} message={message} />
            ))}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div className="flex flex-col gap-1.5">
              <label htmlFor="provider" className="text-body text-ink-secondary">
                Provider
              </label>
              <select
                id="provider"
                value={provider}
                onChange={(e) => handleProviderChange(e.target.value)}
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
              <label htmlFor="model" className="text-body text-ink-secondary">
                Model
              </label>
              <input
                id="model"
                type="text"
                value={model}
                onChange={(e) => {
                  setModel(e.target.value);
                  setModelEdited(true);
                }}
                aria-invalid={Boolean(modelError)}
                className={inputClass(Boolean(modelError), "font-mono text-code")}
              />
            </div>
          </div>
          {modelError && <FieldError message={modelError} />}

          <div className="flex flex-col gap-1.5">
            <span id="output-format-label" className="text-body text-ink-secondary">
              Output format
            </span>
            <div
              role="radiogroup"
              aria-labelledby="output-format-label"
              className="inline-flex w-fit overflow-hidden rounded-md border border-line"
            >
              {OUTPUT_FORMATS.map(([value, label]) => {
                const selected = outputFormat === value;
                return (
                  <button
                    key={value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    onClick={() => setOutputFormat(value)}
                    className={[
                      "border-l border-line px-3 py-1.5 font-mono text-code first:border-l-0",
                      "focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-line-focus",
                      selected
                        ? "bg-accent text-ink-on-accent"
                        : "bg-surface-inset text-ink-secondary hover:text-ink-primary",
                    ].join(" ")}
                  >
                    {label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <label htmlFor="seed" className="text-body text-ink-secondary">
              Seed <span className="text-ink-tertiary">(optional)</span>
            </label>
            <input
              id="seed"
              type="number"
              step="1"
              inputMode="numeric"
              placeholder="Schema default"
              value={seed}
              onChange={(e) => setSeed(e.target.value)}
              aria-invalid={Boolean(seedError)}
              className={inputClass(Boolean(seedError), "w-48")}
            />
            {seedError && <FieldError message={seedError} />}
          </div>

          <div className="border-t border-line pt-3">
            <button
              type="button"
              onClick={() => setAdvancedOpen((v) => !v)}
              aria-expanded={advancedOpen}
              className="flex items-center gap-2 text-body text-ink-secondary hover:text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
            >
              <span aria-hidden="true" className="font-mono text-caption">
                {advancedOpen ? "-" : "+"}
              </span>
              Advanced
            </button>
            {advancedOpen && (
              <div className="mt-3 flex flex-col gap-1.5">
                <label htmlFor="batch-size" className="text-body text-ink-secondary">
                  Batch size
                </label>
                <input
                  id="batch-size"
                  type="number"
                  min="1"
                  step="1"
                  inputMode="numeric"
                  placeholder={String(DEFAULT_BATCH_SIZE)}
                  value={batchSize}
                  onChange={(e) => setBatchSize(e.target.value)}
                  aria-invalid={Boolean(batchError)}
                  className={inputClass(Boolean(batchError), "w-48")}
                />
                <p className="text-caption text-ink-tertiary">
                  Rows generated and curated per streamed batch. Default {DEFAULT_BATCH_SIZE}.
                </p>
                {batchError && <FieldError message={batchError} />}
              </div>
            )}
          </div>

          {submitError && (
            <div
              role="alert"
              className="rounded-md border-l-[3px] border-error bg-error-muted px-3 py-2 text-body text-ink-primary"
            >
              {submitError}
            </div>
          )}

          <div className="flex items-center gap-3">
            <button
              type="submit"
              disabled={hasErrors || submitting}
              className="rounded-md bg-accent px-4 py-2 text-body font-medium text-ink-on-accent transition hover:bg-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? "Starting run…" : "Start run"}
            </button>
            {hasErrors && !submitting && (
              <span className="text-caption text-ink-tertiary">
                Fix the highlighted fields to continue.
              </span>
            )}
          </div>
        </fieldset>
      </form>
    </section>
  );
}

function FieldError({ entity, message }) {
  return (
    <p className="mt-1.5 border-l-[3px] border-error pl-2 text-caption text-error">
      {entity && <span className="font-mono">{entity}: </span>}
      {message}
    </p>
  );
}

function inputClass(hasError, extra = "") {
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

function validateRows(rows, entityOrder) {
  const errors = {};
  for (const name of entityOrder) {
    const value = rows[name];
    if (value === undefined || String(value).trim() === "") {
      errors[name] = "Row count is required.";
    } else if (!isPositiveInt(value)) {
      errors[name] = "Row count must be a positive whole number.";
    }
  }
  return errors;
}

function isPositiveInt(value) {
  return /^\d+$/.test(String(value).trim()) && Number(value) > 0;
}

function isNonNegativeInt(value) {
  return /^\d+$/.test(String(value).trim());
}
