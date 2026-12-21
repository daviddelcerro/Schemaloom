import { useMemo, useState } from "react";

import { createRun } from "../../api/client.js";
import ProviderModelFields, {
  DEFAULT_MODEL,
  DEFAULT_PROVIDER,
  FieldError,
  apiBaseError,
  inputClass,
} from "../common/ProviderModelFields.jsx";
import Segmented from "../common/Segmented.jsx";

// The run-configuration form. It maps directly onto the backend's POST /runs body — the
// same RunConfig the CLI and library express — so no interface grows behaviour the others
// can't. It never touches provider credentials: those live server-side.
//
// The provider/model pair is the shared control (also used by the schema-drafting panel), so
// the two LLM-commissioning surfaces offer exactly the same providers and defaults.

const DEFAULT_BATCH_SIZE = 50;

// Implemented export formats only. Value is the string the backend's exporter map keys on;
// label is what the segmented control shows.
const OUTPUT_FORMATS = [
  ["jsonl", "JSONL"],
  ["csv", "CSV"],
  ["json", "JSON"],
  ["parquet", "PARQUET"],
  ["hf", "HF"],
  ["sql", "SQL"],
];

// The formats that can publish somewhere other than the run's output directory. Each names
// the single destination field it takes (the backend's `output_target`); every other format
// renders no extra input. The destination stays optional — empty means "keep it local".
const OUTPUT_TARGETS = {
  hf: {
    label: "Hugging Face repo",
    placeholder: "owner/dataset",
    hint: "Empty saves the dataset in the run's output directory instead of pushing. Hub credentials come from the server environment.",
    validate: (value) => (/^[\w.-]+\/[\w.-]+$/.test(value) ? null : "Use owner/dataset."),
  },
  sql: {
    label: "Database URL",
    placeholder: "postgresql+psycopg://user@host/db",
    hint: "Empty writes dataset.db (SQLite) in the run's output directory. Other databases need the sql extra on the server.",
    validate: (value) =>
      value.includes("://") ? null : "Use a SQLAlchemy URL, e.g. sqlite:///dataset.db.",
  },
};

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
  const [provider, setProvider] = useState(DEFAULT_PROVIDER);
  const [model, setModel] = useState(DEFAULT_MODEL[DEFAULT_PROVIDER]);
  const [apiBase, setApiBase] = useState("");
  const [modelEdited, setModelEdited] = useState(false);
  const [outputFormat, setOutputFormat] = useState("jsonl");
  const [outputTarget, setOutputTarget] = useState("");
  const [seed, setSeed] = useState("");
  const [batchSize, setBatchSize] = useState(String(DEFAULT_BATCH_SIZE));
  const [checkPlausibility, setCheckPlausibility] = useState(false);
  const [reasoning, setReasoning] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState(null);

  const rowErrors = useMemo(() => validateRows(rows, entityOrder), [rows, entityOrder]);
  const seedError = seed.trim() !== "" && !isNonNegativeInt(seed) ? "Seed must be a whole number." : null;
  const batchError =
    batchSize.trim() !== "" && !isPositiveInt(batchSize) ? "Batch size must be a positive whole number." : null;
  const modelError = model.trim() === "" ? "Model is required." : null;

  // Only the publishing formats take a destination, and only a non-empty one is checked —
  // empty is the documented "keep it local" case, not an error.
  const targetSpec = OUTPUT_TARGETS[outputFormat] ?? null;
  const targetError =
    targetSpec && outputTarget.trim() !== "" ? targetSpec.validate(outputTarget.trim()) : null;

  const hasErrors =
    Object.keys(rowErrors).length > 0 ||
    seedError !== null ||
    batchError !== null ||
    modelError !== null ||
    apiBaseError(apiBase) !== null ||
    targetError !== null;

  function handleProviderChange(next, defaultModel) {
    setProvider(next);
    // Track whether the user has customised the model; only auto-swap the default if not.
    if (!modelEdited) {
      setModel(defaultModel);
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
    if (apiBase.trim() !== "") {
      body.api_base = apiBase.trim();
    }
    if (reasoning) {
      body.reasoning = true;
    }
    if (targetSpec && outputTarget.trim() !== "") {
      body.output_target = outputTarget.trim();
    }
    if (seed.trim() !== "") {
      body.seed = Number(seed);
    }
    if (batchSize.trim() !== "") {
      body.batch_size = Number(batchSize);
    }
    if (checkPlausibility) {
      body.check_plausibility = true;
    }

    try {
      const run = await createRun(body);
      onRunStarted(run);
    } catch (err) {
      setSubmitError(err.message || "Could not start the run.");
    } finally {
      // The form stays mounted under the run's progress, so success must release the button too.
      setSubmitting(false);
    }
  }

  return (
    <section aria-label="Run configuration">
      <form
        onSubmit={handleSubmit}
        className="flex flex-col gap-[22px] rounded-lg border border-line bg-surface p-[22px]"
      >
        <fieldset disabled={submitting} className="contents">
          <div>
            <legend className="mb-3 text-caption font-semibold uppercase tracking-wider text-ink-tertiary">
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
                      className={inputClass(
                        Boolean(rowErrors[name]),
                        "w-[88px] text-right font-mono text-code",
                      )}
                    />
                  </div>
                </div>
              ))}
            </div>
            {Object.entries(rowErrors).map(([name, message]) => (
              <FieldError key={name} entity={name} message={message} />
            ))}
          </div>

          <div className="border-t border-line-divider pt-[22px]">
            <ProviderModelFields
              idPrefix="run"
              provider={provider}
              model={model}
              onProviderChange={handleProviderChange}
              onModelChange={(value) => {
                setModel(value);
                setModelEdited(true);
              }}
              modelError={modelError}
              apiBase={apiBase}
              onApiBaseChange={setApiBase}
            />
          </div>

          <div className="flex flex-col gap-1.5">
            <span className="text-caption text-ink-secondary">Output format</span>
            <Segmented
              label="Output format"
              value={outputFormat}
              options={OUTPUT_FORMATS}
              onChange={setOutputFormat}
              radio
              mono
              full
            />
          </div>

          {targetSpec && (
            <div className="flex flex-col gap-1.5">
              <label htmlFor="output-target" className="text-caption text-ink-secondary">
                {targetSpec.label} <span className="text-ink-tertiary">(optional)</span>
              </label>
              <input
                id="output-target"
                type="text"
                spellCheck="false"
                placeholder={targetSpec.placeholder}
                value={outputTarget}
                onChange={(e) => setOutputTarget(e.target.value)}
                aria-invalid={Boolean(targetError)}
                className={inputClass(Boolean(targetError), "w-full font-mono")}
              />
              <p className="text-caption text-ink-tertiary">{targetSpec.hint}</p>
              {targetError && <FieldError message={targetError} />}
            </div>
          )}

          <div className="flex flex-col gap-1.5">
            <label htmlFor="seed" className="text-caption text-ink-secondary">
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
              className={inputClass(Boolean(seedError), "w-full")}
            />
            {seedError && <FieldError message={seedError} />}
          </div>

          <div className="border-t border-line-divider pt-4">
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
                  className={inputClass(Boolean(batchError), "w-full")}
                />
                <p className="text-caption text-ink-tertiary">
                  Rows generated and curated per streamed batch. Default {DEFAULT_BATCH_SIZE}.
                </p>
                {batchError && <FieldError message={batchError} />}

                <label htmlFor="check-plausibility" className="mt-4 flex items-start gap-2.5">
                  <input
                    id="check-plausibility"
                    type="checkbox"
                    checked={checkPlausibility}
                    onChange={(e) => setCheckPlausibility(e.target.checked)}
                    className="mt-0.5 h-4 w-4 shrink-0 accent-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
                  />
                  <span>
                    <span className="text-body text-ink-secondary">Check row plausibility</span>
                    <span className="mt-0.5 block text-caption text-ink-tertiary">
                      Audits each batch for impossible field combinations (a studio with four
                      bedrooms). One extra model call per batch; flagged rows are reported in the
                      run summary, never discarded.
                    </span>
                  </span>
                </label>

                <label htmlFor="reasoning" className="mt-4 flex items-start gap-2.5">
                  <input
                    id="reasoning"
                    type="checkbox"
                    checked={reasoning}
                    onChange={(e) => setReasoning(e.target.checked)}
                    className="mt-0.5 h-4 w-4 shrink-0 accent-accent focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
                  />
                  <span>
                    <span className="text-body text-ink-secondary">Let the model reason</span>
                    <span className="mt-0.5 block text-caption text-ink-tertiary">
                      Self-hosted models think before writing each field. Slower, and rarely
                      worth it for short text.
                    </span>
                  </span>
                </label>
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

          <div className="border-t border-line-divider pt-[18px]">
            <button
              type="submit"
              disabled={hasErrors || submitting}
              className="w-full rounded-md bg-accent px-4 py-3 text-body font-semibold text-ink-on-accent transition hover:bg-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
            >
              {submitting ? "Starting run…" : "Start run"}
            </button>
            <p className="mt-2.5 text-center text-caption text-ink-tertiary">
              {hasErrors && !submitting
                ? "Fix the highlighted fields to continue."
                : "Live progress opens once the run begins."}
            </p>
          </div>
        </fieldset>
      </form>
    </section>
  );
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
