import { useState } from "react";
import CodeMirror from "@uiw/react-codemirror";
import { yaml } from "@codemirror/lang-yaml";

import { validateSchema } from "../../api/client.js";
import { DEFAULT_SCHEMA, DEFAULT_SCHEMA_NAME } from "../../data/defaultSchema.js";

// The editor uses a manual "Validate" button rather than debounced on-type validation.
// Deliberate for this first pass: it is simpler, avoids spamming the backend (and, on the
// hosted demo, the user's provider quota is irrelevant here but network noise still is),
// and makes the success/error transition explicit. Debounced live validation can replace
// this later without changing the result-panel contract.

/**
 * Schema editing surface: a CodeMirror YAML editor, a Validate button, and a result panel
 * that renders the backend's structured response.
 *
 * @param {Object} props
 * @param {(report: (import("../../api/client.js").ValidationReport | null)) => void} props.onValidatedReport
 *   Called after each validation with the successful report, or `null` on failure, so the
 *   dependency graph updates (and clears on failure).
 * @param {(content: (string | null)) => void} [props.onValidatedContent]
 *   Called alongside `onValidatedReport` with the exact editor text that passed validation
 *   (or `null` on failure), so the run form can submit the same schema the user validated.
 */
export default function SchemaEditor({ onValidatedReport, onValidatedContent }) {
  const [content, setContent] = useState(DEFAULT_SCHEMA);
  // status: "idle" | "validating" | "success" | "error"
  const [status, setStatus] = useState("idle");
  const [report, setReport] = useState(null);
  const [errors, setErrors] = useState([]);

  async function handleValidate() {
    setStatus("validating");
    try {
      const result = await validateSchema(content);
      if (result.ok) {
        setReport(result.report);
        setErrors([]);
        setStatus("success");
        onValidatedReport?.(result.report);
        onValidatedContent?.(content);
      } else {
        setReport(null);
        setErrors(result.errors);
        setStatus("error");
        onValidatedReport?.(null);
        onValidatedContent?.(null);
      }
    } catch (err) {
      setReport(null);
      setErrors([
        { entity: null, field: null, key: null, message: `Could not reach the server: ${err.message}` },
      ]);
      setStatus("error");
      onValidatedReport?.(null);
      onValidatedContent?.(null);
    }
  }

  return (
    <section className="flex flex-col gap-3" aria-label="Schema editor">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-heading font-semibold text-ink-primary">Schema</h2>
          <p className="text-caption text-ink-tertiary">
            Editing example: <span className="font-mono">{DEFAULT_SCHEMA_NAME}</span>
          </p>
        </div>
        <button
          type="button"
          onClick={handleValidate}
          disabled={status === "validating"}
          className="rounded-md bg-accent px-4 py-2 text-body font-medium text-ink-on-accent transition hover:bg-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
        >
          {status === "validating" ? "Validating…" : "Run validation"}
        </button>
      </div>

      <div className="overflow-hidden rounded-lg border border-line">
        <CodeMirror
          value={content}
          height="420px"
          theme="dark"
          extensions={[yaml()]}
          onChange={(value) => setContent(value)}
          data-testid="schema-codemirror"
        />
      </div>

      <ResultPanel status={status} report={report} errors={errors} />
    </section>
  );
}

function ResultPanel({ status, report, errors }) {
  if (status === "idle") {
    return (
      <p
        data-testid="validation-result"
        className="rounded-md border border-line bg-surface px-3 py-2 text-body text-ink-secondary"
      >
        Edit the schema and press <span className="font-medium text-ink-primary">Run validation</span>{" "}
        to check it.
      </p>
    );
  }

  if (status === "validating") {
    return (
      <p
        data-testid="validation-result"
        className="rounded-md border border-line bg-surface px-3 py-2 text-body text-ink-secondary"
      >
        Validating…
      </p>
    );
  }

  if (status === "error") {
    return (
      <div
        data-testid="validation-result"
        role="alert"
        className="rounded-md border border-line bg-surface px-3 py-2 text-body"
      >
        <p className="font-semibold text-error">
          {errors.length} {errors.length === 1 ? "error" : "errors"} found
        </p>
        <ul className="mt-2 space-y-2">
          {errors.map((error, index) => (
            <li
              key={index}
              className="border-l-[3px] border-error bg-error-muted px-2.5 py-1.5"
            >
              <div className="flex flex-wrap gap-1.5">
                {error.entity && <Tag label="entity" value={error.entity} tone="entity" />}
                {error.field && <Tag label="field" value={error.field} tone="field" />}
                {error.key && <Tag label="key" value={error.key} tone="key" />}
              </div>
              <p className="mt-1 text-ink-primary">{error.message}</p>
            </li>
          ))}
        </ul>
      </div>
    );
  }

  // status === "success"
  return (
    <div
      data-testid="validation-result"
      className="rounded-md border border-line bg-surface px-3 py-2 text-body"
    >
      <p className="font-semibold text-success">
        Schema “<span className="font-mono">{report.name}</span>” is valid.
      </p>
      <div className="mt-1 flex gap-4 text-ink-secondary">
        <span>
          <span className="font-medium text-ink-primary">{report.entity_count}</span> entities
        </span>
        <span>
          <span className="font-medium text-ink-primary">{report.field_count}</span> fields
        </span>
      </div>

      <p className="mt-2 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
        Entity generation order
      </p>
      <ol className="mt-1 list-decimal pl-5 text-ink-secondary">
        {report.entity_order.map((name) => (
          <li key={name} className="font-mono text-code text-ink-primary">
            {name}
          </li>
        ))}
      </ol>

      <p className="mt-2 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
        Field generation order
      </p>
      <ul className="mt-1 space-y-1 text-ink-secondary">
        {report.entity_order.map((name) => (
          <li key={name}>
            <span className="font-mono text-code text-ink-primary">{name}:</span>{" "}
            <span className="font-mono text-code">
              {report.entities[name].field_order.join(" → ")}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Tag({ label, value, tone }) {
  const tones = {
    entity: "bg-surface-raised text-ink-secondary",
    field: "bg-surface-raised text-info",
    key: "bg-surface-raised text-warning",
  };
  return (
    <span className={`rounded px-1.5 py-0.5 font-mono text-caption ${tones[tone]}`}>
      {label}: {value}
    </span>
  );
}
