import { useEffect, useMemo, useRef, useState } from "react";
import CodeMirror from "@uiw/react-codemirror";
import { yaml } from "@codemirror/lang-yaml";

import { getDslCatalog, validateSchema } from "../../api/client.js";
import { DEFAULT_SCHEMA } from "../../data/defaultSchema.js";
import { TEMPLATES } from "../../data/templates/index.js";
import { buildSchemaExtensions, insertSnippet, SNIPPETS } from "./schemaAssist.js";
import { buildFix, applyFix } from "./quickFix.js";
import { hasComments } from "./schemaModel.js";
import VisualSchemaEditor from "./VisualSchemaEditor.jsx";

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
  // The picked template, and the exact text it put in the editor. Comparing that text against
  // `content` is the whole "unsaved changes" check — no dirty flag to keep in sync.
  const [templateId, setTemplateId] = useState(TEMPLATES[0].id);
  const [templateContent, setTemplateContent] = useState(DEFAULT_SCHEMA);
  // status: "idle" | "validating" | "success" | "error"
  const [status, setStatus] = useState("idle");
  const [report, setReport] = useState(null);
  const [errors, setErrors] = useState([]);
  // The DSL catalog powers autocomplete, hover, and the missing-key quick-fix. It is static
  // per backend build, so it is fetched once on mount and cached; every feature reads this
  // copy, never refetching per keystroke. A failed fetch leaves it null and the assisted
  // features degrade gracefully rather than blocking editing.
  const [catalog, setCatalog] = useState(null);
  // mode: "visual" | "yaml" — two synchronised views of the same `content`. Visual is the
  // default so users who don't know the DSL can start structurally; YAML is one click away and
  // stays the escape hatch for anything the form can't express.
  const [mode, setMode] = useState("visual");
  // Shown once, the first time a Visual edit re-emits YAML that contained comments — an honest
  // heads-up that comments on/near a changed node may not survive the round-trip.
  const [commentNoticeShown, setCommentNoticeShown] = useState(false);
  const viewRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    getDslCatalog()
      .then((value) => {
        if (!cancelled) setCatalog(value);
      })
      .catch(() => {
        // Assisted editing is optional; validation still works without the catalog.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const extensions = useMemo(() => [yaml(), ...buildSchemaExtensions(catalog)], [catalog]);

  async function runValidation(text) {
    setStatus("validating");
    try {
      const result = await validateSchema(text);
      if (result.ok) {
        setReport(result.report);
        setErrors([]);
        setStatus("success");
        onValidatedReport?.(result.report);
        onValidatedContent?.(text);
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

  // Applying a quick-fix is a scoped text transform followed by an automatic re-validation —
  // the same result the user would get from clicking "Run validation" after editing by hand.
  function handleApplyFix(fix) {
    const next = applyFix(content, fix);
    setContent(next);
    runValidation(next);
  }

  function handleInsert(template) {
    insertSnippet(viewRef.current, template);
  }

  // Loading a template is the same state as a fresh paste: new text, nothing validated yet. The
  // dependency graph is cleared too — the last report describes a schema no longer in the editor.
  // Reloading the *current* template is the same operation, which is what "Reset changes" is.
  function loadTemplate(id, confirmMessage) {
    const template = TEMPLATES.find((entry) => entry.id === id);
    if (!template || template.content === content) return;
    // ponytail: native confirm(). A custom modal buys nothing until there is more to say here.
    if (content !== templateContent && !window.confirm(confirmMessage)) return;
    setTemplateId(template.id);
    setTemplateContent(template.content);
    setContent(template.content);
    setReport(null);
    setErrors([]);
    setStatus("idle");
    onValidatedReport?.(null);
    onValidatedContent?.(null);
  }

  // A Visual edit re-emits the whole document. If it had comments and we haven't warned yet,
  // surface the round-trip caveat once (never mangle a hand-written file silently).
  function handleVisualChange(nextText) {
    if (!commentNoticeShown && hasComments(content)) {
      setCommentNoticeShown(true);
    }
    setContent(nextText);
  }

  return (
    <section className="flex flex-col gap-3" aria-label="Schema editor">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-heading font-semibold text-ink-primary">Schema</h2>
          <p className="text-caption text-ink-tertiary">
            Start from a template, or edit it into your own.
          </p>
        </div>
        <button
          type="button"
          onClick={() => runValidation(content)}
          disabled={status === "validating"}
          className="rounded-md bg-accent px-4 py-2 text-body font-medium text-ink-on-accent transition hover:bg-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
        >
          {status === "validating" ? "Validating…" : "Run validation"}
        </button>
      </div>

      <TemplatePicker
        templateId={templateId}
        onPick={(id) => loadTemplate(id, "Discard the current schema and load this template?")}
      />

      <div className="flex flex-wrap items-center justify-between gap-2">
        <ModeToggle mode={mode} onChange={setMode} />
        {mode === "yaml" && (
          <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Insert snippet">
            <InsertButton onClick={() => handleInsert(SNIPPETS.entity)}>+ Entity</InsertButton>
            <InsertButton onClick={() => handleInsert(SNIPPETS.fieldFaker)}>+ Field</InsertButton>
            <InsertButton onClick={() => handleInsert(SNIPPETS.relation)}>+ Relation</InsertButton>
          </div>
        )}
      </div>

      {mode === "visual" && commentNoticeShown && (
        <p
          role="status"
          className="rounded-md border border-warning bg-warning-muted px-3 py-2 text-caption text-ink-secondary"
        >
          Editing visually rewrites the YAML — comments may not be fully preserved. Use the YAML
          view for comment-sensitive edits.
        </p>
      )}

      {mode === "visual" ? (
        <VisualSchemaEditor
          content={content}
          catalog={catalog}
          onChange={handleVisualChange}
          onResetTemplate={() => loadTemplate(templateId, "Discard your changes and reload this template?")}
        />
      ) : (
        <div className="overflow-hidden rounded-lg border border-line">
          <CodeMirror
            value={content}
            height="420px"
            theme="dark"
            extensions={extensions}
            onChange={(value) => setContent(value)}
            onCreateEditor={(view) => {
              viewRef.current = view;
            }}
            data-testid="schema-codemirror"
          />
        </div>
      )}

      <ResultPanel
        status={status}
        report={report}
        errors={errors}
        content={content}
        catalog={catalog}
        onApplyFix={handleApplyFix}
      />
    </section>
  );
}

// ponytail: a native <select>, not a chip row or a modal. It fits the six descriptions without
// wrapping, is keyboard- and screen-reader-accessible for free, and stays a quick starting point
// rather than a "new project" flow.
function TemplatePicker({ templateId, onPick }) {
  return (
    <div className="flex flex-wrap items-center gap-2">
      <label htmlFor="schema-template" className="text-caption text-ink-secondary">
        Template
      </label>
      <select
        id="schema-template"
        value={templateId}
        onChange={(event) => onPick(event.target.value)}
        className="min-w-0 flex-1 rounded-md border border-line bg-surface px-2.5 py-1 text-caption text-ink-primary transition hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
      >
        {TEMPLATES.map((template) => (
          <option key={template.id} value={template.id}>
            {template.label} — {template.description}
          </option>
        ))}
      </select>
    </div>
  );
}

function ModeToggle({ mode, onChange }) {
  // Segmented control, same pattern as the export-format control: active segment on --accent.
  const segments = [
    ["visual", "Visual"],
    ["yaml", "YAML"],
  ];
  return (
    <div
      className="inline-flex overflow-hidden rounded-md border border-line"
      role="group"
      aria-label="Editor mode"
    >
      {segments.map(([value, label]) => {
        const active = mode === value;
        return (
          <button
            key={value}
            type="button"
            onClick={() => onChange(value)}
            aria-pressed={active}
            className={`px-3 py-1 text-caption font-medium transition focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus ${
              active
                ? "bg-accent text-ink-on-accent"
                : "bg-surface text-ink-secondary hover:text-ink-primary"
            }`}
          >
            {label}
          </button>
        );
      })}
    </div>
  );
}

function InsertButton({ onClick, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="rounded-md border border-line bg-surface px-2.5 py-1 font-mono text-caption text-accent transition hover:border-line-focus hover:text-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
    >
      {children}
    </button>
  );
}

function ResultPanel({ status, report, errors, content, catalog, onApplyFix }) {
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
          {errors.map((error, index) => {
            const fix = buildFix(error, content, catalog);
            return (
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
                {fix && (
                  <button
                    type="button"
                    onClick={() => onApplyFix(fix)}
                    className="mt-1.5 inline-flex items-center rounded border border-line-strong bg-surface-raised px-2 py-0.5 font-mono text-caption text-accent transition hover:border-line-focus hover:text-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
                  >
                    {fix.label}
                  </button>
                )}
              </li>
            );
          })}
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
