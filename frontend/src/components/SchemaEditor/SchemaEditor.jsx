import { useEffect, useMemo, useRef, useState } from "react";
import CodeMirror from "@uiw/react-codemirror";
import { yaml } from "@codemirror/lang-yaml";

import { getDslCatalog, getSchemaTemplates, validateSchema } from "../../api/client.js";
import SchemaInit from "../SchemaInit/SchemaInit.jsx";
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
 * Schema editing surface: two ways to get a starting schema (a template, or an LLM draft from a
 * description), a CodeMirror/visual editor over the result, a Validate button, and a result panel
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
  const [content, setContent] = useState("");
  // The starting schemas come from GET /schema/templates — the same package data the backend
  // feeds the drafting prompt, so the picker can't drift from what the server actually ships.
  // Static per backend build: fetched once on mount and cached here, exactly like the DSL
  // catalog. `null` = still loading; `[]` never happens on a healthy backend.
  const [templates, setTemplates] = useState(null);
  const [templatesError, setTemplatesError] = useState(null);
  // The picked template (empty when the editor holds an AI draft or a hand-written schema), and
  // the exact text that was last *loaded* into the editor. Comparing that text against `content`
  // is the whole "unsaved changes" check — no dirty flag to keep in sync.
  const [templateName, setTemplateName] = useState("");
  const [loadedContent, setLoadedContent] = useState("");
  // Provenance note for a schema the LLM drafted: success tone when it validated, warning tone
  // when it ran out of attempts (expected for a small local model, not an error). Cleared on the
  // next validation, which supersedes it.
  const [draftNotice, setDraftNotice] = useState(null);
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
  // Latest content, readable from the async template fetch without re-running its effect.
  const contentRef = useRef(content);
  contentRef.current = content;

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

  useEffect(() => {
    let cancelled = false;
    getSchemaTemplates()
      .then((value) => {
        if (cancelled) return;
        setTemplates(value);
        // The first template is the default schema on load — but only if the editor is still
        // untouched, so a slow catalog can never overwrite something the user already typed
        // (or a draft that landed first).
        if (value.length > 0 && contentRef.current === "") {
          setTemplateName(value[0].name);
          setLoadedContent(value[0].content);
          setContent(value[0].content);
        }
      })
      .catch((err) => {
        // The editor stays fully usable without templates: write a schema by hand, or draft one
        // from a description. Say what failed rather than showing an empty picker.
        if (!cancelled) setTemplatesError(err.message || "Could not load the templates.");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const extensions = useMemo(() => [yaml(), ...buildSchemaExtensions(catalog)], [catalog]);

  async function runValidation(text) {
    setStatus("validating");
    // A fresh validation supersedes the draft's provenance note — its "N issues remain" count
    // is about to be replaced by the real result.
    setDraftNotice(null);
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

  const isDirty = content !== loadedContent;

  // Replacing the editor's text (template, AI draft, reset) is the same state as a fresh paste:
  // new text, nothing validated yet. The dependency graph is cleared too — the last report
  // describes a schema no longer in the editor.
  function replaceContent(text) {
    setContent(text);
    setLoadedContent(text);
    setReport(null);
    setErrors([]);
    setStatus("idle");
    onValidatedReport?.(null);
    onValidatedContent?.(null);
  }

  function loadTemplate(name) {
    const template = (templates ?? []).find((entry) => entry.name === name);
    if (!template || template.content === content) return;
    // ponytail: native confirm(). A custom modal buys nothing until there is more to say here.
    if (isDirty && !window.confirm("Discard the current schema and load this template?")) return;
    setTemplateName(template.name);
    setDraftNotice(null);
    replaceContent(template.content);
  }

  // "Reset changes" goes back to whatever was last loaded — the picked template, or the AI draft
  // as it arrived. Never a hard-coded default: the baseline is the text the user actually got.
  function resetChanges() {
    if (!isDirty) return;
    if (!window.confirm("Discard your changes and reload the schema you started from?")) return;
    setContent(loadedContent);
    setReport(null);
    setErrors([]);
    setStatus("idle");
    onValidatedReport?.(null);
    onValidatedContent?.(null);
  }

  // The drafting run always hands its final schema over, valid or not: an exhausted attempt
  // budget is a normal outcome for a small local model, and the draft is still the best starting
  // point available. When it did not validate, the backend's own errors are pushed straight into
  // the result panel below, so the existing quick-fixes apply to exactly what the model couldn't
  // resolve — no second error display.
  function handleDrafted({ schema, valid, errors: draftErrors }) {
    setTemplateName("");
    replaceContent(schema);
    if (valid) {
      setDraftNotice({
        tone: "success",
        text: "AI-drafted from your description — review before running.",
      });
      return;
    }
    const count = draftErrors.length;
    setDraftNotice({
      tone: "warning",
      text: `Draft generated, ${count} issue${count === 1 ? "" : "s"} remain — fix them below.`,
    });
    setErrors(draftErrors);
    setStatus("error");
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
            Start from a template or a description, then edit it into your own.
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

      {/* Two ways to get a starting schema, grouped: pick one that exists, or describe one. */}
      <div className="flex flex-col gap-2">
        <TemplatePicker
          templates={templates}
          templateName={templateName}
          error={templatesError}
          onPick={loadTemplate}
        />
        <SchemaInit
          onDrafted={handleDrafted}
          confirmReplace={() =>
            !isDirty ||
            window.confirm("Generating replaces the schema in the editor. Discard your changes?")
          }
        />
      </div>

      {draftNotice && <DraftNotice notice={draftNotice} />}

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
          onResetTemplate={resetChanges}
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
//
// `templates` is null while GET /schema/templates is in flight (skeleton) and stays null if it
// fails (notice, no picker) — in which case the editor is still fully usable: write a schema by
// hand, or draft one from a description.
function TemplatePicker({ templates, templateName, error, onPick }) {
  if (error) {
    return (
      <p className="rounded-md border-l-[3px] border-warning bg-warning-muted px-2.5 py-1.5 text-caption text-ink-secondary">
        {error} Write a schema by hand, or generate one from a description below.
      </p>
    );
  }

  if (templates === null) {
    return (
      <div className="flex items-center gap-2" aria-hidden="true">
        <div className="h-4 w-16 rounded bg-surface-raised" />
        <div className="h-7 flex-1 rounded-md bg-surface-raised" />
      </div>
    );
  }

  return (
    <div className="flex flex-wrap items-center gap-2">
      <label htmlFor="schema-template" className="text-caption text-ink-secondary">
        Template
      </label>
      <select
        id="schema-template"
        value={templateName}
        onChange={(event) => onPick(event.target.value)}
        className="min-w-0 flex-1 rounded-md border border-line bg-surface px-2.5 py-1 text-caption text-ink-primary transition hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
      >
        {/* Only present once the editor holds something that is not a template (an AI draft). */}
        {templateName === "" && (
          <option value="" disabled>
            Custom schema — pick a template to replace it
          </option>
        )}
        {templates.map((template) => (
          <option key={template.name} value={template.name}>
            {template.name}.yaml — {template.description}
          </option>
        ))}
      </select>
    </div>
  );
}

// Where the schema in the editor came from, when it came from the model. Not an alarm: an
// exhausted attempt budget is a normal outcome, so it reads as a warning-toned note, and the
// errors themselves live in the result panel where the quick-fixes are.
function DraftNotice({ notice }) {
  const tone =
    notice.tone === "success"
      ? "border-success bg-success-muted text-success"
      : "border-warning bg-warning-muted text-warning";
  return (
    <p
      role="status"
      className={`rounded-md border-l-[3px] px-3 py-2 text-caption font-medium ${tone}`}
    >
      {notice.text}
    </p>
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
