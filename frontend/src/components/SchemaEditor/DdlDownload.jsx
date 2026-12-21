import { useState } from "react";

import { getSchemaDdl } from "../../api/client.js";

const DIALECTS = [
  ["sqlite", "SQLite"],
  ["postgresql", "PostgreSQL"],
];

/**
 * Downloads the CREATE TABLE statements of the schema in the editor, as the backend writes them.
 * Nothing is generated and no run starts.
 *
 * @param {Object} props
 * @param {string} props.content  The schema text as it is in the editor now.
 * @param {(errors: import("../../api/client.js").SchemaError[]) => void} props.onInvalid
 *   Receives the problems of an invalid schema, for the editor's own result panel.
 */
export default function DdlDownload({ content, onInvalid }) {
  const [dialect, setDialect] = useState("sqlite");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(null);

  async function download() {
    setBusy(true);
    setMessage(null);
    try {
      const result = await getSchemaDdl(content, dialect);
      if (result.ok) saveAs(result.sql, `schema.${dialect}.sql`);
      else if (result.message) setMessage(result.message);
      else onInvalid(result.errors);
    } catch (err) {
      setMessage(`Could not reach the server: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-end gap-2">
        <label htmlFor="ddl-dialect" className="text-caption text-ink-secondary">
          SQL dialect
        </label>
        <select
          id="ddl-dialect"
          value={dialect}
          onChange={(event) => {
            setDialect(event.target.value);
            setMessage(null);
          }}
          className="rounded-md border border-line bg-surface-inset px-3 py-2 text-caption text-ink-primary transition hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
        >
          {DIALECTS.map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={download}
          disabled={busy || content.trim() === ""}
          title="The CREATE TABLE statements of this schema, with its keys"
          className="rounded-md border border-line bg-accent-muted px-3 py-2 text-caption font-medium text-accent-light transition hover:border-line-strong focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
        >
          Download DDL
        </button>
      </div>
      {message && (
        <p
          role="alert"
          className="border-l-[3px] border-error bg-error-muted px-2.5 py-1.5 text-caption text-ink-primary"
        >
          {message}
        </p>
      )}
    </div>
  );
}

// The endpoint takes the schema in a POST body, so there is no URL a plain link could point at.
function saveAs(text, filename) {
  const url = URL.createObjectURL(new Blob([text], { type: "application/sql" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}
