import { useEffect, useMemo, useRef, useState } from "react";

// Row-level review of the current run. Its source of truth is entirely the SSE stream the
// progress view already consumes: `row_curated` events (accepted and rejected) are
// accumulated in the parent's memory and handed down as `rows`. There is no backend
// persistence of row-level detail — this view is scoped to the run while its tab stays open
// and is empty again after a reload, which the header states plainly rather than apologising
// for. This panel supersedes the old collapsed "rejected rows" activity feed.

// Beyond this many characters a cell value is truncated with click-to-expand, so a long
// llm-generated field can't blow up the row height until the user asks to see it.
const MAX_CELL_CHARS = 140;

const STATUS_FILTERS = [
  ["all", "All"],
  ["accepted", "Accepted"],
  ["rejected", "Rejected"],
];

// The three curation checks that can reject a row. Only meaningful (and only rendered) when
// the status filter is narrowed to rejected rows.
const CHECK_FILTERS = [
  ["all", "All checks"],
  ["validation", "validation"],
  ["dedup", "dedup"],
  ["consistency", "consistency"],
];

const ROW_STATUS_STYLE = {
  accepted: { label: "accepted", cls: "border-success bg-success-muted text-success" },
  rejected: { label: "rejected", cls: "border-error bg-error-muted text-error" },
};

/**
 * @param {Object} props
 * @param {Array<Object>} props.rows  Accumulated curated rows, newest first. Each is either
 *   `{ seq, entity, rowId, accepted: true, row }` or
 *   `{ seq, entity, rowId, accepted: false, field, check, reason }`.
 * @param {number} props.totalSeen  Count of every `row_curated` event seen, including any the
 *   cap has since dropped — the M in "latest N of M".
 * @param {number} props.cap  The in-memory cap the parent enforces on `rows` (for copy only).
 */
export default function DatasetReview({ rows, totalSeen, cap }) {
  const [open, setOpen] = useState(false);
  const [statusFilter, setStatusFilter] = useState("all");
  const [entityFilter, setEntityFilter] = useState("all");
  const [checkFilter, setCheckFilter] = useState("all");

  const hasRows = totalSeen > 0;

  // Default OPEN once the run has produced at least one curated row — this panel is a primary
  // feature, not the collapsed-by-default debugging aid it replaced. Auto-open only once, so a
  // deliberate collapse by the user isn't undone by the next arriving row.
  const autoOpenedRef = useRef(false);
  useEffect(() => {
    if (hasRows && !autoOpenedRef.current) {
      autoOpenedRef.current = true;
      setOpen(true);
    }
  }, [hasRows]);

  // Entity dropdown is populated from what has actually arrived, not the full schema — rows
  // stream in over time, so the distinct set grows as generation proceeds.
  const entities = useMemo(() => {
    const seen = new Set();
    for (const r of rows) seen.add(r.entity);
    return Array.from(seen).sort();
  }, [rows]);

  const filtered = useMemo(() => {
    return rows.filter((r) => {
      if (entityFilter !== "all" && r.entity !== entityFilter) return false;
      if (statusFilter === "accepted" && !r.accepted) return false;
      if (statusFilter === "rejected") {
        if (r.accepted) return false;
        if (checkFilter !== "all" && r.check !== checkFilter) return false;
      }
      return true;
    });
  }, [rows, entityFilter, statusFilter, checkFilter]);

  const capped = totalSeen > rows.length;
  const filtersActive = entityFilter !== "all" || statusFilter !== "all";

  return (
    <div className="rounded-lg border border-line bg-surface">
      <div className="flex items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex min-w-0 flex-col">
          <div className="flex items-center gap-2">
            {hasRows && (
              <button
                type="button"
                onClick={() => setOpen((v) => !v)}
                aria-expanded={open}
                className="font-mono text-caption text-ink-tertiary hover:text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
                aria-label={open ? "Collapse curated rows" : "Expand curated rows"}
              >
                {open ? "-" : "+"}
              </button>
            )}
            <h3 className="text-heading font-semibold text-ink-primary">Curated rows</h3>
          </div>
          {/* Factual note, not a disclaimer — the panel is live-only by design. */}
          <p className="text-caption text-ink-secondary">
            Live only — resets if you leave this run&rsquo;s view.
          </p>
        </div>
        <span className="shrink-0 text-right font-mono tabular-nums text-caption text-ink-tertiary">
          {capped ? `latest ${rows.length} / ${totalSeen}` : `${totalSeen} curated`}
        </span>
      </div>

      {!hasRows ? (
        <div className="border-t border-line px-4 py-3">
          <p className="text-caption text-ink-tertiary">
            No rows curated yet. Accepted and rejected rows appear here as curation runs.
          </p>
        </div>
      ) : (
        open && (
          <div className="border-t border-line">
            <Filters
              entities={entities}
              entityFilter={entityFilter}
              onEntity={setEntityFilter}
              statusFilter={statusFilter}
              onStatus={setStatusFilter}
              checkFilter={checkFilter}
              onCheck={setCheckFilter}
            />
            {capped && (
              <p className="px-4 pb-1 text-caption text-ink-tertiary">
                Showing the latest {rows.length} of {totalSeen} rows curated (cap {cap}); older
                rows were dropped.
              </p>
            )}
            {filtered.length === 0 ? (
              <p className="px-4 py-3 text-caption text-ink-tertiary">
                No curated rows match the current filters.
              </p>
            ) : (
              <>
                {filtersActive && (
                  <p className="px-4 pb-1 text-caption text-ink-tertiary">
                    {filtered.length} of {rows.length} shown.
                  </p>
                )}
                {/* ponytail: the ~2000-row cap keeps this small enough that a plain table is
                    fine. If the cap is ever raised well beyond that, add row virtualisation
                    (e.g. @tanstack/react-virtual) around this <tbody>. */}
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left">
                    <thead>
                      <tr className="border-b border-line text-caption uppercase tracking-wide text-ink-tertiary">
                        <th className="px-4 py-2 font-semibold">Entity</th>
                        <th className="px-4 py-2 font-semibold">Row</th>
                        <th className="px-4 py-2 font-semibold">Status</th>
                        <th className="px-4 py-2 font-semibold">Details</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filtered.map((r) => (
                        <ReviewRow key={r.seq} row={r} />
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        )
      )}
    </div>
  );
}

function Filters({
  entities,
  entityFilter,
  onEntity,
  statusFilter,
  onStatus,
  checkFilter,
  onCheck,
}) {
  return (
    <div className="flex flex-wrap items-end gap-4 px-4 py-3">
      <label className="flex flex-col gap-1">
        <span className="text-caption text-ink-secondary">Entity</span>
        <select
          value={entityFilter}
          onChange={(e) => onEntity(e.target.value)}
          className={controlClass}
        >
          <option value="all">All entities</option>
          {entities.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
        </select>
      </label>

      <div className="flex flex-col gap-1">
        <span id="review-status-label" className="text-caption text-ink-secondary">
          Status
        </span>
        <div
          role="radiogroup"
          aria-labelledby="review-status-label"
          className="inline-flex w-fit overflow-hidden rounded-md border border-line"
        >
          {STATUS_FILTERS.map(([value, label]) => {
            const selected = statusFilter === value;
            return (
              <button
                key={value}
                type="button"
                role="radio"
                aria-checked={selected}
                onClick={() => onStatus(value)}
                className={[
                  "border-l border-line px-3 py-1.5 text-body first:border-l-0",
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

      {/* Check filter is only meaningful for rejected rows, so it is only rendered there. */}
      {statusFilter === "rejected" && (
        <label className="flex flex-col gap-1">
          <span className="text-caption text-ink-secondary">Check</span>
          <select
            value={checkFilter}
            onChange={(e) => onCheck(e.target.value)}
            className={controlClass}
          >
            {CHECK_FILTERS.map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>
      )}
    </div>
  );
}

function ReviewRow({ row }) {
  const style = ROW_STATUS_STYLE[row.accepted ? "accepted" : "rejected"];
  return (
    <tr
      className={`border-b border-line align-top ${row.accepted ? "" : "bg-error-muted"}`}
    >
      <td className="px-4 py-2">
        <span className="rounded bg-surface-inset px-1.5 py-0.5 font-mono text-caption text-ink-primary">
          {row.entity}
        </span>
      </td>
      <td className="px-4 py-2 font-mono text-caption text-ink-secondary">{row.rowId}</td>
      <td className="px-4 py-2">
        <span
          className={`inline-flex items-center rounded border px-1.5 py-0.5 text-caption font-medium ${style.cls}`}
        >
          {style.label}
        </span>
      </td>
      <td className="px-4 py-2">
        {row.accepted ? <AcceptedDetail row={row.row} /> : <RejectedDetail row={row} />}
      </td>
    </tr>
  );
}

function AcceptedDetail({ row }) {
  const entries = row && typeof row === "object" ? Object.entries(row) : [];
  if (entries.length === 0) {
    return <span className="text-caption text-ink-tertiary">No fields.</span>;
  }
  return (
    <dl className="flex flex-col gap-1">
      {entries.map(([field, value]) => (
        <div key={field} className="flex flex-wrap items-baseline gap-x-2">
          <dt className="font-mono text-caption text-ink-secondary">{field}</dt>
          <dd className="min-w-0 text-body text-ink-primary">
            <ExpandableValue text={formatValue(value)} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

function RejectedDetail({ row }) {
  return (
    <div className="flex flex-col gap-1">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-caption">
        {row.field && <span className="text-ink-secondary">.{row.field}</span>}
        {row.check && (
          <span className="rounded bg-surface-raised px-1.5 py-0.5 text-ink-secondary">
            {row.check}
          </span>
        )}
      </div>
      {row.reason && (
        <div className="text-body text-ink-primary">
          <ExpandableValue text={row.reason} />
        </div>
      )}
    </div>
  );
}

/** Truncate a long value in the cell, with a click to expand it inline (no modal). */
function ExpandableValue({ text }) {
  const [expanded, setExpanded] = useState(false);
  const str = String(text ?? "");
  const isLong = str.length > MAX_CELL_CHARS;

  if (!isLong) {
    return <span className="whitespace-pre-wrap break-words">{str}</span>;
  }

  return (
    <button
      type="button"
      onClick={() => setExpanded((v) => !v)}
      aria-expanded={expanded}
      className="text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
    >
      <span className="whitespace-pre-wrap break-words">
        {expanded ? str : `${str.slice(0, MAX_CELL_CHARS)}…`}
      </span>{" "}
      <span className="font-mono text-caption text-accent-light">{expanded ? "less" : "more"}</span>
    </button>
  );
}

function formatValue(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

const controlClass =
  "rounded-md border border-line bg-surface-inset px-2.5 py-1.5 text-body text-ink-primary " +
  "focus:outline focus:outline-2 focus:outline-offset-0 focus:outline-line-focus";
