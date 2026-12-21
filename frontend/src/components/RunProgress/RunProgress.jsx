import { useCallback, useEffect, useRef, useState } from "react";

import {
  getRun,
  cancelRun,
  subscribeToRunEvents,
  listRunFiles,
  runFileUrl,
} from "../../api/client.js";
import DatasetReview from "../DatasetReview/DatasetReview.jsx";

// Live run monitor. It hydrates from GET /runs/{id} first (poll-safe, so a terminal run
// reloaded from scratch still shows its outcome) and only then opens the SSE stream — a
// fresh subscription yields events from the subscribe point forward, so hydrating first is
// what stops us from missing state. There is no phase tracker: progress is strictly
// per-entity, driven by `batch_progress` events.

const TERMINAL = new Set(["completed", "failed", "cancelled"]);

// Cap the in-memory review list so a very large run doesn't grow the tab's memory unbounded.
// On overflow the oldest curated row is dropped; `curatedSeen` keeps the true total so the
// review panel can say "latest N of M" instead of silently losing older rows.
const MAX_CURATED_ROWS = 2000;

const STATUS_STYLE = {
  pending: { label: "Pending", cls: "border-line-strong bg-surface-raised text-ink-secondary" },
  running: { label: "Running", cls: "border-accent bg-accent-muted text-accent-light" },
  completed: { label: "Completed", cls: "border-success bg-success-muted text-success" },
  failed: { label: "Failed", cls: "border-error bg-error-muted text-error" },
  cancelled: { label: "Cancelled", cls: "border-warning bg-warning-muted text-warning" },
};

/**
 * @param {Object} props
 * @param {string} props.runId       The run to monitor.
 * @param {string[]} props.entityOrder  Entity names in topological order (from the report).
 * @param {() => void} props.onReset  Return to the configuration form to start another run.
 */
export default function RunProgress({ runId, entityOrder, onReset }) {
  const [status, setStatus] = useState("pending");
  const [progress, setProgress] = useState(() => initialProgress(entityOrder));
  // Accumulated curated rows (accepted + rejected) for the review panel, newest first, capped
  // at MAX_CURATED_ROWS. `curatedSeen` is the running total of every row_curated event, which
  // can exceed the capped list length.
  const [curatedRows, setCuratedRows] = useState([]);
  const [curatedSeen, setCuratedSeen] = useState(0);
  const [summary, setSummary] = useState(null);
  // Set when the server lacks the embeddings extra and curation runs on its lexical fallback.
  const [degraded, setDegraded] = useState(false);
  const [error, setError] = useState(null);
  const [loadError, setLoadError] = useState(null);
  const [cancelling, setCancelling] = useState(false);
  // Monotonic sequence stamped on each curated row so table rows keep a stable React key as
  // newer rows prepend (which preserves per-cell expand state on reorder).
  const curatedSeqRef = useRef(0);
  // `streamDropped` marks that the SSE connection died before the terminal event; we fall
  // back to a one-shot poll so the panel doesn't sit forever on stale state.
  const [streamDropped, setStreamDropped] = useState(false);

  // Output-files listing (downloads). Fetched on demand only — never interval-polled: the
  // SSE stream is the live channel; this is a secondary, manual/terminal view.
  const [files, setFiles] = useState(null); // null = not fetched yet; [] = fetched, empty
  const [filesStatus, setFilesStatus] = useState(null);
  const [filesLoading, setFilesLoading] = useState(false);
  const [filesError, setFilesError] = useState(null);

  // Latest status in a ref so the poll fallback reads the current value without re-binding.
  const statusRef = useRef(status);
  statusRef.current = status;

  const refreshFiles = useCallback(async () => {
    setFilesLoading(true);
    setFilesError(null);
    try {
      const data = await listRunFiles(runId);
      setFiles(data.files);
      setFilesStatus(data.run_status);
    } catch (err) {
      setFilesError(err.message || "Could not list output files.");
    } finally {
      setFilesLoading(false);
    }
  }, [runId]);

  // Fetch the file list exactly once when the run first reaches a terminal status, on top of
  // any manual refreshes the user triggered mid-run.
  const terminalFetchedRef = useRef(false);
  useEffect(() => {
    if (TERMINAL.has(status) && !terminalFetchedRef.current) {
      terminalFetchedRef.current = true;
      refreshFiles();
    }
  }, [status, refreshFiles]);

  useEffect(() => {
    let cancelledEffect = false;
    let unsubscribe;

    function applyRun(run) {
      setStatus(run.status);
      // Seed requested counts from the run's own config so bars have a denominator before
      // the first batch_progress arrives.
      const requested = run.config?.rows ?? {};
      setProgress((prev) => {
        const next = { ...prev };
        for (const name of Object.keys(next)) {
          if (requested[name] != null) {
            next[name] = { ...next[name], rows_requested: requested[name] };
          }
        }
        return next;
      });
      if (run.summary) setSummary(run.summary);
      if (run.error) setError(run.error);
    }

    function handleEvent(event) {
      const { event_type: type, payload } = event;
      if (type === "status_changed") {
        setStatus(payload.status);
      } else if (type === "row_generated") {
        // Per-row generation signal: advance the faint "generated" fill as rows are filled.
        setProgress((prev) => {
          const cur = prev[payload.entity] ?? emptyEntity();
          return { ...prev, [payload.entity]: { ...cur, generated: cur.generated + 1 } };
        });
      } else if (type === "batch_progress") {
        // Batch boundary: reconcile the running counts to the authoritative cumulative total
        // (rows_processed = rows that have been curated), and record the latest-batch tallies.
        setProgress((prev) => {
          const cur = prev[payload.entity] ?? emptyEntity();
          return {
            ...prev,
            [payload.entity]: {
              curated: payload.rows_processed,
              generated: Math.max(cur.generated, payload.rows_processed),
              rows_requested: payload.rows_requested,
              accepted: payload.accepted,
              discarded: payload.discarded,
            },
          };
        });
      } else if (type === "row_curated") {
        // Every curated row (accepted or rejected) advances the solid "curated" fill.
        setProgress((prev) => {
          const cur = prev[payload.entity] ?? emptyEntity();
          return { ...prev, [payload.entity]: { ...cur, curated: cur.curated + 1 } };
        });
        // Accumulate both accepted and rejected rows for the review panel.
        const seq = curatedSeqRef.current++;
        const record =
          payload.accepted === false
            ? {
                seq,
                entity: payload.entity,
                rowId: payload.row_id,
                accepted: false,
                field: payload.field,
                check: payload.check,
                reason: payload.reason,
              }
            : {
                seq,
                entity: payload.entity,
                rowId: payload.row_id,
                accepted: true,
                row: payload.row ?? {},
              };
        setCuratedRows((prev) => [record, ...prev].slice(0, MAX_CURATED_ROWS));
        setCuratedSeen((n) => n + 1);
      } else if (type === "curation_degraded") {
        setDegraded(true);
      } else if (type === "run_completed") {
        setStatus(payload.status);
        setSummary(payload.summary ?? null);
        setError(payload.error ?? null);
      }
    }

    (async () => {
      try {
        const run = await getRun(runId);
        if (cancelledEffect) return;
        applyRun(run);
        if (TERMINAL.has(run.status)) {
          return; // already finished — nothing to stream
        }
      } catch (err) {
        if (cancelledEffect) return;
        setLoadError(err.message || "Could not load the run.");
        return;
      }

      if (cancelledEffect) return;
      unsubscribe = subscribeToRunEvents(runId, handleEvent, async () => {
        // Stream dropped before the terminal event; reconcile once via polling.
        if (cancelledEffect || TERMINAL.has(statusRef.current)) return;
        setStreamDropped(true);
        try {
          const run = await getRun(runId);
          if (!cancelledEffect) applyRun(run);
        } catch {
          /* leave streamDropped set; the notice tells the user to reload */
        }
      });
    })();

    return () => {
      cancelledEffect = true;
      if (unsubscribe) unsubscribe();
    };
    // ponytail: `entityOrder` is a dependency so a schema re-validation mid-run re-hydrates
    // and re-subscribes. Harmless (getRun reconciles) but slightly wasteful; the parent
    // keys this component by run id, so in practice it only re-runs on a genuine identity
    // change. A ref-stabilised order would remove even that.
  }, [runId, entityOrder]);

  async function handleCancel() {
    setCancelling(true); // disable immediately, don't wait for an event
    try {
      const result = await cancelRun(runId);
      if (result.run?.status) setStatus(result.run.status);
    } catch (err) {
      setLoadError(err.message || "Could not cancel the run.");
      setCancelling(false);
    }
  }

  const isActive = status === "pending" || status === "running";
  const isTerminal = TERMINAL.has(status);
  const style = STATUS_STYLE[status] ?? STATUS_STYLE.pending;

  return (
    <section aria-label="Run progress" className="flex max-w-[720px] flex-col gap-4">
      <div className="flex items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <h2 className="text-heading font-semibold text-ink-primary">Generation</h2>
          <span
            role="status"
            className={`rounded border px-2 py-0.5 text-caption font-medium ${style.cls}`}
          >
            {style.label}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {isActive && (
            <button
              type="button"
              onClick={handleCancel}
              disabled={cancelling}
              className="rounded-md border border-line-strong px-3 py-1.5 text-body text-ink-secondary transition hover:border-error hover:text-error focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
            >
              {cancelling ? "Cancelling…" : "Cancel run"}
            </button>
          )}
          {isTerminal && (
            <button
              type="button"
              onClick={onReset}
              className="rounded-md border border-line-strong px-3 py-1.5 text-body text-ink-secondary transition hover:text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
            >
              New run
            </button>
          )}
        </div>
      </div>

      <p className="font-mono text-caption text-ink-tertiary">run {runId}</p>

      {loadError && (
        <div
          role="alert"
          className="rounded-md border-l-[3px] border-error bg-error-muted px-3 py-2 text-body text-ink-primary"
        >
          {loadError}
        </div>
      )}

      {streamDropped && !isTerminal && (
        <div className="rounded-md border-l-[3px] border-warning bg-warning-muted px-3 py-2 text-caption text-ink-secondary">
          Live updates dropped. Showing the last polled state; reload to resume streaming.
        </div>
      )}

      {(degraded || summary?.similarity_method === "lexical") && (
        <div
          role="note"
          className="rounded-md border-l-[3px] border-warning bg-warning-muted px-3 py-2 text-caption text-ink-secondary"
        >
          Degraded curation: the server has no embedding model, so duplicates and diversity are
          judged by wording, not meaning. Paraphrases go unnoticed. Install the{" "}
          <span className="font-mono">embeddings</span> extra on the server to fix it.
        </div>
      )}

      <div className="rounded-lg border border-line bg-surface p-4">
        <ul className="flex flex-col gap-3">
          {entityOrder.map((name, index) => (
            <EntityProgressRow key={name} index={index} name={name} data={progress[name]} />
          ))}
        </ul>
      </div>

      <DatasetReview rows={curatedRows} totalSeen={curatedSeen} cap={MAX_CURATED_ROWS} />

      <DownloadsPanel
        runId={runId}
        files={files}
        runStatus={filesStatus}
        loading={filesLoading}
        error={filesError}
        onRefresh={refreshFiles}
      />

      {isTerminal && (
        <TerminalSummary
          status={status}
          summary={summary}
          error={error}
          entityOrder={entityOrder}
        />
      )}
    </section>
  );
}

function EntityProgressRow({ index, name, data }) {
  const requested = data?.rows_requested ?? 0;
  const generated = data?.generated ?? 0;
  const curated = data?.curated ?? 0;
  const accepted = data?.accepted ?? 0;
  const discarded = data?.discarded ?? 0;
  const pctOf = (n) => (requested > 0 ? Math.min(100, Math.round((n / requested) * 100)) : 0);
  const genPct = pctOf(generated);
  const curPct = pctOf(curated);

  return (
    <li>
      <div className="mb-1 flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <span aria-hidden="true" className="font-mono text-caption text-ink-tertiary">
            {String(index + 1).padStart(2, "0")}
          </span>
          <span className="truncate font-mono text-code text-ink-primary">{name}</span>
        </div>
        <div className="flex shrink-0 items-center gap-3 text-caption">
          {(accepted > 0 || discarded > 0) && (
            <span className="font-mono">
              <span className="text-success">+{accepted}</span>{" "}
              <span className="text-error">-{discarded}</span>
            </span>
          )}
          {/* Text cue for both phases so progress is never conveyed by colour alone. */}
          <span className="font-mono tabular-nums text-ink-secondary">
            gen {generated} · cur {curated} / {requested}
          </span>
        </div>
      </div>
      <div
        className="relative h-1.5 w-full overflow-hidden rounded-full bg-surface-inset"
        role="progressbar"
        aria-valuenow={curPct}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label={`${name}: generated ${generated}, curated ${curated} of ${requested}`}
      >
        {/* Faint fill: rows generated. Solid fill on top: rows curated. */}
        <div
          className="absolute inset-y-0 left-0 rounded-full bg-accent-muted transition-[width] duration-300"
          style={{ width: `${genPct}%` }}
        />
        <div
          className="absolute inset-y-0 left-0 rounded-full bg-accent transition-[width] duration-300"
          style={{ width: `${curPct}%` }}
        />
      </div>
    </li>
  );
}

function TerminalSummary({ status, summary, error, entityOrder }) {
  const cancelled = status === "cancelled";

  if (status === "failed") {
    return (
      <div className="rounded-lg border border-line bg-surface p-4">
        <h3 className="text-heading font-semibold text-error">Run failed</h3>
        <p className="mt-1 text-body text-ink-secondary">
          {error || "The run failed before producing a summary."}
        </p>
        {summary && <SummaryBody summary={summary} entityOrder={entityOrder} cancelled={false} />}
      </div>
    );
  }

  if (!summary) {
    return (
      <div className="rounded-lg border border-line bg-surface p-4">
        <p className="text-body text-ink-secondary">
          {cancelled
            ? "Run cancelled before any rows were generated."
            : "Run finished without a summary."}
        </p>
      </div>
    );
  }

  return (
    <div className="rounded-lg border border-line bg-surface p-4">
      <h3 className="text-heading font-semibold text-ink-primary">
        {cancelled ? "Cancelled — partial results" : "Run complete"}
      </h3>
      {cancelled && (
        <p className="mt-1 text-caption text-warning">
          These are partial counts from a cancelled run, not a generation shortfall.
        </p>
      )}
      <SummaryBody summary={summary} entityOrder={entityOrder} cancelled={cancelled} />
    </div>
  );
}

function SummaryBody({ summary, entityOrder, cancelled }) {
  const requested = summary.rows_requested ?? {};
  const delivered = summary.rows_delivered ?? {};
  const names =
    entityOrder && entityOrder.length > 0
      ? entityOrder
      : Array.from(new Set([...Object.keys(requested), ...Object.keys(delivered)]));
  const discards = summary.discards_by_check ?? {};
  const discardEntries = Object.entries(discards).filter(([, n]) => n > 0);
  const diversity = summary.diversity ?? [];
  const lowDiversity = diversity.filter((d) => d.low_diversity);
  const repeatedPhraseFields = diversity.filter((d) => d.repeated_phrases?.length > 0);
  const recurringNameFields = diversity.filter((d) => d.recurring_names?.length > 0);
  const plausibility = summary.plausibility ?? [];
  // One finding can cover several rows, and a row can appear in several findings.
  const flaggedRowCount = new Set(
    plausibility.flatMap((f) => (f.rows ?? []).map((r) => `${f.entity}#${r}`)),
  ).size;
  const firstAttemptRate = summary.consistency_first_attempt_failure_rate;

  return (
    <div className="mt-3 flex flex-col gap-4">
      <div>
        <h4 className="mb-1.5 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
          Delivered / requested
        </h4>
        <ul className="flex flex-col gap-1">
          {names.map((name) => {
            const req = requested[name] ?? 0;
            const del = delivered[name] ?? 0;
            const short = del < req;
            return (
              <li key={name} className="flex items-center justify-between gap-3 text-body">
                <span className="truncate font-mono text-code text-ink-primary">{name}</span>
                <span className="flex items-center gap-2 font-mono tabular-nums">
                  <span className={short ? "text-warning" : "text-ink-secondary"}>
                    {del}/{req}
                  </span>
                  {short && !cancelled && (
                    <span className="text-caption text-warning">short</span>
                  )}
                </span>
              </li>
            );
          })}
        </ul>
        {summary.failure_count > 0 && (
          <p className="mt-1.5 text-caption text-warning">
            {summary.failure_count} row{summary.failure_count === 1 ? "" : "s"} exhausted retries
            and were dropped.
          </p>
        )}
      </div>

      <div>
        <h4 className="mb-1.5 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
          Discards by check
        </h4>
        {discardEntries.length === 0 ? (
          <p className="text-caption text-ink-tertiary">
            No rows discarded ({summary.discard_count ?? 0} total).
          </p>
        ) : (
          <ul className="flex flex-wrap gap-2">
            {discardEntries.map(([check, n]) => (
              <li
                key={check}
                className="rounded border border-line bg-surface-inset px-2 py-1 font-mono text-caption text-ink-secondary"
              >
                {check}: <span className="text-ink-primary">{n}</span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {plausibility.length > 0 && (
        <div>
          <h4 className="mb-1.5 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
            Implausible rows ({flaggedRowCount} flagged, none discarded)
          </h4>
          <ul className="flex flex-col gap-1.5">
            {plausibility.map((finding, i) => (
              <li
                key={`${finding.entity}-${i}`}
                className="border-l-[3px] border-warning pl-2 text-body text-ink-secondary"
              >
                <span className="font-mono text-code text-ink-primary">
                  {finding.entity} [{finding.rows.map((r) => `#${r}`).join(", ")}]
                </span>
                {finding.columns?.length > 0 && (
                  <span className="ml-1.5 font-mono text-caption text-ink-tertiary">
                    {finding.columns.join(", ")}
                  </span>
                )}
                <span className="mt-0.5 block">{finding.reason}</span>
              </li>
            ))}
          </ul>
          <p className="mt-1.5 text-caption text-ink-tertiary">
            Field combinations the model judged impossible. Fix them in the schema — the rows
            were exported as generated.
          </p>
        </div>
      )}

      {diversity.length > 0 && (
        <div>
          <h4 className="mb-1.5 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
            Diversity (mean similarity)
          </h4>
          <ul className="flex flex-col gap-1">
            {diversity.map((d, i) => (
              <li key={`${d.entity}.${d.field}-${i}`} className="text-body">
                <div className="flex items-center justify-between gap-3">
                  <span className="truncate font-mono text-code text-ink-primary">
                    {d.entity}.{d.field}
                  </span>
                  <span className="flex items-center gap-2 font-mono tabular-nums text-ink-secondary">
                    {formatSimilarity(d.mean_similarity)}
                    {d.low_diversity && (
                      <span className="text-caption text-warning">low diversity</span>
                    )}
                  </span>
                </div>
                {d.repeated_phrases?.length > 0 && (
                  <ul className="mt-1 flex flex-col gap-0.5 border-l-2 border-warning pl-2">
                    {d.repeated_phrases.map((p) => (
                      <li key={p.phrase} className="text-caption text-ink-secondary">
                        <span className="font-mono tabular-nums text-warning">
                          {p.values}/{d.count}
                        </span>{" "}
                        <span className="font-mono text-code text-ink-primary">
                          “{p.phrase}”
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
                {d.recurring_names?.length > 0 && (
                  <ul className="mt-1 flex flex-col gap-0.5 border-l-2 border-warning pl-2">
                    {d.recurring_names.map((n) => (
                      <li key={n.name} className="text-caption text-ink-secondary">
                        <span className="font-mono tabular-nums text-warning">
                          {n.values}/{d.count}
                        </span>{" "}
                        <span className="font-mono text-code text-ink-primary">{n.name}</span>{" "}
                        invented name
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            ))}
          </ul>
          {recurringNameFields.length > 0 && (
            <p className="mt-1.5 text-caption text-warning">
              {recurringNameFields.length} field
              {recurringNameFields.length === 1 ? "" : "s"} reuse an invented name across rows —
              the model was told to avoid names already used, and still repeats some.
            </p>
          )}
          {repeatedPhraseFields.length > 0 && (
            <p className="mt-1.5 text-caption text-warning">
              {repeatedPhraseFields.length} field
              {repeatedPhraseFields.length === 1 ? "" : "s"} reuse a phrase across rows —
              similarity alone does not catch this.
            </p>
          )}
          {lowDiversity.length > 0 && (
            <p className="mt-1.5 text-caption text-warning">
              {lowDiversity.length} field{lowDiversity.length === 1 ? "" : "s"} flagged low
              diversity — consider a higher-variance prompt or more rows.
            </p>
          )}
        </div>
      )}

      {firstAttemptRate != null && (
        <p className="text-caption text-ink-secondary">
          Consistency first-attempt failure rate:{" "}
          <span className="font-mono text-ink-primary">
            {(firstAttemptRate * 100).toFixed(1)}%
          </span>
        </p>
      )}

      {summary.output_dir && (
        <p className="text-caption text-ink-tertiary">
          Output: <span className="font-mono text-ink-secondary">{summary.output_dir}</span>
        </p>
      )}
    </div>
  );
}

function formatSimilarity(value) {
  return typeof value === "number" ? value.toFixed(3) : "—";
}

function DownloadsPanel({ runId, files, runStatus, loading, error, onRefresh }) {
  const partial = runStatus != null && runStatus !== "completed";
  return (
    <div className="rounded-lg border border-line bg-surface">
      <div className="flex items-center justify-between gap-3 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <span className="text-body text-ink-secondary">Output files</span>
          {partial && (
            <span className="text-caption text-ink-secondary">partial — run still in progress</span>
          )}
        </div>
        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="rounded-md border border-line-strong px-2.5 py-1 text-caption text-ink-secondary transition hover:text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus disabled:cursor-not-allowed disabled:opacity-50"
        >
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </div>
      <div className="border-t border-line px-4 py-3">
        {error ? (
          <p role="alert" className="border-l-[3px] border-error pl-2 text-caption text-error">
            {error}
          </p>
        ) : files === null ? (
          <p className="text-caption text-ink-tertiary">Refresh to list output files.</p>
        ) : files.length === 0 ? (
          <p className="text-caption text-ink-tertiary">No files written yet.</p>
        ) : (
          <ul className="flex flex-col gap-1.5">
            {files.map((file) => (
              <DownloadRow key={file.filename} runId={runId} file={file} />
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function DownloadRow({ runId, file }) {
  const [rowError, setRowError] = useState(null);
  const href = runFileUrl(runId, file.filename);

  async function handleClick(event) {
    // Real anchor for right-click / middle-click; on a normal click we first probe so a
    // (near-impossible) 404 surfaces on this row instead of navigating to an error page.
    event.preventDefault();
    setRowError(null);
    try {
      const res = await fetch(href, { method: "HEAD" });
      if (!res.ok) {
        setRowError(res.status === 404 ? "File no longer available." : `Download failed (${res.status}).`);
        return;
      }
      const anchor = document.createElement("a");
      anchor.href = href;
      anchor.download = file.filename;
      document.body.appendChild(anchor);
      anchor.click();
      anchor.remove();
    } catch {
      setRowError("Download failed.");
    }
  }

  return (
    <li className="flex flex-col gap-1">
      <div className="flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-3">
          <span className="truncate font-mono text-code text-ink-primary">{file.filename}</span>
          <span className="shrink-0 font-mono text-caption text-ink-tertiary">{file.entity}</span>
        </div>
        <div className="flex shrink-0 items-center gap-3">
          <span className="font-mono tabular-nums text-caption text-ink-secondary">
            {formatBytes(file.size_bytes)}
          </span>
          <a
            href={href}
            download={file.filename}
            onClick={handleClick}
            className="rounded border border-line-strong px-2 py-0.5 text-caption text-ink-secondary transition hover:text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
          >
            Download
          </a>
        </div>
      </div>
      {rowError && (
        <p role="alert" className="border-l-[3px] border-error pl-2 text-caption text-error">
          {rowError}
        </p>
      )}
    </li>
  );
}

function formatBytes(bytes) {
  if (typeof bytes !== "number" || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function emptyEntity() {
  return { generated: 0, curated: 0, rows_requested: 0, accepted: 0, discarded: 0 };
}

function initialProgress(entityOrder) {
  return Object.fromEntries(entityOrder.map((name) => [name, emptyEntity()]));
}
