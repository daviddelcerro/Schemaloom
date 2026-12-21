import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, act } from "@testing-library/react";

import RunProgress from "./RunProgress.jsx";
import { getRun, cancelRun, subscribeToRunEvents, listRunFiles } from "../../api/client.js";

vi.mock("../../api/client.js", () => ({
  getRun: vi.fn(),
  cancelRun: vi.fn(),
  subscribeToRunEvents: vi.fn(),
  // Default: an empty completed listing; individual tests override per case.
  listRunFiles: vi.fn(() => Promise.resolve({ run_status: "completed", files: [] })),
  runFileUrl: vi.fn((id, filename) => `http://api/runs/${id}/files/${filename}`),
}));

const ENTITY_ORDER = ["person", "email_message"];

const RUNNING_RUN = {
  id: "run-1",
  status: "running",
  config: { rows: { person: 15, email_message: 100 } },
  summary: null,
  error: null,
};

// Capture the SSE handler so tests can drive events synchronously.
function wireStream() {
  let handler;
  const unsub = vi.fn();
  subscribeToRunEvents.mockImplementation((_id, onEvent) => {
    handler = onEvent;
    return unsub;
  });
  return {
    emit: (event) => act(() => handler(event)),
    unsub,
    hasHandler: () => Boolean(handler),
  };
}

describe("RunProgress", () => {
  beforeEach(() => vi.clearAllMocks());

  it("hydrates via getRun first, then subscribes to the stream", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);

    await waitFor(() => expect(getRun).toHaveBeenCalledWith("run-1"));
    await waitFor(() => expect(subscribeToRunEvents).toHaveBeenCalledTimes(1));
    // Requested counts seeded from the run config before any batch event.
    expect(screen.getByText("gen 0 · cur 0 / 15")).toBeInTheDocument();
  });

  it("updates a per-entity bar from batch_progress", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({
      event_type: "batch_progress",
      payload: { entity: "person", rows_processed: 10, rows_requested: 15, accepted: 8, discarded: 2 },
    });

    expect(screen.getByText("gen 10 · cur 10 / 15")).toBeInTheDocument();
    expect(screen.getByText("+8")).toBeInTheDocument();
    expect(screen.getByText("-2")).toBeInTheDocument();
  });

  it("warns when curation runs without embeddings, live and from a finished run", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    const { unmount } = render(
      <RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />,
    );
    await waitFor(() => expect(stream.hasHandler()).toBe(true));
    expect(screen.queryByText(/degraded curation/i)).toBeNull();

    stream.emit({ event_type: "curation_degraded", payload: { similarity_method: "lexical" } });
    expect(screen.getByText(/degraded curation/i)).toBeInTheDocument();
    unmount();

    getRun.mockResolvedValue({
      ...RUNNING_RUN,
      status: "completed",
      summary: { similarity_method: "lexical", rows_requested: {}, rows_delivered: {} },
    });
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    expect(await screen.findByText(/degraded curation/i)).toBeInTheDocument();
  });

  it("advances the bar per row during generation, then curation", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({ event_type: "row_generated", payload: { entity: "person", row_id: "a" } });
    stream.emit({ event_type: "row_generated", payload: { entity: "person", row_id: "b" } });
    expect(screen.getByText("gen 2 · cur 0 / 15")).toBeInTheDocument();

    // Curation advances even when a row is rejected (accepted: false).
    stream.emit({ event_type: "row_curated", payload: { entity: "person", row_id: "a", accepted: true } });
    stream.emit({
      event_type: "row_curated",
      payload: { entity: "person", row_id: "b", accepted: false, field: "x", check: "dedup", reason: "dup" },
    });
    expect(screen.getByText("gen 2 · cur 2 / 15")).toBeInTheDocument();
  });

  it("accumulates a rejected row into the review panel, which auto-opens", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    // Before any curated row: empty-state copy, not the table.
    expect(screen.getByText(/no rows curated yet/i)).toBeInTheDocument();

    stream.emit({
      event_type: "row_curated",
      payload: {
        entity: "email_message",
        row_id: "r1",
        accepted: false,
        field: "subject",
        check: "consistency",
        reason: "subject does not match sender",
      },
    });

    // The panel is a primary feature: it opens on the first curated row without a click.
    expect(screen.getByText(/does not match sender/i)).toBeInTheDocument();
    expect(screen.getByText("consistency")).toBeInTheDocument();
    expect(screen.getByText("rejected")).toBeInTheDocument();
  });

  it("shows the terminal summary on run_completed", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({
      event_type: "run_completed",
      payload: {
        run_id: "run-1",
        status: "completed",
        summary: {
          output_dir: "/out",
          rows_requested: { person: 15, email_message: 100 },
          rows_delivered: { person: 15, email_message: 92 },
          total_rows: 107,
          total_requested: 115,
          failure_count: 0,
          discard_count: 8,
          discards_by_check: { consistency: 8 },
          diversity: [
            { entity: "email_message", field: "subject", mean_similarity: 0.42, median_similarity: 0.4, count: 92, low_diversity: false },
          ],
          consistency_first_attempt_failure_rate: 0.12,
        },
        error: null,
      },
    });

    expect(screen.getByText(/run complete/i)).toBeInTheDocument();
    expect(screen.getByText("92/100")).toBeInTheDocument();
    expect(screen.getByText("short")).toBeInTheDocument(); // delivered < requested flagged
    expect(screen.getByText(/consistency:/i)).toBeInTheDocument();
  });

  it("hydrates a terminal run without opening a stream", async () => {
    getRun.mockResolvedValue({
      ...RUNNING_RUN,
      status: "completed",
      summary: {
        output_dir: "/out",
        rows_requested: { person: 15 },
        rows_delivered: { person: 15 },
        total_rows: 15,
        total_requested: 15,
        failure_count: 0,
        discard_count: 0,
        discards_by_check: {},
        diversity: [],
        consistency_first_attempt_failure_rate: null,
      },
    });
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(screen.getByText(/run complete/i)).toBeInTheDocument());
    expect(subscribeToRunEvents).not.toHaveBeenCalled();
  });

  it("lists output files once the run reaches a terminal status", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    listRunFiles.mockResolvedValue({
      run_status: "completed",
      files: [{ filename: "person.jsonl", entity: "person", size_bytes: 2048 }],
    });
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({
      event_type: "run_completed",
      payload: { run_id: "run-1", status: "completed", summary: null, error: null },
    });

    await waitFor(() => expect(listRunFiles).toHaveBeenCalledWith("run-1"));
    expect(await screen.findByText("person.jsonl")).toBeInTheDocument();
    expect(screen.getByText("2.0 KB")).toBeInTheDocument();
    const link = screen.getByRole("link", { name: /download/i });
    expect(link).toHaveAttribute("href", "http://api/runs/run-1/files/person.jsonl");
  });

  it("labels a mid-run listing as partial and refreshes on demand", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    listRunFiles.mockResolvedValue({
      run_status: "running",
      files: [{ filename: "person.jsonl", entity: "person", size_bytes: 512 }],
    });
    wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(getRun).toHaveBeenCalled());

    fireEvent.click(screen.getByRole("button", { name: /refresh/i }));
    await waitFor(() => expect(listRunFiles).toHaveBeenCalledWith("run-1"));
    expect(await screen.findByText(/partial — run still in progress/i)).toBeInTheDocument();
  });

  it("cancels via the API and disables the button immediately", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    cancelRun.mockResolvedValue({ run: { ...RUNNING_RUN, status: "cancelled" } });
    wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(getRun).toHaveBeenCalled());

    const button = screen.getByRole("button", { name: /cancel run/i });
    fireEvent.click(button);
    expect(screen.getByRole("button", { name: /cancelling/i })).toBeDisabled();
    await waitFor(() => expect(cancelRun).toHaveBeenCalledWith("run-1"));
  });

  it("lists implausible rows from the completed summary", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({
      event_type: "run_completed",
      payload: {
        run_id: "run-1",
        status: "completed",
        summary: {
          output_dir: "/out",
          rows_requested: { person: 2 },
          rows_delivered: { person: 2 },
          total_rows: 2,
          total_requested: 2,
          failure_count: 0,
          discard_count: 0,
          discards_by_check: {},
          diversity: [],
          plausibility: [
            {
              entity: "issues",
              rows: [4, 7],
              columns: ["status", "resolution_note"],
              reason: "an open issue cannot have a resolution note",
            },
          ],
        },
        error: null,
      },
    });

    expect(screen.getByText(/2 flagged, none discarded/i)).toBeInTheDocument();
    expect(screen.getByText("issues [#4, #7]")).toBeInTheDocument();
    expect(
      screen.getByText(/an open issue cannot have a resolution note/i),
    ).toBeInTheDocument();
  });

  it("shows phrases reused across rows even when similarity looks fine", async () => {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({
      event_type: "run_completed",
      payload: {
        run_id: "run-1",
        status: "completed",
        summary: {
          output_dir: "/out",
          rows_requested: { person: 8 },
          rows_delivered: { person: 8 },
          total_rows: 8,
          total_requested: 8,
          failure_count: 0,
          discard_count: 0,
          discards_by_check: {},
          diversity: [
            {
              entity: "incident_reports",
              field: "description",
              mean_similarity: 0.61,
              median_similarity: 0.6,
              count: 8,
              low_diversity: false,
              repeated_phrases: [{ phrase: "an unexpected hydraulic pressure warning", values: 6 }],
            },
          ],
        },
        error: null,
      },
    });

    // The batch is not "low diversity", which is exactly why the phrase must be shown.
    expect(screen.queryByText(/flagged low\s+diversity/i)).not.toBeInTheDocument();
    expect(screen.getByText("6/8")).toBeInTheDocument();
    expect(screen.getByText(/an unexpected hydraulic pressure warning/)).toBeInTheDocument();
    expect(screen.getByText(/1 field reuse a phrase across rows/i)).toBeInTheDocument();
  });

  async function completeWithDiversity(diversity) {
    getRun.mockResolvedValue(RUNNING_RUN);
    const stream = wireStream();
    render(<RunProgress runId="run-1" entityOrder={ENTITY_ORDER} onReset={vi.fn()} />);
    await waitFor(() => expect(stream.hasHandler()).toBe(true));

    stream.emit({
      event_type: "run_completed",
      payload: {
        run_id: "run-1",
        status: "completed",
        summary: {
          output_dir: "/out",
          rows_requested: { email: 12 },
          rows_delivered: { email: 12 },
          total_rows: 12,
          total_requested: 12,
          failure_count: 0,
          discard_count: 0,
          discards_by_check: {},
          diversity,
        },
        error: null,
      },
    });
  }

  const EMAIL_BODY = {
    entity: "email",
    field: "body",
    mean_similarity: 0.47,
    median_similarity: 0.48,
    count: 12,
    low_diversity: false,
    repeated_phrases: [],
  };

  it("shows an invented name that many rows share, with how many", async () => {
    await completeWithDiversity([
      { ...EMAIL_BODY, recurring_names: [{ name: "Meridian", values: 5 }] },
    ]);

    expect(await screen.findByText("5/12")).toBeInTheDocument();
    expect(screen.getByText("Meridian")).toBeInTheDocument();
    expect(screen.getByText(/1 field reuse an invented name across rows/i)).toBeInTheDocument();
  });

  it("shows nothing about names when none recurs", async () => {
    await completeWithDiversity([{ ...EMAIL_BODY, recurring_names: [] }]);

    await screen.findByText("email.body");
    expect(screen.queryByText(/invented name/i)).not.toBeInTheDocument();
  });
});
