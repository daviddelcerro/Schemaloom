import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";

import SchemaInit from "./SchemaInit.jsx";
import { createSchemaInit, subscribeToSchemaInitEvents } from "../../api/client.js";

vi.mock("../../api/client.js", () => ({
  createSchemaInit: vi.fn(),
  getSchemaInit: vi.fn(),
  subscribeToSchemaInitEvents: vi.fn(),
}));

const DRAFT = "name: tickets\nentities: {}\n";

/** Fill the description and press Generate; resolves to the subscribed stream's onEvent. */
async function generate(description = "support tickets with an LLM subject") {
  fireEvent.change(screen.getByLabelText(/^description$/i), { target: { value: description } });
  fireEvent.click(screen.getByRole("button", { name: /generate schema/i }));
  await waitFor(() => expect(subscribeToSchemaInitEvents).toHaveBeenCalledTimes(1));
  const onEvent = subscribeToSchemaInitEvents.mock.calls[0][1];
  // Feed the stream the way the backend would, inside act() so React flushes the update.
  return (event) => act(() => onEvent(event));
}

describe("SchemaInit", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    createSchemaInit.mockResolvedValue({ id: "init-1", status: "running" });
    subscribeToSchemaInitEvents.mockReturnValue(() => {});
  });

  it("disables Generate until a description is written", () => {
    render(<SchemaInit onDrafted={vi.fn()} />);
    expect(screen.getByRole("button", { name: /generate schema/i })).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/^description$/i), { target: { value: "orders" } });
    expect(screen.getByRole("button", { name: /generate schema/i })).toBeEnabled();
  });

  it("posts the description with the picked provider and model, and never a key", async () => {
    render(<SchemaInit onDrafted={vi.fn()} />);
    fireEvent.change(screen.getByLabelText(/provider/i), { target: { value: "gemini" } });
    await generate("orders and customers");

    const body = createSchemaInit.mock.calls[0][0];
    expect(body).toEqual({
      description: "orders and customers",
      provider: "gemini",
      // The model follows the provider default until the user edits it.
      model: "gemini-3.5-flash-lite",
    });
    expect(JSON.stringify(body)).not.toMatch(/key|token|secret/i);
  });

  it("builds a vertical retry history as attempts stream in", async () => {
    render(<SchemaInit onDrafted={vi.fn()} />);
    const emit = await generate();

    emit({ event_type: "attempt_started", payload: { attempt: 1, max_attempts: 3 } });
    expect(screen.getByText("Attempt 1/3")).toBeInTheDocument();
    expect(screen.getByText(/drafting…/i)).toBeInTheDocument();

    emit({
      event_type: "attempt_result",
      payload: { attempt: 1, valid: false, error_count: 3, errors: [] },
    });
    expect(screen.getByText("3 issues found")).toBeInTheDocument();

    // The second attempt is appended, not swapped in: the whole history stays visible.
    emit({ event_type: "attempt_started", payload: { attempt: 2, max_attempts: 3 } });
    emit({
      event_type: "attempt_result",
      payload: { attempt: 2, valid: true, error_count: 0, errors: [] },
    });
    expect(screen.getByText("valid")).toBeInTheDocument();
    expect(screen.getByText("3 issues found")).toBeInTheDocument();
    expect(screen.getByText("Attempt 1/3")).toBeInTheDocument();
    expect(screen.getByText("Attempt 2/3")).toBeInTheDocument();
  });

  it("hands the final draft up on init_completed, valid or not", async () => {
    const onDrafted = vi.fn();
    render(<SchemaInit onDrafted={onDrafted} />);
    const emit = await generate();

    const errors = [{ entity: "person", field: "age", key: "std", message: "std must be > 0" }];
    emit({
      event_type: "init_completed",
      payload: { status: "completed", valid: false, attempts_used: 3, schema: DRAFT, errors },
    });

    expect(onDrafted).toHaveBeenCalledWith({ schema: DRAFT, valid: false, errors });
  });

  it("surfaces a crashed run's error inline and hands nothing up", async () => {
    const onDrafted = vi.fn();
    render(<SchemaInit onDrafted={onDrafted} />);
    const emit = await generate();

    emit({
      event_type: "init_completed",
      payload: {
        status: "failed",
        valid: false,
        attempts_used: 1,
        schema: null,
        errors: [],
        error: "provider unreachable",
      },
    });

    expect(screen.getByRole("alert")).toHaveTextContent("provider unreachable");
    expect(onDrafted).not.toHaveBeenCalled();
  });

  it("shows an inline error when POST /schema/init itself fails", async () => {
    createSchemaInit.mockRejectedValue(new Error("Failed to start schema drafting (503)"));
    render(<SchemaInit onDrafted={vi.fn()} />);

    fireEvent.change(screen.getByLabelText(/^description$/i), { target: { value: "orders" } });
    fireEvent.click(screen.getByRole("button", { name: /generate schema/i }));

    expect(await screen.findByRole("alert")).toHaveTextContent(/failed to start schema drafting/i);
    expect(subscribeToSchemaInitEvents).not.toHaveBeenCalled();
    // Recoverable: the button is usable again immediately.
    expect(screen.getByRole("button", { name: /generate schema/i })).toBeEnabled();
  });

  it("aborts before the request when the caller declines to replace edited content", () => {
    render(<SchemaInit onDrafted={vi.fn()} confirmReplace={() => false} />);

    fireEvent.change(screen.getByLabelText(/^description$/i), { target: { value: "orders" } });
    fireEvent.click(screen.getByRole("button", { name: /generate schema/i }));

    expect(createSchemaInit).not.toHaveBeenCalled();
  });
});
