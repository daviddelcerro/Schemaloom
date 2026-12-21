import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

import RunConfigForm from "./RunConfigForm.jsx";
import { createRun } from "../../api/client.js";

vi.mock("../../api/client.js", () => ({
  createRun: vi.fn(),
}));

const REPORT = {
  name: "emails_between_people",
  entity_count: 2,
  field_count: 5,
  entity_order: ["person", "email_message"],
  entities: {
    person: { count: 15, field_order: ["full_name"], fields: {}, relations: {} },
    email_message: { count: 100, field_order: ["subject"], fields: {}, relations: {} },
  },
};

const SCHEMA_CONTENT = "name: emails_between_people\n";

describe("RunConfigForm", () => {
  beforeEach(() => vi.clearAllMocks());

  it("pre-fills each entity's row input from the schema count", () => {
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    expect(screen.getByLabelText("person")).toHaveValue(15);
    expect(screen.getByLabelText("email_message")).toHaveValue(100);
  });

  it("submits the full run body and hands off the created run", async () => {
    const created = { id: "run-1", status: "pending", config: { rows: {} } };
    createRun.mockResolvedValue(created);
    const onRunStarted = vi.fn();
    render(
      <RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={onRunStarted} />,
    );

    fireEvent.change(screen.getByLabelText("person"), { target: { value: "20" } });
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    const body = createRun.mock.calls[0][0];
    expect(body).toMatchObject({
      schema: SCHEMA_CONTENT,
      rows: { person: 20, email_message: 100 },
      provider: "openai",
      model: "Qwen/Qwen4-35B-A3B",
      output_format: "jsonl",
      batch_size: 50,
    });
    expect(body).not.toHaveProperty("seed");
    await waitFor(() => expect(onRunStarted).toHaveBeenCalledWith(created));
  });

  it("releases the start button once the run has been created", async () => {
    createRun.mockResolvedValue({ id: "run-0", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    // The form stays mounted under the run's progress, so it must not keep "Starting run…".
    const button = await screen.findByRole("button", { name: /^start run$/i });
    expect(button).toBeEnabled();
  });

  it("blocks submit and does not call the API on an invalid row count", () => {
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("person"), { target: { value: "0" } });
    expect(screen.getByRole("button", { name: /start run/i })).toBeDisabled();
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));
    expect(createRun).not.toHaveBeenCalled();
  });

  it("includes the seed only when provided", async () => {
    createRun.mockResolvedValue({ id: "run-2", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    fireEvent.change(screen.getByLabelText(/seed/i), { target: { value: "7" } });
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0].seed).toBe(7);
  });

  it("sends the selected output format", async () => {
    createRun.mockResolvedValue({ id: "run-3", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);

    // Defaults to jsonl; the radio group reflects the choice.
    const csv = screen.getByRole("radio", { name: "CSV" });
    fireEvent.click(csv);
    expect(csv).toHaveAttribute("aria-checked", "true");

    fireEvent.click(screen.getByRole("button", { name: /start run/i }));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0].output_format).toBe("csv");
  });

  it("asks for a destination only for the publishing formats", () => {
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    expect(screen.queryByLabelText(/database url/i)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("radio", { name: "SQL" }));
    expect(screen.getByLabelText(/database url/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("radio", { name: "HF" }));
    expect(screen.queryByLabelText(/database url/i)).not.toBeInTheDocument();
    expect(screen.getByLabelText(/hugging face repo/i)).toBeInTheDocument();
  });

  it("sends the destination when given and blocks submit when it is malformed", async () => {
    createRun.mockResolvedValue({ id: "run-4", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    fireEvent.click(screen.getByRole("radio", { name: "SQL" }));

    fireEvent.change(screen.getByLabelText(/database url/i), { target: { value: "not-a-url" } });
    expect(screen.getByRole("button", { name: /start run/i })).toBeDisabled();

    fireEvent.change(screen.getByLabelText(/database url/i), {
      target: { value: "sqlite:///dataset.db" },
    });
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0]).toMatchObject({
      output_format: "sql",
      output_target: "sqlite:///dataset.db",
    });
  });

  it("omits the destination when the field is left empty", async () => {
    createRun.mockResolvedValue({ id: "run-5", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    fireEvent.click(screen.getByRole("radio", { name: "SQL" }));
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0]).not.toHaveProperty("output_target");
  });

  it("sends the plausibility flag only when the advanced checkbox is ticked", async () => {
    createRun.mockResolvedValue({ id: "run-6", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));
    fireEvent.click(screen.getByLabelText(/check row plausibility/i));
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0].check_plausibility).toBe(true);
  });

  it("omits the plausibility flag by default", async () => {
    createRun.mockResolvedValue({ id: "run-7", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0]).not.toHaveProperty("check_plausibility");
  });

  it("sends the base URL and the reasoning switch only when set", async () => {
    createRun.mockResolvedValue({ id: "run-8", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);

    fireEvent.change(screen.getByLabelText(/base url/i), {
      target: { value: " http://localhost:8080/v1 " },
    });
    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));
    fireEvent.click(screen.getByLabelText(/let the model reason/i));
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));

    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0]).toMatchObject({
      api_base: "http://localhost:8080/v1",
      reasoning: true,
    });
  });

  it("omits the base URL and reasoning by default and blocks a malformed URL", async () => {
    createRun.mockResolvedValue({ id: "run-9", status: "pending", config: { rows: {} } });
    render(<RunConfigForm report={REPORT} schemaContent={SCHEMA_CONTENT} onRunStarted={vi.fn()} />);
    const input = screen.getByLabelText(/base url/i);

    fireEvent.change(input, { target: { value: "localhost:8080" } });
    expect(screen.getByRole("button", { name: /start run/i })).toBeDisabled();

    fireEvent.change(input, { target: { value: "" } });
    fireEvent.click(screen.getByRole("button", { name: /start run/i }));
    await waitFor(() => expect(createRun).toHaveBeenCalledTimes(1));
    expect(createRun.mock.calls[0][0]).not.toHaveProperty("api_base");
    expect(createRun.mock.calls[0][0]).not.toHaveProperty("reasoning");
  });
});
