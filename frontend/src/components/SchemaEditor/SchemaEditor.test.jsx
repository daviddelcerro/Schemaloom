import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";

import SchemaEditor from "./SchemaEditor.jsx";
import { validateSchema } from "../../api/client.js";

// The API client is mocked — these tests never touch a real backend.
vi.mock("../../api/client.js", () => ({
  validateSchema: vi.fn(),
}));

const SUCCESS_REPORT = {
  name: "emails_between_people",
  entity_count: 2,
  field_count: 5,
  entity_order: ["person", "email_message"],
  entities: {
    person: {
      field_order: ["full_name", "email"],
      fields: {
        full_name: { generation_type: "faker" },
        email: { generation_type: "rule" },
      },
      relations: {},
    },
    email_message: {
      field_order: ["subject"],
      fields: { subject: { generation_type: "llm" } },
      relations: { sender: { entity: "person" } },
    },
  },
};

describe("SchemaEditor", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("renders the editor and a Validate button", () => {
    render(<SchemaEditor onValidatedReport={vi.fn()} />);
    expect(screen.getByRole("button", { name: /run validation/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/schema editor/i)).toBeInTheDocument();
  });

  it("calls validateSchema when the Validate button is clicked", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    render(<SchemaEditor onValidatedReport={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));

    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(1));
    // It is called with the editor's (default) content string.
    expect(typeof validateSchema.mock.calls[0][0]).toBe("string");
  });

  it("shows success info and lifts the report up on a valid schema", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    const onValidatedReport = vi.fn();
    render(<SchemaEditor onValidatedReport={onValidatedReport} />);

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));

    // Wait for the success transition (unique text), then scope to the result panel:
    // the CodeMirror editor also renders the schema text, so unscoped text queries would
    // be ambiguous.
    await screen.findByText(/is valid/i);
    const panel = screen.getByTestId("validation-result");
    expect(panel).toHaveTextContent(/is valid/i);
    expect(panel).toHaveTextContent("2");
    expect(panel).toHaveTextContent("5");
    // Entity order rendered in the panel.
    expect(within(panel).getByText("person")).toBeInTheDocument();
    expect(onValidatedReport).toHaveBeenCalledWith(SUCCESS_REPORT);
  });

  it("lists structured errors (entity/field/key/message) on a failed validation", async () => {
    validateSchema.mockResolvedValue({
      ok: false,
      errors: [
        {
          entity: "person",
          field: "age",
          key: "std",
          message: "std must be greater than 0 (got -5.0)",
        },
      ],
    });
    const onValidatedReport = vi.fn();
    render(<SchemaEditor onValidatedReport={onValidatedReport} />);

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent(/entity: person/i);
    expect(alert).toHaveTextContent(/field: age/i);
    expect(alert).toHaveTextContent(/key: std/i);
    expect(alert).toHaveTextContent(/std must be greater than 0/i);
    // Failure clears any prior graph.
    expect(onValidatedReport).toHaveBeenCalledWith(null);
  });
});
