import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, within } from "@testing-library/react";

import SchemaEditor from "./SchemaEditor.jsx";
import { validateSchema, getDslCatalog } from "../../api/client.js";

// The API client is mocked — these tests never touch a real backend.
vi.mock("../../api/client.js", () => ({
  validateSchema: vi.fn(),
  getDslCatalog: vi.fn(),
}));

// A tiny catalog so the assisted-editing wiring (fetched once on mount) has something to read.
const CATALOG = {
  tags: {
    faker: {
      fields: [
        { name: "generation_type", type: "string", required: true, description: 'Always "faker".' },
        { name: "provider", type: "string", required: true, description: "A Faker provider.", closed_list: false },
      ],
    },
    normal: {
      fields: [{ name: "round", type: "string", required: false, description: null }],
    },
  },
  constraint_grammar: { supported: ["!= <relation_name>"], note: "..." },
};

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
    getDslCatalog.mockResolvedValue(CATALOG);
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
    // A legacy-shaped error (no `type`) is not fixable, so no quick-fix action appears.
    expect(within(alert).queryByRole("button", { name: /did you mean/i })).toBeNull();
  });

  it("defaults to the Visual view with a mode toggle", () => {
    render(<SchemaEditor onValidatedReport={vi.fn()} />);
    expect(screen.getByTestId("visual-editor")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: /editor mode/i })).toBeInTheDocument();
  });

  it("switches to the YAML view and shows the snippet insert buttons there", () => {
    render(<SchemaEditor onValidatedReport={vi.fn()} />);
    // Snippet-insert buttons belong to the YAML view (they insert into CodeMirror).
    expect(screen.queryByRole("button", { name: "+ Entity" })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "YAML" }));

    expect(screen.getByRole("button", { name: "+ Entity" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "+ Field" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "+ Relation" })).toBeInTheDocument();
  });

  it("offers a literal_error quick-fix and re-validates when applied", async () => {
    validateSchema.mockResolvedValue({
      ok: false,
      errors: [
        {
          entity: "person",
          field: "age",
          key: "round",
          message: "Input should be 'nearest', 'floor' or 'ceil' (got 'nearset')",
          type: "literal_error",
          input: "nearset",
          ctx: { expected: "'nearest', 'floor' or 'ceil'" },
        },
      ],
    });
    render(<SchemaEditor onValidatedReport={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));

    const fixButton = await screen.findByRole("button", { name: "Did you mean 'nearest'?" });
    // First validation ran once; applying the fix triggers a second validation automatically.
    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(1));
    fireEvent.click(fixButton);
    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(2));
  });
});
