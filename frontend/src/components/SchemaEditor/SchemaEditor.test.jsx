import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, fireEvent, waitFor, within } from "@testing-library/react";

import SchemaEditor from "./SchemaEditor.jsx";
import {
  validateSchema,
  getDslCatalog,
  getSchemaTemplates,
  createSchemaInit,
  subscribeToSchemaInitEvents,
} from "../../api/client.js";

// The API client is mocked — these tests never touch a real backend.
vi.mock("../../api/client.js", () => ({
  validateSchema: vi.fn(),
  getDslCatalog: vi.fn(),
  getSchemaTemplates: vi.fn(),
  createSchemaInit: vi.fn(),
  getSchemaInit: vi.fn(),
  subscribeToSchemaInitEvents: vi.fn(),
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

// Two templates in the same shape GET /schema/templates returns (name/description/content).
const EMAILS_CONTENT = `name: emails
entities:
  person:
    count: 15
    fields:
      full_name:
        generation_type: faker
        provider: name
`;
const IOT_CONTENT = `name: iot_sensors
entities:
  devices:
    count: 10
    fields:
      device_id:
        generation_type: faker
        provider: uuid4
`;
const TEMPLATES = [
  { name: "emails", description: "two people per row", content: EMAILS_CONTENT },
  { name: "iot_sensors", description: "purely structural", content: IOT_CONTENT },
];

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

/** Render and wait for the template catalog to land in the editor. */
async function renderEditor(props = {}) {
  const result = render(<SchemaEditor onValidatedReport={vi.fn()} {...props} />);
  await screen.findByLabelText(/template/i);
  return result;
}

describe("SchemaEditor", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getDslCatalog.mockResolvedValue(CATALOG);
    getSchemaTemplates.mockResolvedValue(TEMPLATES);
    subscribeToSchemaInitEvents.mockReturnValue(() => {});
  });

  it("renders the editor and a Validate button", async () => {
    await renderEditor();
    expect(screen.getByRole("button", { name: /run validation/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/schema editor/i)).toBeInTheDocument();
  });

  it("loads the first template from GET /schema/templates as the default schema", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    await renderEditor();

    expect(getSchemaTemplates).toHaveBeenCalledTimes(1);
    expect(screen.getByLabelText(/template/i)).toHaveValue("emails");

    // The editor's content is the first template's YAML, verbatim.
    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));
    await waitFor(() => expect(validateSchema).toHaveBeenCalledWith(EMAILS_CONTENT));
  });

  it("stays usable when the template catalog cannot be fetched", async () => {
    getSchemaTemplates.mockRejectedValue(new Error("Failed to fetch schema templates (500)"));
    render(<SchemaEditor onValidatedReport={vi.fn()} />);

    // The failure is stated, and the editor (plus the description-based generator) still renders.
    expect(await screen.findByText(/failed to fetch schema templates/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /run validation/i })).toBeInTheDocument();
    expect(screen.getByLabelText(/^description$/i)).toBeInTheDocument();
  });

  it("calls validateSchema when the Validate button is clicked", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    await renderEditor();

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));

    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(1));
    expect(typeof validateSchema.mock.calls[0][0]).toBe("string");
  });

  it("shows success info and lifts the report up on a valid schema", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    const onValidatedReport = vi.fn();
    await renderEditor({ onValidatedReport });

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
    await renderEditor({ onValidatedReport });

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

  it("defaults to the Visual view with a mode toggle", async () => {
    await renderEditor();
    expect(screen.getByTestId("visual-editor")).toBeInTheDocument();
    expect(screen.getByRole("group", { name: /editor mode/i })).toBeInTheDocument();
  });

  it("switches to the YAML view and shows the snippet insert buttons there", async () => {
    await renderEditor();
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
    await renderEditor();

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));

    const fixButton = await screen.findByRole("button", { name: "Did you mean 'nearest'?" });
    // First validation ran once; applying the fix triggers a second validation automatically.
    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(1));
    fireEvent.click(fixButton);
    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(2));
  });

  it("loads the picked template, resets validation to idle, and clears the graph", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    const onValidatedReport = vi.fn();
    await renderEditor({ onValidatedReport });

    // The first template is the default one, so first-run behavior is unchanged.
    expect(screen.getByLabelText(/template/i)).toHaveValue("emails");

    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));
    await screen.findByText(/is valid/i);

    fireEvent.change(screen.getByLabelText(/template/i), { target: { value: "iot_sensors" } });

    // Back to idle, and the stale report is withdrawn from the dependency graph.
    expect(screen.getByTestId("validation-result")).toHaveTextContent(/run validation/i);
    expect(onValidatedReport).toHaveBeenLastCalledWith(null);

    // Selection is not auto-validated: validateSchema still ran only once, and the next
    // explicit validation submits the newly loaded template.
    expect(validateSchema).toHaveBeenCalledTimes(1);
    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));
    await waitFor(() => expect(validateSchema).toHaveBeenCalledTimes(2));
    expect(validateSchema.mock.calls[1][0]).toBe(IOT_CONTENT);
  });

  it("confirms before a template discards edited content, and keeps it when declined", async () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(false);
    await renderEditor();

    // An edit in the Visual view makes the editor content diverge from the loaded template.
    fireEvent.click(screen.getByRole("button", { name: /add entity/i }));

    fireEvent.change(screen.getByLabelText(/template/i), { target: { value: "iot_sensors" } });

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    // Declined: the picker snaps back and the edited schema survives.
    expect(screen.getByLabelText(/template/i)).toHaveValue("emails");
    expect(screen.getByLabelText("new_entity name")).toBeInTheDocument();

    confirmSpy.mockRestore();
  });

  it("resets edits back to the loaded schema when confirmed", async () => {
    const confirmSpy = vi.spyOn(window, "confirm").mockReturnValue(true);
    await renderEditor();

    fireEvent.click(screen.getByRole("button", { name: /add entity/i }));
    expect(screen.getByLabelText("new_entity name")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /reset changes/i }));

    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(screen.queryByLabelText("new_entity name")).toBeNull();
    confirmSpy.mockRestore();
  });

  it("loads a valid AI draft into the editor with a success-toned note", async () => {
    validateSchema.mockResolvedValue({ ok: true, report: SUCCESS_REPORT });
    createSchemaInit.mockResolvedValue({ id: "init-1", status: "running" });
    await renderEditor();

    fireEvent.change(screen.getByLabelText(/^description$/i), {
      target: { value: "support tickets" },
    });
    fireEvent.click(screen.getByRole("button", { name: /generate schema/i }));

    await waitFor(() => expect(subscribeToSchemaInitEvents).toHaveBeenCalledTimes(1));
    const onEvent = subscribeToSchemaInitEvents.mock.calls[0][1];
    act(() =>
      onEvent({
        event_type: "init_completed",
        payload: {
          status: "completed",
          valid: true,
          attempts_used: 1,
          schema: IOT_CONTENT,
          errors: [],
          error: null,
        },
      }),
    );

    expect(await screen.findByText(/ai-drafted from your description/i)).toBeInTheDocument();
    // The draft is what the editor now holds — and it is not a template any more.
    expect(screen.getByLabelText(/template/i)).toHaveValue("");
    fireEvent.click(screen.getByRole("button", { name: /run validation/i }));
    await waitFor(() => expect(validateSchema).toHaveBeenCalledWith(IOT_CONTENT));
  });

  it("keeps an invalid draft and feeds its errors into the existing result panel", async () => {
    createSchemaInit.mockResolvedValue({ id: "init-2", status: "running" });
    const onValidatedReport = vi.fn();
    await renderEditor({ onValidatedReport });

    fireEvent.change(screen.getByLabelText(/^description$/i), {
      target: { value: "support tickets" },
    });
    fireEvent.click(screen.getByRole("button", { name: /generate schema/i }));

    await waitFor(() => expect(subscribeToSchemaInitEvents).toHaveBeenCalledTimes(1));
    const onEvent = subscribeToSchemaInitEvents.mock.calls[0][1];
    act(() =>
      onEvent({
        event_type: "init_completed",
        payload: {
          status: "completed",
          valid: false,
          attempts_used: 3,
          schema: IOT_CONTENT,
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
        },
      }),
    );

    // Warning-toned note, not an error: an exhausted attempt budget is expected behaviour.
    expect(await screen.findByText(/1 issue remain/i)).toBeInTheDocument();
    // The errors land in the one result panel, with its quick-fix machinery already attached.
    const panel = screen.getByTestId("validation-result");
    expect(panel).toHaveTextContent(/1 error found/i);
    expect(within(panel).getByRole("button", { name: /did you mean 'nearest'\?/i })).toBeInTheDocument();
    // The draft is never discarded, and no run can start from it until it validates.
    expect(onValidatedReport).toHaveBeenLastCalledWith(null);
  });
});
