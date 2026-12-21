import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import DdlDownload from "./DdlDownload.jsx";
import SchemaEditor from "./SchemaEditor.jsx";
import { getDslCatalog, getSchemaDdl, getSchemaTemplates } from "../../api/client.js";

vi.mock("../../api/client.js", () => ({
  validateSchema: vi.fn(),
  getSchemaDdl: vi.fn(),
  getDslCatalog: vi.fn(),
  getSchemaTemplates: vi.fn(),
  createSchemaInit: vi.fn(),
  getSchemaInit: vi.fn(),
  subscribeToSchemaInitEvents: vi.fn(),
}));

const ERROR = { entity: "person", field: "age", key: "std", message: "std must be greater than 0" };

describe("DdlDownload", () => {
  let saved;

  beforeEach(() => {
    vi.clearAllMocks();
    saved = [];
    // jsdom implements neither object URLs nor downloads.
    URL.createObjectURL = vi.fn((blob) => {
      saved.push({ blob });
      return "blob:ddl";
    });
    URL.revokeObjectURL = vi.fn();
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(function click() {
      saved.at(-1).filename = this.download;
    });
  });

  afterEach(() => vi.restoreAllMocks());

  const press = () => fireEvent.click(screen.getByRole("button", { name: "Download DDL" }));

  it("saves the SQL of the chosen dialect", async () => {
    getSchemaDdl.mockResolvedValue({ ok: true, sql: "CREATE TABLE t ();" });
    render(<DdlDownload content="name: s" onInvalid={vi.fn()} />);
    fireEvent.change(screen.getByLabelText("SQL dialect"), { target: { value: "postgresql" } });
    press();

    await waitFor(() => expect(saved).toHaveLength(1));
    expect(getSchemaDdl).toHaveBeenCalledWith("name: s", "postgresql");
    expect(saved[0].filename).toBe("schema.postgresql.sql");
    expect(saved[0].blob.size).toBe("CREATE TABLE t ();".length);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith("blob:ddl");
  });

  it("shows what the server says when it cannot write the dialect", async () => {
    const message = 'the postgresql dialect needs the \'sql\' extra';
    getSchemaDdl.mockResolvedValue({ ok: false, errors: [], message });
    render(<DdlDownload content="name: s" onInvalid={vi.fn()} />);
    press();

    expect(await screen.findByRole("alert")).toHaveTextContent(message);
    expect(saved).toEqual([]);
  });

  it("reports an unreachable server", async () => {
    getSchemaDdl.mockRejectedValue(new Error("Failed to fetch"));
    render(<DdlDownload content="name: s" onInvalid={vi.fn()} />);
    press();

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not reach the server");
  });

  it("is disabled while there is no schema", () => {
    render(<DdlDownload content={"  \n"} onInvalid={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Download DDL" })).toBeDisabled();
  });

  it("sends the problems of an invalid schema to the editor's result panel", async () => {
    getDslCatalog.mockResolvedValue({ tags: {} });
    getSchemaTemplates.mockResolvedValue([
      { name: "emails", description: "two people per row", content: "name: emails\nentities: {}\n" },
    ]);
    getSchemaDdl.mockResolvedValue({ ok: false, errors: [ERROR], message: null });
    const onValidatedContent = vi.fn();
    render(<SchemaEditor onValidatedContent={onValidatedContent} />);
    await screen.findByLabelText(/template/i);
    press();

    expect(await screen.findByText(ERROR.message)).toBeInTheDocument();
    expect(screen.getByText("1 error found")).toBeInTheDocument();
    expect(onValidatedContent).toHaveBeenLastCalledWith(null);
  });
});
