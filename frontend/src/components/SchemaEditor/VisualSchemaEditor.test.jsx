import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";

import VisualSchemaEditor from "./VisualSchemaEditor.jsx";

const CATALOG = {
  tags: {
    faker: {
      fields: [
        { name: "generation_type", type: "string", required: true, description: 'Always "faker".' },
        { name: "provider", type: "string", required: true, description: "A Faker provider." },
      ],
    },
    normal: {
      fields: [
        { name: "generation_type", type: "string", required: true, description: null },
        { name: "rule", type: "string", required: true, description: null },
        { name: "mean", type: "float", required: true, description: null },
        { name: "std", type: "float", required: true, description: null },
      ],
    },
    uniform: {
      fields: [
        { name: "low", type: "float", required: true, description: null },
        { name: "high", type: "float", required: true, description: null },
      ],
    },
  },
  constraint_grammar: { supported: ["!= <relation_name>"], note: "..." },
};

const SCHEMA = `name: demo
entities:
  person:
    count: 3
    fields:
      full_name:
        generation_type: faker
        provider: name
      age:
        generation_type: rule
        rule: normal
        mean: 40
        std: 12
`;

describe("VisualSchemaEditor", () => {
  it("renders entity cards and scannable field badges from the YAML (YAML -> Visual)", () => {
    render(<VisualSchemaEditor content={SCHEMA} catalog={CATALOG} onChange={vi.fn()} onStartTemplate={vi.fn()} />);

    const card = screen.getByDisplayValue("person").closest("section");
    expect(within(card).getByDisplayValue("full_name")).toBeInTheDocument();
    // Badge summarises the generation strategy without expanding.
    expect(within(card).getByText(/faker · name/)).toBeInTheDocument();
    expect(within(card).getByText(/rule · normal\(40, 12\)/)).toBeInTheDocument();
  });

  it("edits a field param and re-emits YAML (Visual -> YAML)", () => {
    const onChange = vi.fn();
    render(<VisualSchemaEditor content={SCHEMA} catalog={CATALOG} onChange={onChange} onStartTemplate={vi.fn()} />);

    // Expand the `age` field to reveal its catalog-driven controls.
    fireEvent.click(screen.getByRole("button", { name: /age/i }));
    const meanInput = screen.getByLabelText("mean");
    fireEvent.change(meanInput, { target: { value: "50" } });
    fireEvent.blur(meanInput);

    expect(onChange).toHaveBeenCalledTimes(1);
    expect(onChange.mock.calls[0][0]).toContain("mean: 50");
  });

  it("switches generation_type through the catalog-driven select", () => {
    const onChange = vi.fn();
    render(<VisualSchemaEditor content={SCHEMA} catalog={CATALOG} onChange={onChange} onStartTemplate={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: /age/i }));
    fireEvent.change(screen.getByLabelText("generation_type"), { target: { value: "faker" } });

    expect(onChange).toHaveBeenCalledTimes(1);
    const next = onChange.mock.calls[0][0];
    expect(next).toContain("provider:");
    expect(next).not.toContain("mean: 40");
  });

  it("renames an entity and a field via their inline inputs (Visual -> YAML)", () => {
    const onChange = vi.fn();
    render(<VisualSchemaEditor content={SCHEMA} catalog={CATALOG} onChange={onChange} onStartTemplate={vi.fn()} />);

    const entityInput = screen.getByDisplayValue("person");
    fireEvent.change(entityInput, { target: { value: "people" } });
    fireEvent.blur(entityInput);
    expect(onChange.mock.calls.at(-1)[0]).toContain("people:");

    const fieldInput = screen.getByDisplayValue("full_name");
    fireEvent.change(fieldInput, { target: { value: "name" } });
    fireEvent.blur(fieldInput);
    expect(onChange.mock.calls.at(-1)[0]).toContain("name:");
  });

  it("shows the plain error state for invalid YAML and keeps YAML as the escape hatch", () => {
    render(
      <VisualSchemaEditor content={"name: demo\n  : : :\n"} catalog={CATALOG} onChange={vi.fn()} onStartTemplate={vi.fn()} />,
    );
    expect(screen.getByText(/fix them to edit visually/i)).toBeInTheDocument();
  });
});
