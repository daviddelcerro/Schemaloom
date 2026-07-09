import { describe, it, expect } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import DependencyGraph from "./DependencyGraph.jsx";

const REPORT = {
  name: "emails_between_people",
  entity_count: 2,
  field_count: 3,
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

describe("DependencyGraph", () => {
  it("shows a placeholder when there is no report", () => {
    render(<DependencyGraph report={null} />);
    expect(screen.getByText(/validate a schema/i)).toBeInTheDocument();
    // No entity graph before a successful validation.
    expect(screen.queryByRole("img", { name: /entity dependency graph/i })).toBeNull();
  });

  it("renders an entity box per entity from the order data", () => {
    render(<DependencyGraph report={REPORT} />);
    expect(screen.getByRole("img", { name: /entity dependency graph/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /entity person/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /entity email_message/i })).toBeInTheDocument();
  });

  it("expands to the field-level view when an entity is clicked", () => {
    render(<DependencyGraph report={REPORT} />);

    // Field graph not shown until an entity is selected.
    expect(screen.queryByRole("img", { name: /field dependency graph/i })).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: /entity person/i }));

    expect(
      screen.getByRole("img", { name: /field dependency graph/i }),
    ).toBeInTheDocument();
    expect(screen.getByText("full_name")).toBeInTheDocument();
    expect(screen.getByText("email")).toBeInTheDocument();
  });
});
