import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";

import ValidationSummary from "./ValidationSummary.jsx";

const REPORT = {
  name: "shop",
  entity_count: 1,
  field_count: 1,
  entity_order: ["order"],
  entities: { order: { field_order: ["total"], fields: {}, relations: {} } },
  warnings: [],
};

describe("ValidationSummary", () => {
  it("names each field that a run could not generate", () => {
    const warnings = [{ entity: "order", field: "total", message: "no derivation is registered" }];
    render(<ValidationSummary report={{ ...REPORT, warnings }} />);

    const box = screen.getByRole("status", { name: "Schema warnings" });
    expect(box).toHaveTextContent("Warning order.total: no derivation is registered");
  });

  it("shows no warning block when there is nothing to warn about", () => {
    render(<ValidationSummary report={REPORT} />);
    expect(screen.queryByRole("status")).toBeNull();
  });
});
