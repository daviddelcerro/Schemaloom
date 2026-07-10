import { describe, it, expect } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import DatasetReview from "./DatasetReview.jsx";

// Newest-first fixtures, mirroring how the progress view prepends curated rows.
function accepted(seq, entity, rowId, row) {
  return { seq, entity, rowId, accepted: true, row };
}
function rejected(seq, entity, rowId, field, check, reason) {
  return { seq, entity, rowId, accepted: false, field, check, reason };
}

describe("DatasetReview", () => {
  it("shows the empty state before the first curated row", () => {
    render(<DatasetReview rows={[]} totalSeen={0} cap={2000} />);
    expect(screen.getByText(/no rows curated yet/i)).toBeInTheDocument();
    // No collapse toggle while empty.
    expect(screen.queryByRole("button", { name: /expand curated rows/i })).toBeNull();
  });

  it("renders accepted key/value pairs and rejected field/check/reason", () => {
    const rows = [
      rejected(1, "email", "e2", "subject", "dedup", "near-duplicate of an earlier subject"),
      accepted(0, "person", "p1", { name: "Ada Lovelace", role: "engineer" }),
    ];
    render(<DatasetReview rows={rows} totalSeen={2} cap={2000} />);

    // Accepted row detail.
    expect(screen.getByText("name")).toBeInTheDocument();
    expect(screen.getByText("Ada Lovelace")).toBeInTheDocument();
    // Rejected row detail.
    expect(screen.getByText("dedup")).toBeInTheDocument();
    expect(screen.getByText(/near-duplicate/i)).toBeInTheDocument();
    // Both statuses present.
    expect(screen.getByText("accepted")).toBeInTheDocument();
    expect(screen.getByText("rejected")).toBeInTheDocument();
  });

  it("populates the entity dropdown from rows seen so far and filters by it", () => {
    const rows = [
      accepted(1, "email", "e1", { subject: "Hi" }),
      accepted(0, "person", "p1", { name: "Ada" }),
    ];
    render(<DatasetReview rows={rows} totalSeen={2} cap={2000} />);

    // Options come from the accumulated rows (distinct, sorted), plus the "all" default.
    expect(screen.getByRole("option", { name: "person" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "email" })).toBeInTheDocument();

    fireEvent.change(screen.getByRole("combobox", { name: /entity/i }), {
      target: { value: "person" },
    });
    expect(screen.getByText("Ada")).toBeInTheDocument();
    expect(screen.queryByText("Hi")).toBeNull();
  });

  it("filters by status and only exposes the check filter when rejected", () => {
    const rows = [
      rejected(1, "email", "e1", "subject", "consistency", "does not match sender"),
      accepted(0, "person", "p1", { name: "Ada" }),
    ];
    render(<DatasetReview rows={rows} totalSeen={2} cap={2000} />);

    // Check filter hidden while status is "all".
    expect(screen.queryByRole("combobox", { name: /check/i })).toBeNull();

    fireEvent.click(screen.getByRole("radio", { name: "Rejected" }));
    // Accepted row is filtered out.
    expect(screen.queryByText("Ada")).toBeNull();
    expect(screen.getByText(/does not match sender/i)).toBeInTheDocument();

    // Now the check filter is available.
    const checkSelect = screen.getByRole("combobox", { name: /check/i });
    fireEvent.change(checkSelect, { target: { value: "dedup" } });
    // No dedup rejections, so nothing matches.
    expect(screen.getByText(/no curated rows match/i)).toBeInTheDocument();
  });

  it("truncates a long value with click-to-expand", () => {
    const long = "x".repeat(300);
    const rows = [accepted(0, "email", "e1", { body: long })];
    render(<DatasetReview rows={rows} totalSeen={1} cap={2000} />);

    const toggle = screen.getByRole("button", { name: /more/i });
    // Collapsed: only a truncated prefix is shown.
    expect(screen.queryByText(long)).toBeNull();
    fireEvent.click(toggle);
    expect(screen.getByText(long)).toBeInTheDocument();
  });

  it("reports the cap as 'latest N of M' when older rows were dropped", () => {
    const rows = [accepted(2000, "person", "p", { name: "Z" })];
    render(<DatasetReview rows={rows} totalSeen={2500} cap={2000} />);
    expect(screen.getByText(/latest 1 \/ 2500/i)).toBeInTheDocument();
    expect(screen.getByText(/older rows were dropped/i)).toBeInTheDocument();
  });

  it("states the live-only reset behaviour in the header", () => {
    render(<DatasetReview rows={[]} totalSeen={0} cap={2000} />);
    expect(screen.getByText(/live only/i)).toBeInTheDocument();
  });
});
