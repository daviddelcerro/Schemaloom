import { describe, it, expect } from "vitest";

import {
  parseExpectedLiterals,
  editDistance,
  closestMatch,
  findKeyLine,
  resolveFieldVariant,
  buildFix,
  applyFix,
} from "./quickFix.js";

// A minimal catalog matching the /schema/dsl shape for the tags these tests exercise.
const CATALOG = {
  tags: {
    faker: {
      fields: [
        { name: "generation_type", type: "string", required: true, description: 'Always "faker".' },
        { name: "provider", type: "string", required: true, description: "A Faker provider.", closed_list: false },
      ],
    },
    normal: {
      fields: [
        { name: "generation_type", type: "string", required: true, description: null },
        { name: "rule", type: "string", required: true, description: null },
        { name: "round", type: "string", required: false, description: null },
        { name: "mean", type: "float", required: true, description: null },
        { name: "std", type: "float", required: true, description: null },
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
      age:
        generation_type: rule
        rule: normal
        mean: 40
        round: nearset
`;

describe("parseExpectedLiterals", () => {
  it("parses the human-formatted single-quoted list, not a JSON array", () => {
    expect(parseExpectedLiterals("'nearest', 'floor' or 'ceil'")).toEqual([
      "nearest",
      "floor",
      "ceil",
    ]);
    expect(parseExpectedLiterals("'int' or 'float'")).toEqual(["int", "float"]);
  });

  it("returns [] for a non-string ctx.expected", () => {
    expect(parseExpectedLiterals(undefined)).toEqual([]);
    expect(parseExpectedLiterals(["nearest"])).toEqual([]);
  });
});

describe("editDistance / closestMatch", () => {
  it("computes edit distance", () => {
    expect(editDistance("nearset", "nearest")).toBe(2);
    expect(editDistance("same", "same")).toBe(0);
  });

  it("picks the closest candidate", () => {
    expect(closestMatch("nearset", ["nearest", "floor", "ceil"])).toBe("nearest");
    expect(closestMatch("flor", ["nearest", "floor", "ceil"])).toBe("floor");
  });
});

describe("findKeyLine / resolveFieldVariant", () => {
  it("locates a nested key by its full path", () => {
    const loc = findKeyLine(SCHEMA, ["entities", "person", "fields", "age", "round"]);
    expect(loc).not.toBeNull();
    expect(loc.value).toBe("nearset");
  });

  it("returns null for a path containing a null segment", () => {
    expect(findKeyLine(SCHEMA, ["entities", null, "fields"])).toBeNull();
  });

  it("reads the field's generation_type and rule", () => {
    expect(resolveFieldVariant(SCHEMA, "person", "age")).toEqual({
      generationType: "rule",
      rule: "normal",
    });
  });
});

describe("buildFix — literal_error", () => {
  const error = {
    entity: "person",
    field: "age",
    key: "round",
    type: "literal_error",
    input: "nearset",
    ctx: { expected: "'nearest', 'floor' or 'ceil'" },
  };

  it("suggests the closest allowed value", () => {
    const fix = buildFix(error, SCHEMA, CATALOG);
    expect(fix).toMatchObject({ kind: "replace-value", from: "nearset", to: "nearest" });
    expect(fix.label).toBe("Did you mean 'nearest'?");
  });

  it("applies the fix scoped to the exact key line", () => {
    const fix = buildFix(error, SCHEMA, CATALOG);
    const next = applyFix(SCHEMA, fix);
    expect(next).toContain("round: nearest");
    expect(next).not.toContain("nearset");
    // The rest of the document is untouched.
    expect(next).toContain("rule: normal");
    expect(next).toContain("mean: 40");
  });

  it("offers no fix when the input already matches an allowed value", () => {
    const ok = { ...error, input: "nearest" };
    expect(buildFix(ok, SCHEMA, CATALOG)).toBeNull();
  });
});

describe("buildFix — missing", () => {
  it("inserts a missing key only when the catalog has a shape for it", () => {
    const withoutStd = SCHEMA.replace("        mean: 40\n", "");
    const error = { entity: "person", field: "age", key: "std", type: "missing", input: null, ctx: null };

    const fix = buildFix(error, withoutStd, CATALOG);
    expect(fix).toMatchObject({ kind: "insert-key", key: "std", insertValue: "0.0" });

    const next = applyFix(withoutStd, fix);
    // Inserted at the field's child indentation, inside the age block.
    expect(next).toContain("        std: 0.0");
    expect(next.indexOf("std: 0.0")).toBeGreaterThan(next.indexOf("generation_type: rule"));
  });

  it("offers no fix for a key the resolved variant does not define", () => {
    const error = { entity: "person", field: "age", key: "not_a_field", type: "missing", input: null, ctx: null };
    expect(buildFix(error, SCHEMA, CATALOG)).toBeNull();
  });
});

describe("buildFix — unsupported types", () => {
  it("returns null for any other error type", () => {
    const error = { entity: "person", field: "age", key: "std", type: "greater_than", input: -1, ctx: null };
    expect(buildFix(error, SCHEMA, CATALOG)).toBeNull();
  });
});
