import { describe, it, expect } from "vitest";

import { parseLine, getContext, resolveVariantTag } from "./yamlContext.js";

// A representative, correctly-nested schema fragment reused across context tests.
const SCHEMA = `name: demo
entities:
  person:
    count: 3
    fields:
      age:
        generation_type: rule
        rule: normal
        mean: 40
    relations:
      manager:
        entity: person
`;

/** Offset of the character immediately after `marker` in `text`. */
function afterMarker(text, marker) {
  const index = text.indexOf(marker);
  if (index === -1) throw new Error(`marker not found: ${marker}`);
  return index + marker.length;
}

describe("parseLine", () => {
  it("classifies a mapping key line", () => {
    expect(parseLine("      age:")).toMatchObject({ indent: 6, key: "age", value: "" });
    expect(parseLine("        rule: normal")).toMatchObject({ indent: 8, key: "rule", value: "normal" });
  });

  it("keeps colons inside the value (datetimes)", () => {
    expect(parseLine("        start: 2024-01-01T00:00:00")).toMatchObject({
      key: "start",
      value: "2024-01-01T00:00:00",
    });
  });

  it("recognises a list-item mapping and offsets its indent past the dash", () => {
    const parsed = parseLine("      - relation: sender");
    expect(parsed.key).toBe("relation");
    expect(parsed.isListItem).toBe(true);
    expect(parsed.indent).toBe(8);
  });

  it("returns no key for blanks, comments, and bare list scalars", () => {
    expect(parseLine("")).toMatchObject({ key: null, blank: true });
    expect(parseLine("   # a comment")).toMatchObject({ key: null, blank: true });
    expect(parseLine("    - sender.full_name")).toMatchObject({ key: null, isListItem: true });
  });
});

describe("getContext value completion", () => {
  it("flags value context after generation_type:", () => {
    const ctx = getContext(SCHEMA, afterMarker(SCHEMA, "generation_type: "));
    expect(ctx.inValue).toBe(true);
    expect(ctx.currentKey).toBe("generation_type");
  });

  it("flags value context after rule:", () => {
    const ctx = getContext(SCHEMA, afterMarker(SCHEMA, "        rule: "));
    expect(ctx.inValue).toBe(true);
    expect(ctx.currentKey).toBe("rule");
  });
});

describe("getContext block resolution", () => {
  it("resolves the enclosing field variant and present sibling keys from a new child line", () => {
    // Cursor at the start of a fresh key line indented as a child of the `age` field.
    const withNewLine = SCHEMA.replace("        mean: 40\n", "        mean: 40\n        st");
    const ctx = getContext(withNewLine, withNewLine.indexOf("        st") + "        st".length);

    expect(ctx.parentKey).toBe("age");
    expect(ctx.chain.map((entry) => entry.key)).toEqual(["entities", "person", "fields", "age"]);
    expect(ctx.generationType).toBe("rule");
    expect(ctx.rule).toBe("normal");
    // Siblings already present in the block are surfaced so completion can skip them.
    expect(ctx.blockKeys).toEqual(expect.arrayContaining(["generation_type", "rule", "mean"]));
  });

  it("identifies a new-field position under fields:", () => {
    // A fresh, field-indented (6 spaces) line at the end of the fields block.
    const text =
      "name: demo\n" +
      "entities:\n" +
      "  person:\n" +
      "    count: 3\n" +
      "    fields:\n" +
      "      age:\n" +
      "        generation_type: faker\n" +
      "        provider: name\n" +
      "      ";
    const ctx = getContext(text, text.length);
    expect(ctx.parentKey).toBe("fields");
    expect(ctx.generationType).toBeNull();
  });

  it("identifies a new-entity position under entities:", () => {
    const trailing = `${SCHEMA}  `;
    const ctx = getContext(trailing, trailing.length);
    expect(ctx.parentKey).toBe("entities");
  });

  it("identifies a new-relation position under relations:", () => {
    const withNewLine = SCHEMA.replace(
      "      manager:\n        entity: person\n",
      "      manager:\n        entity: person\n      ",
    );
    const ctx = getContext(withNewLine, withNewLine.length);
    expect(ctx.parentKey).toBe("relations");
  });
});

describe("resolveVariantTag", () => {
  it("maps faker/llm directly and rule via its rule name", () => {
    expect(resolveVariantTag("faker", null)).toBe("faker");
    expect(resolveVariantTag("llm", null)).toBe("llm");
    expect(resolveVariantTag("rule", "categorical")).toBe("categorical");
  });

  it("uses the rule name even before generation_type is set, and null when undeterminable", () => {
    expect(resolveVariantTag(null, "normal")).toBe("normal");
    expect(resolveVariantTag("rule", null)).toBeNull();
    expect(resolveVariantTag(null, null)).toBeNull();
  });
});
