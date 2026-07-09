import { describe, it, expect } from "vitest";

import {
  readModel,
  hasComments,
  setFieldParam,
  setEntityCount,
  setFieldGenerationType,
  setFieldRule,
  addField,
  removeField,
  addEntity,
  renameEntity,
  renameField,
  coerceInput,
  valueToText,
  fieldBadge,
  fieldPreview,
} from "./schemaModel.js";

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

describe("readModel (YAML -> Visual)", () => {
  it("derives entities, fields, and per-field params from the text", () => {
    const model = readModel(SCHEMA);
    expect(model.ok).toBe(true);
    expect(model.name).toBe("demo");
    expect(model.entities).toHaveLength(1);

    const person = model.entities[0];
    expect(person.name).toBe("person");
    expect(person.count).toBe(3);
    expect(person.fields.map((f) => f.name)).toEqual(["full_name", "age"]);

    const age = person.fields[1];
    expect(age.generationType).toBe("rule");
    expect(age.rule).toBe("normal");
    // The report from /validate omits these params; only a real parse recovers them.
    expect(age.params.mean).toBe(40);
    expect(age.params.std).toBe(12);
  });

  it("reports a parse failure for invalid YAML instead of a broken half-model", () => {
    const model = readModel("name: demo\n  bad: : :\n");
    expect(model.ok).toBe(false);
    expect(typeof model.error).toBe("string");
  });
});

describe("mutations (Visual -> YAML)", () => {
  it("round-trips a param edit: parse -> edit -> serialise reflects the change", () => {
    const next = setFieldParam(SCHEMA, "person", "age", "mean", 50);
    expect(next).toContain("mean: 50");
    // The rest of the document is untouched.
    expect(next).toContain("std: 12");
    expect(next).toContain("provider: name");
    // And the edit is observable back through the model (full round trip).
    const age = readModel(next).entities[0].fields[1];
    expect(age.params.mean).toBe(50);
  });

  it("changes an entity count", () => {
    const next = setEntityCount(SCHEMA, "person", 25);
    expect(readModel(next).entities[0].count).toBe(25);
  });

  it("switching generation_type resets the field to that variant's default shape", () => {
    const next = setFieldGenerationType(SCHEMA, "person", "age", "faker");
    const age = readModel(next).entities[0].fields[1];
    expect(age.generationType).toBe("faker");
    expect(age.rule).toBeNull();
    expect(age.params.provider).toBe("name");
    // Old rule params are gone.
    expect(age.params.mean).toBeUndefined();
  });

  it("switching rule resets rule params", () => {
    const next = setFieldRule(SCHEMA, "person", "age", "uniform");
    const age = readModel(next).entities[0].fields[1];
    expect(age.rule).toBe("uniform");
    expect(age.params.low).toBe(0);
    expect(age.params.high).toBe(1);
    expect(age.params.mean).toBeUndefined();
  });

  it("adds and removes fields", () => {
    const added = addField(SCHEMA, "person", "email", "faker");
    expect(readModel(added).entities[0].fields.map((f) => f.name)).toContain("email");

    const removed = removeField(added, "person", "email");
    expect(readModel(removed).entities[0].fields.map((f) => f.name)).not.toContain("email");
  });

  it("adds an entity with a default field", () => {
    const next = addEntity(SCHEMA, "company");
    const model = readModel(next);
    expect(model.entities.map((e) => e.name)).toEqual(["person", "company"]);
    expect(model.entities[1].fields).toHaveLength(1);
  });
});

describe("comment preservation", () => {
  const COMMENTED = `name: demo
entities:
  person:
    count: 3   # headcount
    fields:
      age:
        generation_type: rule
        rule: normal
        mean: 40   # average age
        std: 12
`;

  it("detects comments", () => {
    expect(hasComments(COMMENTED)).toBe(true);
    expect(hasComments(SCHEMA)).toBe(false);
  });

  it("keeps unrelated comments when a different node is edited", () => {
    const next = setFieldParam(COMMENTED, "person", "age", "std", 15);
    expect(next).toContain("std: 15");
    expect(next).toContain("# headcount");
    expect(next).toContain("# average age");
  });

  it("does not mutate un-parseable YAML", () => {
    const broken = "name: demo\n  : : :\n";
    expect(setFieldParam(broken, "person", "age", "mean", 1)).toBe(broken);
  });
});

describe("coercion, badge, and preview helpers", () => {
  it("coerces inputs by catalog type", () => {
    expect(coerceInput("integer", "42")).toBe(42);
    expect(coerceInput("float", "1.5")).toBe(1.5);
    expect(coerceInput("boolean", "true")).toBe(true);
    expect(coerceInput("list", "a, b, c")).toEqual(["a", "b", "c"]);
    expect(coerceInput("list", "0.5, 0.5")).toEqual([0.5, 0.5]);
    // A non-numeric numeric entry is kept raw so validation can flag it.
    expect(coerceInput("integer", "abc")).toBe("abc");
  });

  it("renders values back to text", () => {
    expect(valueToText(["a", "b"])).toBe("a, b");
    expect(valueToText(40)).toBe("40");
    expect(valueToText(undefined)).toBe("");
  });

  it("builds scannable badges", () => {
    const model = readModel(SCHEMA);
    const [fullName, age] = model.entities[0].fields;
    expect(fieldBadge(fullName)).toEqual({ type: "faker", detail: "name" });
    expect(fieldBadge(age)).toEqual({ type: "rule", detail: "normal(40, 12)" });
  });

  it("builds an honest client-side preview line", () => {
    const age = readModel(SCHEMA).entities[0].fields[1];
    expect(fieldPreview(age)).toContain("normal(mean 40, std 12)");
  });
});

describe("renameEntity", () => {
  const RELATED = `name: demo
entities:
  person:
    count: 3
    fields:
      full_name:
        generation_type: faker
        provider: name
  message:
    count: 5
    relations:
      sender:
        entity: person
    fields:
      body:
        generation_type: llm
        prompt: hi
`;

  it("renames the entity key and keeps its fields", () => {
    const out = renameEntity(RELATED, "person", "people");
    const model = readModel(out);
    expect(model.entities.map((e) => e.name)).toEqual(["people", "message"]);
    expect(model.entities[0].fields.map((f) => f.name)).toEqual(["full_name"]);
  });

  it("cascades the new name to relations that targeted the old one", () => {
    const out = renameEntity(RELATED, "person", "people");
    const message = readModel(out).entities.find((e) => e.name === "message");
    expect(message.relations[0].entity).toBe("people");
  });

  it("is a no-op (unchanged text) for empty, unchanged, or duplicate names", () => {
    expect(renameEntity(RELATED, "person", "")).toBe(RELATED);
    expect(renameEntity(RELATED, "person", "person")).toBe(RELATED);
    expect(renameEntity(RELATED, "person", "message")).toBe(RELATED); // would clobber
  });

  it("preserves a comment on an untouched entity", () => {
    const withComment = `name: demo
entities:
  person: # the people
    count: 1
    fields:
      full_name:
        generation_type: faker
        provider: name
`;
    expect(renameEntity(withComment, "person", "people")).toContain("# the people");
  });
});

describe("renameField", () => {
  it("renames a field key and keeps its params", () => {
    const out = renameField(SCHEMA, "person", "age", "years");
    const person = readModel(out).entities[0];
    expect(person.fields.map((f) => f.name)).toEqual(["full_name", "years"]);
    const years = person.fields[1];
    expect(years.params.mean).toBe(40);
  });

  it("is a no-op for empty, unchanged, or duplicate names", () => {
    expect(renameField(SCHEMA, "person", "age", "")).toBe(SCHEMA);
    expect(renameField(SCHEMA, "person", "age", "age")).toBe(SCHEMA);
    expect(renameField(SCHEMA, "person", "age", "full_name")).toBe(SCHEMA); // would clobber
  });
});
