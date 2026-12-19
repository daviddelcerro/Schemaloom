// Parse / read / patch / serialise layer for the Visual schema editor.
//
// SYNC DESIGN: the canonical source of truth is the YAML *text* (owned by SchemaEditor). The
// Visual view is derived from it by parsing, and every Visual edit is applied as a targeted
// mutation of a parsed `yaml` Document which is then re-emitted to text. Because we mutate the
// same Document that carries the file's comments, comments and formatting on untouched nodes
// survive the round-trip (see the round-trip tests). This is why we use `yaml` (its Document /
// CST model) rather than js-yaml, which would discard comments on load.
//
// Every mutation helper takes the current text and returns new text; none holds state. Invalid
// YAML is left untouched (the Visual view refuses to render a broken half-form and points the
// user back to the YAML escape hatch instead).

import { parseDocument } from "yaml";

const RULE_TAGS = new Set(["normal", "uniform", "categorical", "datetime_distribution", "derived"]);

/**
 * Default body for a field of a given generation type (and rule), matching the YAML snippet
 * shapes so Visual "Add"/type-switch produces the same minimal valid field the snippets do.
 *
 * @param {string} generationType  "faker" | "rule" | "llm".
 * @param {string} [rule]          Rule name when generationType is "rule".
 * @returns {Object}
 */
export function defaultFieldBody(generationType, rule = "normal") {
  if (generationType === "faker") return { generation_type: "faker", provider: "name" };
  if (generationType === "llm") {
    return { generation_type: "llm", prompt: "Write a short description.", context: ["field_name"] };
  }
  return { generation_type: "rule", ...defaultRuleParams(rule) };
}

function defaultRuleParams(rule) {
  switch (rule) {
    case "uniform":
      return { rule: "uniform", low: 0, high: 1 };
    case "categorical":
      return { rule: "categorical", choices: ["a", "b"], weights: [0.5, 0.5] };
    case "datetime_distribution":
      return {
        rule: "datetime_distribution",
        start: "2024-01-01T00:00:00",
        end: "2024-12-31T23:59:59",
      };
    case "derived":
      return { rule: "derived", formula: "field_name" };
    case "normal":
    default:
      return { rule: "normal", mean: 0, std: 1 };
  }
}

/**
 * Detect whether the text contains YAML comments, so the caller can warn once that a Visual
 * edit re-emits YAML (comments on/near a changed node may not survive).
 *
 * @param {string} text
 * @returns {boolean}
 */
export function hasComments(text) {
  // A pragmatic scan: a `#` that starts a line or follows whitespace begins a comment. It may
  // over-detect a `#` inside a quoted scalar (rare in schemas) — over-warning is the safe side.
  return /(^|\s)#/m.test(text ?? "");
}

/**
 * Read a render model from YAML text.
 *
 * @param {string} text
 * @returns {{ok: true, name: *, seed: *, entities: Object[], hasComments: boolean} | {ok: false, error: string}}
 */
export function readModel(text) {
  const doc = parseDocument(text ?? "");
  if (doc.errors && doc.errors.length) {
    return { ok: false, error: doc.errors[0].message };
  }
  let js;
  try {
    js = doc.toJS() ?? {};
  } catch (err) {
    return { ok: false, error: String(err?.message ?? err) };
  }
  if (js === null || typeof js !== "object") {
    return { ok: false, error: "Schema must be a mapping at the top level." };
  }

  const entitiesObj = isPlainObject(js.entities) ? js.entities : {};
  const entities = Object.entries(entitiesObj).map(([name, def]) => {
    const fieldsObj = isPlainObject(def?.fields) ? def.fields : {};
    const relationsObj = isPlainObject(def?.relations) ? def.relations : {};
    return {
      name,
      count: def?.count,
      relations: Object.entries(relationsObj).map(([rname, rel]) => ({
        name: rname,
        entity: rel?.entity,
        constraint: rel?.constraint,
      })),
      fields: Object.entries(fieldsObj).map(([fname, field]) => ({
        name: fname,
        generationType: field?.generation_type ?? null,
        rule: field?.rule ?? null,
        params: isPlainObject(field) ? field : {},
      })),
    };
  });

  return { ok: true, name: js.name, seed: js.seed, entities, hasComments: hasComments(text) };
}

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function withDoc(text, mutate) {
  const doc = parseDocument(text ?? "");
  if (doc.errors && doc.errors.length) return text; // never mutate un-parseable YAML
  mutate(doc);
  return String(doc);
}

function setNode(doc, path, value) {
  if (value !== null && typeof value === "object") {
    doc.setIn(path, doc.createNode(value));
  } else {
    doc.setIn(path, value);
  }
}

// --- Mutations (text -> text) -------------------------------------------------------------

/** Set a single field parameter (mean, provider, prompt, from, ...). */
export function setFieldParam(text, entity, field, key, value) {
  return withDoc(text, (doc) => setNode(doc, ["entities", entity, "fields", field, key], value));
}

/** Set an entity's row count. */
export function setEntityCount(text, entity, count) {
  return withDoc(text, (doc) => doc.setIn(["entities", entity, "count"], count));
}

/** Replace a field with the default body for a new generation type (resets its params). */
export function setFieldGenerationType(text, entity, field, generationType) {
  return withDoc(text, (doc) =>
    setNode(doc, ["entities", entity, "fields", field], defaultFieldBody(generationType)),
  );
}

/** Replace a rule field with the default body for a new rule (resets rule params). */
export function setFieldRule(text, entity, field, rule) {
  return withDoc(text, (doc) =>
    setNode(doc, ["entities", entity, "fields", field], defaultFieldBody("rule", rule)),
  );
}

/** Add a new field (default faker shape) to an entity. */
export function addField(text, entity, fieldName, generationType = "faker") {
  return withDoc(text, (doc) =>
    setNode(doc, ["entities", entity, "fields", fieldName], defaultFieldBody(generationType)),
  );
}

/** Remove a field from an entity. */
export function removeField(text, entity, field) {
  return withDoc(text, (doc) => doc.deleteIn(["entities", entity, "fields", field]));
}

/** Add a new entity with one default field. */
export function addEntity(text, entityName) {
  return withDoc(text, (doc) =>
    setNode(doc, ["entities", entityName], {
      count: 100,
      fields: { new_field: defaultFieldBody("faker") },
    }),
  );
}

/**
 * Rename an entity, keeping its definition (fields/relations/comments) in place and cascading
 * the new name to every relation that targeted the old one, so references don't break.
 *
 * A no-op (returns the text unchanged) when the new name is empty, equal to the old name, or
 * already taken by another entity — the caller can detect this by identity to reset its input.
 */
export function renameEntity(text, oldName, newName) {
  const next = String(newName ?? "").trim();
  if (!next || next === oldName) return text;
  return withDoc(text, (doc) => {
    const entities = doc.getIn(["entities"], true);
    if (!entities || !entities.items) return;
    if (entities.items.some((pair) => keyText(pair) === next)) return; // don't clobber
    const target = entities.items.find((pair) => keyText(pair) === oldName);
    if (!target) return;
    // Rename the key node in place so the value (and its comments/position) survive.
    if (target.key && typeof target.key === "object" && "value" in target.key) {
      target.key.value = next;
    } else {
      target.key = doc.createNode(next);
    }
    // Cascade: any relation pointing at the old entity name now points at the new one.
    for (const entPair of entities.items) {
      const relations = entPair.value?.get?.("relations", true);
      if (!relations || !relations.items) continue;
      for (const relPair of relations.items) {
        const relMap = relPair.value;
        if (relMap?.get && relMap.get("entity") === oldName) relMap.set("entity", next);
      }
    }
  });
}

function keyText(pair) {
  const k = pair?.key;
  return k && typeof k === "object" && "value" in k ? k.value : k;
}

/**
 * Rename a field within an entity, keeping its body (params/comments) in place.
 *
 * A no-op (returns the text unchanged) when the new name is empty, unchanged, or already used
 * by a sibling field. Field references inside `context`/`from` arrays are NOT cascaded — a
 * rename of a referenced field leaves a stale reference that validation flags.
 * ponytail: no reference cascade; add it if renaming referenced fields becomes common.
 */
export function renameField(text, entity, oldName, newName) {
  const next = String(newName ?? "").trim();
  if (!next || next === oldName) return text;
  return withDoc(text, (doc) => {
    const fields = doc.getIn(["entities", entity, "fields"], true);
    if (!fields || !fields.items) return;
    if (fields.items.some((pair) => keyText(pair) === next)) return; // don't clobber a sibling
    const target = fields.items.find((pair) => keyText(pair) === oldName);
    if (!target) return;
    if (target.key && typeof target.key === "object" && "value" in target.key) {
      target.key.value = next;
    } else {
      target.key = doc.createNode(next);
    }
  });
}

/** Add a relation from an entity to a target entity. */
export function addRelation(text, entity, relationName, targetEntity) {
  return withDoc(text, (doc) =>
    setNode(doc, ["entities", entity, "relations", relationName], { entity: targetEntity }),
  );
}

// --- Value coercion & presentation --------------------------------------------------------

/**
 * Coerce a raw form input into the value stored in YAML, driven by the catalog field type.
 * A non-numeric entry for a numeric field is kept as the raw string so validation surfaces it,
 * rather than being silently zeroed.
 *
 * @param {string} type  Catalog type ("string"|"integer"|"float"|"boolean"|"list"|"datetime").
 * @param {*} raw
 * @returns {*}
 */
export function coerceInput(type, raw) {
  if (type === "integer") {
    const n = Number(raw);
    return String(raw).trim() !== "" && Number.isFinite(n) ? Math.trunc(n) : raw;
  }
  if (type === "float") {
    const n = Number(raw);
    return String(raw).trim() !== "" && Number.isFinite(n) ? n : raw;
  }
  if (type === "boolean") return raw === true || raw === "true";
  if (type === "list") return coerceList(raw);
  return raw; // string, datetime
}

function coerceList(raw) {
  if (Array.isArray(raw)) return raw;
  const items = String(raw)
    .split(",")
    .map((part) => part.trim())
    .filter((part) => part.length > 0);
  const asNumbers = items.map(Number);
  if (items.length > 0 && asNumbers.every((n) => Number.isFinite(n))) return asNumbers;
  return items;
}

/** Render a stored value back into a text-input string. */
export function valueToText(value) {
  if (value === undefined || value === null) return "";
  if (Array.isArray(value)) return value.join(", ");
  return String(value);
}

function fmt(value) {
  return value === undefined || value === null ? "?" : String(value);
}

/**
 * Scannable summary badge for a field: its generation type and a short detail.
 * @param {Object} field  A field from {@link readModel}.
 * @returns {{type: string, detail: string}}
 */
export function fieldBadge(field) {
  const gt = field.generationType;
  const p = field.params ?? {};
  if (gt === "faker") return { type: "faker", detail: fmt(p.provider) };
  if (gt === "llm") return { type: "llm", detail: "prompt" };
  if (gt === "rule") {
    switch (field.rule) {
      case "normal":
        return { type: "rule", detail: `normal(${fmt(p.mean)}, ${fmt(p.std)})` };
      case "uniform":
        return { type: "rule", detail: `uniform(${fmt(p.low)}, ${fmt(p.high)})` };
      case "categorical":
        return { type: "rule", detail: "categorical" };
      case "datetime_distribution":
        return { type: "rule", detail: "datetime" };
      case "derived":
        return { type: "rule", detail: "derived" };
      default:
        return { type: "rule", detail: fmt(field.rule) };
    }
  }
  return { type: gt ?? "?", detail: "?" };
}

/**
 * A client-side, honest example line for a field (NO backend). Derived from the field's own
 * declared parameters; it describes the distribution rather than inventing generated values.
 *
 * @param {Object} field
 * @returns {string}
 */
export function fieldPreview(field) {
  const gt = field.generationType;
  const p = field.params ?? {};
  if (gt === "faker") return `Faker "${fmt(p.provider)}" values`;
  if (gt === "llm") return "LLM text generated from the prompt";
  if (gt === "rule") {
    switch (field.rule) {
      case "normal":
        return `sampled from normal(mean ${fmt(p.mean)}, std ${fmt(p.std)})`;
      case "uniform":
        return `sampled from uniform [${fmt(p.low)}, ${fmt(p.high)})`;
      case "categorical":
        return `one of ${Array.isArray(p.choices) ? p.choices.join(", ") : "?"}`;
      case "datetime_distribution":
        return `a timestamp between ${fmt(p.start)} and ${fmt(p.end)}`;
      case "derived":
        if (p.formula) return `computed as ${p.formula}`;
        return `derived from ${Array.isArray(p.from) ? p.from.join(", ") : fmt(p.from)}`;
      default:
        return "a rule-generated value";
    }
  }
  return "a generated value";
}

export { RULE_TAGS };
