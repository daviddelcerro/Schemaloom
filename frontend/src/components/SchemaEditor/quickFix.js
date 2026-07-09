// Quick-fixes for validation errors, scoped to two pydantic error types only:
//
//   - literal_error: an invalid enum value (e.g. round: "nearset"). We parse the allowed
//     values out of the error's ctx.expected and offer the closest match as a replacement.
//   - missing: a required key absent from a field. We offer to insert it, but only when the
//     DSL catalog actually has a shape for that key in the field's resolved variant.
//
// No generic fixer: any other error type yields no action. Fixes apply as a SCOPED text
// transform — the target line is located via the error's entity/field/key path, never a
// blind global find/replace.
//
// CAVEAT (from schema-designer / phase 1): for a literal_error, ctx.expected is a
// HUMAN-FORMATTED string of single-quoted values, e.g. "'nearest', 'floor' or 'ceil'" — NOT
// a JSON array. parseExpectedLiterals() pulls the values out of the quotes accordingly.

import { parseLine, resolveVariantTag } from "./yamlContext.js";

/**
 * Extract the allowed literal values from a pydantic literal_error ctx.expected string.
 *
 * @param {*} expected  The ctx.expected value (a formatted string when present).
 * @returns {string[]}  The allowed values, in order; empty when nothing parses.
 */
export function parseExpectedLiterals(expected) {
  if (typeof expected !== "string") return [];
  const matches = expected.match(/'([^']*)'/g) || [];
  return matches.map((token) => token.slice(1, -1));
}

/**
 * Levenshtein edit distance between two short strings.
 * @param {string} a
 * @param {string} b
 * @returns {number}
 */
export function editDistance(a, b) {
  const rows = a.length + 1;
  const cols = b.length + 1;
  const dp = Array.from({ length: rows }, () => new Array(cols).fill(0));
  for (let i = 0; i < rows; i++) dp[i][0] = i;
  for (let j = 0; j < cols; j++) dp[0][j] = j;
  for (let i = 1; i < rows; i++) {
    for (let j = 1; j < cols; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return dp[rows - 1][cols - 1];
}

/**
 * Closest candidate to `input` by edit distance (first wins on a tie), or null if none.
 * @param {string} input
 * @param {string[]} candidates
 * @returns {?string}
 */
export function closestMatch(input, candidates) {
  let best = null;
  let bestDistance = Infinity;
  for (const candidate of candidates) {
    const distance = editDistance(input, candidate);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = candidate;
    }
  }
  return best;
}

function arraysEqual(a, b) {
  return a.length === b.length && a.every((value, index) => value === b[index]);
}

/**
 * Find the line where a dotted key path resolves, tracking a stack of enclosing keys.
 *
 * @param {string} content
 * @param {Array<string|null>} path  e.g. ["entities", "person", "fields", "age", "round"].
 * @returns {{lineIndex: number, indent: number, value: string} | null}
 */
export function findKeyLine(content, path) {
  if (path.some((segment) => segment == null)) return null;
  const lines = content.split("\n");
  const stack = [];
  for (let i = 0; i < lines.length; i++) {
    const parsed = parseLine(lines[i]);
    if (parsed.key == null || parsed.isListItem) continue;
    while (stack.length && stack[stack.length - 1].indent >= parsed.indent) stack.pop();
    stack.push({ key: parsed.key, indent: parsed.indent });
    if (arraysEqual(stack.map((entry) => entry.key), path)) {
      return { lineIndex: i, indent: parsed.indent, value: parsed.value ?? "" };
    }
  }
  return null;
}

/**
 * Read a field's generation_type/rule from the content by scanning its block.
 *
 * @param {string} content
 * @param {string} entity
 * @param {string} field
 * @returns {{generationType: ?string, rule: ?string}}
 */
export function resolveFieldVariant(content, entity, field) {
  const loc = findKeyLine(content, ["entities", entity, "fields", field]);
  if (!loc) return { generationType: null, rule: null };
  const lines = content.split("\n");
  let generationType = null;
  let rule = null;
  for (let i = loc.lineIndex + 1; i < lines.length; i++) {
    const parsed = parseLine(lines[i]);
    if (parsed.key == null) continue;
    if (parsed.indent <= loc.indent) break; // left the field block
    if (parsed.key === "generation_type") generationType = parsed.value || null;
    else if (parsed.key === "rule") rule = parsed.value || null;
  }
  return { generationType, rule };
}

function defaultForType(type) {
  switch (type) {
    case "integer":
      return "0";
    case "float":
      return "0.0";
    case "boolean":
      return "false";
    case "list":
      return "[]";
    case "datetime":
      return "2024-01-01T00:00:00";
    default:
      return '""';
  }
}

function literalFix(error) {
  if (typeof error.input !== "string") return null;
  const allowed = parseExpectedLiterals(error.ctx && error.ctx.expected);
  if (!allowed.length) return null;
  const suggestion = closestMatch(error.input, allowed);
  if (!suggestion || suggestion === error.input) return null;
  return {
    kind: "replace-value",
    label: `Did you mean '${suggestion}'?`,
    entity: error.entity,
    field: error.field,
    key: error.key,
    from: error.input,
    to: suggestion,
  };
}

function missingFix(error, content, catalog) {
  if (!error.key || !error.entity || !error.field) return null;
  const variant = resolveFieldVariant(content, error.entity, error.field);
  const tag = resolveVariantTag(variant.generationType, variant.rule);
  const entry = tag && catalog?.tags?.[tag];
  if (!entry) return null;
  const fieldDef = entry.fields.find((candidate) => candidate.name === error.key);
  if (!fieldDef) return null; // catalog has no shape for this key -> no action
  const value = defaultForType(fieldDef.type);
  return {
    kind: "insert-key",
    label: `Insert ${error.key}: ${value}`,
    entity: error.entity,
    field: error.field,
    key: error.key,
    insertValue: value,
  };
}

/**
 * Build a quick-fix descriptor for an error, or null if it is not one of the two fixable
 * cases (or the fix cannot be determined).
 *
 * @param {Object} error    A structured error record ({entity, field, key, type, input, ctx}).
 * @param {string} content  Current editor content (needed to resolve a missing key's variant).
 * @param {import("../../api/client.js").DslCatalog} [catalog]
 * @returns {Object|null}
 */
export function buildFix(error, content, catalog) {
  if (!error) return null;
  if (error.type === "literal_error") return literalFix(error);
  if (error.type === "missing") return missingFix(error, content, catalog);
  return null;
}

function applyReplaceValue(content, fix) {
  const loc = findKeyLine(content, ["entities", fix.entity, "fields", fix.field, fix.key]);
  if (!loc) return content;
  const lines = content.split("\n");
  const line = lines[loc.lineIndex];
  const colon = line.indexOf(":");
  if (colon === -1) return content;
  const head = line.slice(0, colon + 1);
  const tail = line.slice(colon + 1).replace(fix.from, fix.to);
  lines[loc.lineIndex] = head + tail;
  return lines.join("\n");
}

function applyInsertKey(content, fix) {
  const loc = findKeyLine(content, ["entities", fix.entity, "fields", fix.field]);
  if (!loc) return content;
  const lines = content.split("\n");
  const childIndent = loc.indent + 2;
  // Insert after the field block's existing children, preserving their order.
  let insertAt = loc.lineIndex + 1;
  for (let i = loc.lineIndex + 1; i < lines.length; i++) {
    const parsed = parseLine(lines[i]);
    if (parsed.blank) continue;
    if (parsed.key == null) {
      insertAt = i + 1; // scalar / list-item child line
      continue;
    }
    if (parsed.indent <= loc.indent) break; // next sibling / left the block
    insertAt = i + 1;
  }
  const newLine = " ".repeat(childIndent) + `${fix.key}: ${fix.insertValue}`;
  lines.splice(insertAt, 0, newLine);
  return lines.join("\n");
}

/**
 * Apply a quick-fix descriptor to the content, returning the new content.
 *
 * @param {string} content
 * @param {Object} fix  A descriptor from {@link buildFix}.
 * @returns {string}
 */
export function applyFix(content, fix) {
  if (!fix) return content;
  if (fix.kind === "replace-value") return applyReplaceValue(content, fix);
  if (fix.kind === "insert-key") return applyInsertKey(content, fix);
  return content;
}
