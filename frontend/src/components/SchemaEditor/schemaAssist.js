// Catalog-driven assisted editing for the schema editor: autocomplete, snippets, and hover.
//
// Everything here reads the /schema/dsl catalog (never a hand-transcribed copy) and the
// line-scanning heuristic in yamlContext.js. The CodeMirror wiring (buildSchemaExtensions,
// insertSnippet) is thin; the decision logic is exported as pure functions (schemaCompletions,
// schemaKeyDoc) so it is unit-testable without a live editor.
//
// @codemirror/autocomplete and @codemirror/view are peer packages of the codemirror stack
// this app already depends on (@uiw/react-codemirror + @codemirror/lang-yaml); they resolve
// transitively from node_modules.

import { autocompletion, snippetCompletion } from "@codemirror/autocomplete";
import { hoverTooltip } from "@codemirror/view";

import { getContext, parseLine, resolveVariantTag } from "./yamlContext.js";

const GENERATION_TYPE_VALUES = ["faker", "rule", "llm"];

// Snippet templates. Continuation lines are indented RELATIVE to the first line (2-space
// steps); CodeMirror prepends the current line's indentation on insert, so a field snippet
// dropped at a field-name position lands its children at the right absolute depth. `${n:...}`
// are tab-stops the user fills; `${0}` (implicit) is the final cursor.
export const SNIPPETS = {
  entity: [
    "${1:entity_name}:",
    "  count: ${2:100}",
    "  fields:",
    "    ${3:field_name}:",
    "      generation_type: faker",
    "      provider: ${4:name}",
  ].join("\n"),
  fieldFaker: ["${1:field_name}:", "  generation_type: faker", "  provider: ${2:name}"].join(
    "\n",
  ),
  fieldRule: ["${1:field_name}:", "  generation_type: rule", "  rule: ${2:normal}"].join("\n"),
  fieldLlm: [
    "${1:field_name}:",
    "  generation_type: llm",
    "  prompt: ${2:Write a short description.}",
    "  context:",
    "    - ${3:field_reference}",
  ].join("\n"),
  relation: ["${1:relation_name}:", "  entity: ${2:target_entity}"].join("\n"),
};

/**
 * Rule discriminator names from the catalog (every tag that is not faker/llm).
 * @param {import("../../api/client.js").DslCatalog} [catalog]
 * @returns {string[]}
 */
export function ruleNamesFromCatalog(catalog) {
  if (!catalog?.tags) return [];
  return Object.keys(catalog.tags).filter((tag) => tag !== "faker" && tag !== "llm");
}

function valueOptions(values) {
  return values.map((value) => ({ label: value, type: "enum", apply: value }));
}

function fieldKeyOptions(catalog, tag, present) {
  const entry = catalog?.tags?.[tag];
  if (!entry) return [];
  return entry.fields
    .filter((field) => field.name !== "generation_type" && field.name !== "rule")
    .filter((field) => !present.has(field.name))
    .map((field) => ({
      label: field.name,
      type: "property",
      apply: `${field.name}: `,
      info: field.description || undefined,
    }));
}

function fieldSnippetOptions() {
  return [
    snippetCompletion(SNIPPETS.fieldFaker, { label: "field: faker", type: "text", detail: "snippet" }),
    snippetCompletion(SNIPPETS.fieldRule, { label: "field: rule", type: "text", detail: "snippet" }),
    snippetCompletion(SNIPPETS.fieldLlm, { label: "field: llm", type: "text", detail: "snippet" }),
  ];
}

function wordStart(text, pos) {
  const before = text.slice(0, pos);
  const match = /[\w.-]*$/.exec(before);
  return pos - (match ? match[0].length : 0);
}

/**
 * Compute completions at a cursor position from the catalog and the surrounding YAML.
 *
 * @param {import("../../api/client.js").DslCatalog} [catalog]
 * @param {string} text
 * @param {number} pos
 * @returns {{from: number, options: Object[]} | null}
 */
export function schemaCompletions(catalog, text, pos) {
  const ctx = getContext(text, pos);
  const from = wordStart(text, pos);

  // Value completion: after `generation_type:` / `rule:`.
  if (ctx.inValue) {
    if (ctx.currentKey === "generation_type") {
      return { from, options: valueOptions(GENERATION_TYPE_VALUES) };
    }
    if (ctx.currentKey === "rule") {
      const names = ruleNamesFromCatalog(catalog);
      return names.length ? { from, options: valueOptions(names) } : null;
    }
    return null;
  }

  // Inside a field-definition block whose variant is already pinned: suggest its remaining
  // field keys (skipping ones already present).
  const tag = resolveVariantTag(ctx.generationType, ctx.rule);
  if (tag) {
    const options = fieldKeyOptions(catalog, tag, new Set(ctx.blockKeys));
    return options.length ? { from, options } : null;
  }

  // Structural snippet positions (do not need the catalog).
  if (ctx.parentKey === "fields") return { from, options: fieldSnippetOptions() };
  if (ctx.parentKey === "relations") {
    return { from, options: [snippetCompletion(SNIPPETS.relation, { label: "relation", type: "text", detail: "snippet" })] };
  }
  if (ctx.parentKey === "entities") {
    return { from, options: [snippetCompletion(SNIPPETS.entity, { label: "entity", type: "text", detail: "snippet" })] };
  }
  return null;
}

function describeKey(catalog, ctx, key) {
  const tag = resolveVariantTag(ctx.generationType, ctx.rule);
  const entry = tag && catalog?.tags?.[tag];
  if (!entry) return null;
  const field = entry.fields.find((candidate) => candidate.name === key);
  // A null description (rule discriminators / rule members, per the catalog) yields no tooltip.
  return field && field.description ? field.description : null;
}

/**
 * Resolve the DSL documentation for the key under a cursor position, if any.
 *
 * @param {import("../../api/client.js").DslCatalog} [catalog]
 * @param {string} text
 * @param {number} pos
 * @returns {{description: string, from: number, to: number} | null}
 */
export function schemaKeyDoc(catalog, text, pos) {
  const lineStart = text.lastIndexOf("\n", pos - 1) + 1;
  let lineEnd = text.indexOf("\n", pos);
  if (lineEnd === -1) lineEnd = text.length;
  const lineText = text.slice(lineStart, lineEnd);

  const parsed = parseLine(lineText);
  if (parsed.key == null) return null;

  const keyOffset = lineText.indexOf(parsed.key);
  const from = lineStart + keyOffset;
  const to = from + parsed.key.length;
  if (pos < from || pos > to) return null; // hovering the value, not the key

  const ctx = getContext(text, from);
  const description = describeKey(catalog, ctx, parsed.key);
  if (!description) return null;
  return { description, from, to };
}

/**
 * Insert a snippet at the current selection, reusing CodeMirror's snippet machinery so the
 * inserted tab-stops are navigable with Tab.
 *
 * @param {import("@codemirror/view").EditorView} view
 * @param {string} template
 */
export function insertSnippet(view, template) {
  if (!view) return;
  const { from, to } = view.state.selection.main;
  const completion = snippetCompletion(template, { label: "snippet" });
  completion.apply(view, completion, from, to);
  view.focus();
}

/**
 * Build the CodeMirror extensions (autocomplete + hover) bound to a catalog.
 *
 * @param {import("../../api/client.js").DslCatalog} [catalog]
 * @returns {import("@codemirror/state").Extension[]}
 */
export function buildSchemaExtensions(catalog) {
  const completionSource = (context) =>
    schemaCompletions(catalog, context.state.doc.toString(), context.pos);

  const hover = hoverTooltip((view, pos) => {
    const hit = schemaKeyDoc(catalog, view.state.doc.toString(), pos);
    if (!hit) return null;
    return {
      pos: hit.from,
      end: hit.to,
      above: true,
      create() {
        const dom = document.createElement("div");
        dom.className = "cm-schema-hover";
        dom.textContent = hit.description;
        return { dom };
      },
    };
  });

  return [autocompletion({ override: [completionSource] }), hover];
}
