// Line-scanning YAML context heuristic for the schema editor.
//
// This is deliberately NOT a real YAML parser. CodeMirror 6 gives us a token stream but no
// YAML AST, and building/porting one was out of scope (CM6 over Monaco was a deliberate
// footprint choice). The assisted-editing features (autocomplete, hover, quick-fix) only
// need enough structure for the FIXED schema DSL shape: which enclosing mapping keys a line
// sits under, which sibling keys are already present, and the block's generation_type/rule.
//
// The whole heuristic is: classify each line by its indentation and (if it is a mapping key)
// its key/value, then reconstruct the enclosing chain by scanning upward through strictly
// smaller indentation. It is O(lines) and entirely contained in this module, so it can be
// swapped for a real parser later without touching the completion or hover sources — they
// consume only getContext()/resolveVariantTag() from here.

/**
 * Classify a single raw line.
 *
 * @param {string} rawLine
 * @returns {{indent: number, key: (string|null), value: (string|null), isListItem: boolean, blank: boolean}}
 *   `indent` is the column at which the key (or content) begins. `key`/`value` are set only
 *   for mapping-key lines (`key: value`), including a `- key: value` list-item mapping.
 */
export function parseLine(rawLine) {
  const line = rawLine ?? "";
  const indent = (/^[ ]*/.exec(line)?.[0].length) ?? 0;
  const trimmed = line.trim();
  if (trimmed === "" || trimmed.startsWith("#")) {
    return { indent, key: null, value: null, isListItem: false, blank: true };
  }
  // Optional leading "- " list dash, then a key up to the first ": " (or ":" at EOL).
  const m = /^([ ]*)(-[ ]+)?([^\s#:][^:]*?)[ ]*:(?=[ ]|$)(.*)$/.exec(line);
  if (m) {
    const keyIndent = m[1].length + (m[2] ? m[2].length : 0);
    return {
      indent: keyIndent,
      key: m[3].trim(),
      value: m[4].trim(),
      isListItem: Boolean(m[2]),
      blank: false,
    };
  }
  // A scalar or a bare list item (e.g. "- sender.full_name"): content, but not a mapping key.
  return { indent, key: null, value: null, isListItem: trimmed.startsWith("-"), blank: false };
}

/**
 * @typedef {Object} YamlContext
 * @property {number} lineIndex        Zero-based line the cursor is on.
 * @property {number} col              Cursor column within that line.
 * @property {number} lineIndent       Leading whitespace on the cursor's line.
 * @property {boolean} inValue         True when the cursor is to the right of a `key:` colon.
 * @property {?string} currentKey      The key on the cursor's line (for value completion), or null.
 * @property {Array<{key: string, indent: number}>} chain  Enclosing keys, outermost first.
 * @property {?string} parentKey       Immediate enclosing key (e.g. "fields"), or null at top level.
 * @property {?string} grandparentKey
 * @property {string[]} blockKeys      Sibling keys present in the cursor's mapping block.
 * @property {Object.<string, string>} block  Sibling key -> scalar value in that block.
 * @property {?string} generationType  Resolved generation_type of the block, or null.
 * @property {?string} rule            Resolved rule of the block, or null.
 */

/**
 * Reconstruct the editing context at a cursor position by scanning lines.
 *
 * @param {string} text  Full editor content.
 * @param {number} pos   Cursor offset into `text`.
 * @returns {YamlContext}
 */
export function getContext(text, pos) {
  const clamped = Math.max(0, Math.min(pos, text.length));
  const before = text.slice(0, clamped);
  const lineIndex = before.split("\n").length - 1;
  const lineStart = before.lastIndexOf("\n") + 1;
  const col = clamped - lineStart;

  const lines = text.split("\n");
  const currentLine = lines[lineIndex] ?? "";
  const parsedCurrent = parseLine(currentLine);
  const lineIndent = (/^[ ]*/.exec(currentLine)?.[0].length) ?? 0;

  // Value context: the cursor sits past the first colon of a key line (typing the value).
  const colonIdx = currentLine.indexOf(":");
  const inValue = parsedCurrent.key != null && colonIdx >= 0 && col > colonIdx;

  // Enclosing key chain: the nearest key line strictly less-indented is the parent, then its
  // parent, and so on up to the root.
  const chain = [];
  let need = lineIndent;
  for (let i = lineIndex - 1; i >= 0; i--) {
    const p = parseLine(lines[i]);
    if (p.key == null) continue;
    if (p.indent < need) {
      chain.unshift({ key: p.key, indent: p.indent });
      need = p.indent;
      if (need === 0) break;
    }
  }

  // Sibling keys (and their scalar values) sharing the cursor's mapping block. Scan out in
  // both directions, stopping when indentation drops below the block (the parent boundary).
  const block = {};
  const blockKeys = [];
  const collect = (p) => {
    if (blockKeys.includes(p.key)) return;
    blockKeys.push(p.key);
    block[p.key] = p.value ?? "";
  };
  for (let i = lineIndex - 1; i >= 0; i--) {
    const p = parseLine(lines[i]);
    if (p.key == null) continue;
    if (p.indent < lineIndent) break;
    if (p.indent === lineIndent) collect(p);
  }
  for (let i = lineIndex + 1; i < lines.length; i++) {
    const p = parseLine(lines[i]);
    if (p.key == null) continue;
    if (p.indent < lineIndent) break;
    if (p.indent === lineIndent) collect(p);
  }
  // Include the cursor's own key line so hover over `generation_type` can resolve the block.
  if (parsedCurrent.key != null && parsedCurrent.indent === lineIndent) collect(parsedCurrent);

  const generationType = block["generation_type"] ? block["generation_type"] : null;
  const rule = block["rule"] ? block["rule"] : null;

  return {
    lineIndex,
    col,
    lineIndent,
    inValue,
    currentKey: parsedCurrent.key,
    chain,
    parentKey: chain.length ? chain[chain.length - 1].key : null,
    grandparentKey: chain.length >= 2 ? chain[chain.length - 2].key : null,
    blockKeys,
    block,
    generationType,
    rule,
  };
}

/**
 * Map a block's generation_type/rule onto the catalog discriminator tag it corresponds to.
 *
 * @param {?string} generationType
 * @param {?string} rule
 * @returns {?string}  The tag ("faker"|"llm"|"normal"|...), or null if not yet determinable.
 */
export function resolveVariantTag(generationType, rule) {
  if (generationType === "faker") return "faker";
  if (generationType === "llm") return "llm";
  if (generationType === "rule") return rule || null;
  // A rule chosen before generation_type still pins the variant.
  if (rule) return rule;
  return null;
}
