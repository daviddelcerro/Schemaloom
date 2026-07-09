// Colour and label per field generation_type. Kept in one place so the graph nodes and the
// legend never disagree. Values are plain hex (not Tailwind classes) so they can be used
// directly as SVG fill/stroke attributes; they mirror the --type-* tokens in index.css so
// the graph reads as part of the same dark design system.

// Node fill is the raised surface; the generation strategy is signalled by border colour.
const NODE_FILL = "#1b1f28";
const NODE_TEXT = "#e7e9ee";

export const GENERATION_TYPE_STYLES = {
  faker: { label: "faker", fill: NODE_FILL, stroke: "#67e8f9", text: NODE_TEXT },
  rule: { label: "rule", fill: NODE_FILL, stroke: "#fbbf24", text: NODE_TEXT },
  llm: { label: "llm", fill: NODE_FILL, stroke: "#c084fc", text: NODE_TEXT },
};

// Fallback for any unexpected/unknown generation_type, so the graph never breaks.
export const UNKNOWN_TYPE_STYLE = {
  label: "unknown",
  fill: NODE_FILL,
  stroke: "#626977",
  text: NODE_TEXT,
};

/**
 * @param {string} generationType
 * @returns {{label: string, fill: string, stroke: string, text: string}}
 */
export function styleForType(generationType) {
  return GENERATION_TYPE_STYLES[generationType] ?? UNKNOWN_TYPE_STYLE;
}
