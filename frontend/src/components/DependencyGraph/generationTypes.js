// Colour and label per field generation_type. Kept in one place so the graph nodes, the
// legend and the visual editor's badges never disagree. Values are plain hex (not Tailwind
// classes) so they can be used directly as SVG fill/stroke attributes; they mirror the
// --type-* tokens in index.css so the graph reads as part of the same dark design system.

// Node fill is the raised surface; the generation strategy is signalled by border colour.
const NODE_FILL = "#242b36";
const NODE_TEXT = "#e7eaf0";

export const GENERATION_TYPE_STYLES = {
  faker: {
    label: "faker",
    fill: NODE_FILL,
    stroke: "#5fb0a6",
    text: NODE_TEXT,
    badgeText: "#6fc0b5",
    badgeBg: "#173230",
  },
  rule: {
    label: "rule",
    fill: NODE_FILL,
    stroke: "#d0a24e",
    text: NODE_TEXT,
    badgeText: "#dcb160",
    badgeBg: "#2e2818",
  },
  llm: {
    label: "llm",
    fill: NODE_FILL,
    stroke: "#a88fd6",
    text: NODE_TEXT,
    badgeText: "#b6a0e0",
    badgeBg: "#241f33",
  },
};

// Fallback for any unexpected/unknown generation_type, so the graph never breaks.
export const UNKNOWN_TYPE_STYLE = {
  label: "unknown",
  fill: NODE_FILL,
  stroke: "#6b7484",
  text: NODE_TEXT,
  badgeText: "#9aa3b2",
  badgeBg: "#232a35",
};

// Graph edges/connectors — the --graph-line token, in hex for SVG attributes.
export const GRAPH_LINE = "#566072";

/**
 * @param {string} generationType
 * @returns {{label: string, fill: string, stroke: string, text: string, badgeText: string, badgeBg: string}}
 */
export function styleForType(generationType) {
  return GENERATION_TYPE_STYLES[generationType] ?? UNKNOWN_TYPE_STYLE;
}
