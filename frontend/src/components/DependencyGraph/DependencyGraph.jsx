import { useState } from "react";

import { GRAPH_LINE, styleForType } from "./generationTypes.js";

// The graph is DOM, not a drawing: entity nodes are full-width buttons stacked in generation
// order, and field nodes are full-width cards chained by connectors. Only the relation arrows
// are SVG, in a narrow gutter down the right-hand side — a curve is the one thing HTML cannot
// draw. This is why the nodes fill the lane instead of floating in a scaled-up canvas, and why
// the node text is real text (selectable, and it wraps rather than overflowing a fixed box).
//
// The arrow geometry needs to know where each node's centre is, so node height and gap are fixed
// constants applied to the buttons — the one coupling between the two halves.

const NODE_H = 58;
const NODE_GAP = 20;
const ARROW_GUTTER = 50;

/**
 * @param {Object} props
 * @param {(import("../../api/client.js").ValidationReport | null)} props.report
 *   The last successful validation report, or `null` before the first success / after a
 *   failure (renders a neutral placeholder).
 */
export default function DependencyGraph({ report }) {
  const [selectedEntity, setSelectedEntity] = useState(null);

  if (!report) {
    return (
      <section
        aria-label="Dependency graph"
        className="flex min-h-[200px] items-center justify-center rounded-lg border border-dashed border-line bg-surface p-6 text-center text-body text-ink-tertiary"
      >
        Validate a schema to see its entity and field dependency graph.
      </section>
    );
  }

  const selected = selectedEntity && report.entities[selectedEntity] ? selectedEntity : null;

  return (
    <section aria-label="Dependency graph" className="flex flex-col gap-[18px]">
      <div className="rounded-lg border border-line bg-surface p-5">
        <p className="text-caption font-semibold uppercase tracking-wider text-ink-tertiary">
          Dependency graph
        </p>
        <p className="mb-4 text-caption text-ink-tertiary">
          Click an entity to see its field-level generation order.
        </p>
        <EntityGraph
          report={report}
          selected={selected}
          onSelect={(name) => setSelectedEntity(name === selected ? null : name)}
        />
      </div>

      {selected && (
        <div className="rounded-lg border border-line bg-surface p-5">
          <p className="mb-3 text-caption font-semibold uppercase tracking-wider text-ink-tertiary">
            Fields of <span className="font-mono text-ink-code">{selected}</span>
          </p>
          <FieldGraph entity={report.entities[selected]} entityName={selected} />
        </div>
      )}
    </section>
  );
}

function EntityGraph({ report, selected, onSelect }) {
  const order = report.entity_order;
  const index = new Map(order.map((name, i) => [name, i]));
  const centre = (i) => i * (NODE_H + NODE_GAP) + NODE_H / 2;
  const height = order.length * NODE_H + (order.length - 1) * NODE_GAP;

  // Relation edges: each relation points from the owning entity to its target entity.
  const edges = [];
  for (const name of order) {
    for (const rel of Object.values(report.entities[name].relations ?? {})) {
      if (index.has(rel.entity)) edges.push({ from: index.get(name), to: index.get(rel.entity) });
    }
  }

  return (
    <div className="relative" style={{ paddingRight: ARROW_GUTTER }}>
      <ul aria-label="Entity generation order" className="flex flex-col" style={{ gap: NODE_GAP }}>
        {order.map((name, i) => {
          const isSelected = name === selected;
          return (
            <li key={name}>
              <button
                type="button"
                aria-label={`entity ${name}`}
                aria-pressed={isSelected}
                onClick={() => onSelect(name)}
                style={{ height: NODE_H }}
                className={`flex w-full items-center gap-3 rounded-xl border-[1.5px] px-4 text-left shadow-sm transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus ${
                  isSelected
                    ? "border-line-selected bg-surface-selected shadow-md"
                    : "border-line-strong bg-surface-raised hover:brightness-110"
                }`}
              >
                <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-accent font-mono text-[11px] text-ink-on-accent">
                  {String(i + 1).padStart(2, "0")}
                </span>
                <span className="min-w-0 truncate font-mono text-[15px] font-semibold text-ink-primary">
                  {name}
                </span>
              </button>
            </li>
          );
        })}
      </ul>

      {edges.length > 0 && (
        <svg
          aria-hidden="true"
          width={ARROW_GUTTER}
          height={height}
          viewBox={`0 0 ${ARROW_GUTTER} ${height}`}
          className="absolute right-0 top-0"
        >
          {edges.map(({ from, to }, i) => {
            const y1 = centre(from);
            const y2 = centre(to);
            const bow = ARROW_GUTTER - 12;
            // The head is drawn as its own little triangle rather than an SVG marker: a marker
            // is scaled by the stroke width and auto-rotated to the tangent, which at 1.5px on a
            // curve this shallow renders as an almost invisible sliver.
            const tip = to < from ? -1 : 1;
            return (
              <g key={i} stroke={GRAPH_LINE} fill={GRAPH_LINE}>
                <path
                  d={`M 6 ${y1} C ${bow} ${y1}, ${bow} ${y2}, 10 ${y2}`}
                  fill="none"
                  strokeWidth="1.5"
                />
                <path d={`M 10 ${y2} l 7 ${-3 * tip} l -3 ${7 * tip} z`} strokeWidth="0" />
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

// The chain follows the server's field_order (generation order). The /validate payload exposes
// the order but not per-field edges, so this shows generation flow rather than exact dependency
// edges.
function FieldGraph({ entity, entityName }) {
  return (
    <ul aria-label={`Fields of ${entityName}`} className="flex flex-col">
      {entity.field_order.map((name, i) => {
        const info = entity.fields[name] ?? { generation_type: "unknown" };
        const style = styleForType(info.generation_type);
        return (
          <li key={name}>
            {i > 0 && <Connector />}
            <div
              className="flex items-center justify-between gap-3 rounded-[11px] border-[1.5px] bg-surface-raised px-[18px] py-[14px] shadow-sm"
              style={{ borderColor: style.stroke }}
            >
              <span className="min-w-0 truncate font-mono text-[15px] font-semibold text-ink-primary">
                {name}
              </span>
              <span
                className="shrink-0 font-mono text-[11.5px]"
                style={{ color: style.badgeText }}
              >
                {style.label}
              </span>
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function Connector() {
  return (
    <div aria-hidden="true" className="flex flex-col items-center py-[5px]">
      <span className="h-[13px] w-px" style={{ backgroundColor: GRAPH_LINE }} />
      <span
        className="h-0 w-0 border-x-4 border-t-[5px] border-x-transparent"
        style={{ borderTopColor: GRAPH_LINE }}
      />
    </div>
  );
}
