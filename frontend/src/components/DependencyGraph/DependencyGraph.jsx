import { useState } from "react";

import { GENERATION_TYPE_STYLES, styleForType } from "./generationTypes.js";

// Hand-rolled SVG dependency graph — no graph/layout library. The layout is a simple
// layered stack keyed off the server-computed topological order (entity_order and each
// entity's field_order): position i is just index i, so no general layout algorithm is
// needed. Two levels: an always-visible entity graph (boxes numbered by generation order,
// arrows for relations), and, on click, a field graph for the selected entity.

const ENTITY_BOX_W = 180;
const ENTITY_BOX_H = 46;
const ENTITY_V_GAP = 34;
const ENTITY_MARGIN_TOP = 20;
const ENTITY_MARGIN_LEFT = 44;
const ENTITY_ARROW_BOW = 46;

const FIELD_BOX_W = 210;
const FIELD_BOX_H = 40;
const FIELD_V_GAP = 26;
const FIELD_MARGIN_TOP = 16;
const FIELD_MARGIN_LEFT = 16;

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
        className="dot-grid flex h-full min-h-[200px] items-center justify-center rounded-lg border border-dashed border-line bg-surface p-6 text-center text-body text-ink-tertiary"
      >
        Validate a schema to see its entity and field dependency graph.
      </section>
    );
  }

  const selected =
    selectedEntity && report.entities[selectedEntity] ? selectedEntity : null;

  return (
    <section aria-label="Dependency graph" className="flex flex-col gap-4">
      <div>
        <h2 className="text-heading font-semibold text-ink-primary">Dependency graph</h2>
        <p className="text-caption text-ink-tertiary">
          Click an entity to see its field-level generation order.
        </p>
      </div>

      <Legend />

      <div className="dot-grid rounded-lg border border-line bg-surface p-2">
        <EntityGraph
          report={report}
          selected={selected}
          onSelect={(name) => setSelectedEntity(name === selected ? null : name)}
        />
      </div>

      {selected && (
        <div className="rounded-lg border border-line bg-surface p-2">
          <p className="mb-1 px-1 text-caption font-semibold uppercase tracking-wide text-ink-tertiary">
            Fields of <span className="font-mono text-ink-secondary">{selected}</span>
          </p>
          <FieldGraph entity={report.entities[selected]} />
        </div>
      )}
    </section>
  );
}

function Legend() {
  return (
    <div className="flex flex-wrap gap-3 text-caption text-ink-secondary">
      {Object.entries(GENERATION_TYPE_STYLES).map(([type, style]) => (
        <span key={type} className="inline-flex items-center gap-1.5 font-mono">
          <span
            className="inline-block h-3 w-3 rounded-sm border"
            style={{ backgroundColor: style.fill, borderColor: style.stroke }}
          />
          {style.label}
        </span>
      ))}
    </div>
  );
}

function ArrowMarker({ id, color }) {
  return (
    <marker
      id={id}
      viewBox="0 0 10 10"
      refX="9"
      refY="5"
      markerWidth="7"
      markerHeight="7"
      orient="auto-start-reverse"
    >
      <path d="M 0 0 L 10 5 L 0 10 z" fill={color} />
    </marker>
  );
}

function EntityGraph({ report, selected, onSelect }) {
  const order = report.entity_order;
  const positions = new Map(
    order.map((name, index) => [
      name,
      {
        x: ENTITY_MARGIN_LEFT,
        y: ENTITY_MARGIN_TOP + index * (ENTITY_BOX_H + ENTITY_V_GAP),
        index,
      },
    ]),
  );

  const width = ENTITY_MARGIN_LEFT + ENTITY_BOX_W + ENTITY_ARROW_BOW + 20;
  const height =
    ENTITY_MARGIN_TOP * 2 + order.length * (ENTITY_BOX_H + ENTITY_V_GAP) - ENTITY_V_GAP;

  // Relation edges: each relation points from the owning entity to its target entity.
  const edges = [];
  for (const name of order) {
    const relations = report.entities[name].relations ?? {};
    for (const [relName, rel] of Object.entries(relations)) {
      if (positions.has(rel.entity)) {
        edges.push({ from: name, to: rel.entity, label: relName });
      }
    }
  }

  return (
    <svg
      role="img"
      aria-label="Entity dependency graph"
      width="100%"
      viewBox={`0 0 ${width} ${height}`}
      className="max-w-full"
    >
      <defs>
        <ArrowMarker id="entity-arrow" color="#3a4152" />
      </defs>

      {edges.map((edge, i) => {
        const from = positions.get(edge.from);
        const to = positions.get(edge.to);
        const x = ENTITY_MARGIN_LEFT + ENTITY_BOX_W;
        const y1 = from.y + ENTITY_BOX_H / 2;
        const y2 = to.y + ENTITY_BOX_H / 2;
        const cx = x + ENTITY_ARROW_BOW;
        const path = `M ${x} ${y1} C ${cx} ${y1}, ${cx} ${y2}, ${x} ${y2}`;
        return (
          <path
            key={`${edge.from}-${edge.to}-${i}`}
            d={path}
            fill="none"
            stroke="#3a4152"
            strokeWidth="1.5"
            markerEnd="url(#entity-arrow)"
          />
        );
      })}

      {report.entity_order.map((name) => {
        const pos = positions.get(name);
        const isSelected = name === selected;
        return (
          <g
            key={name}
            role="button"
            aria-label={`entity ${name}`}
            tabIndex={0}
            className="cursor-pointer"
            onClick={() => onSelect(name)}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                onSelect(name);
              }
            }}
          >
            <rect
              x={pos.x}
              y={pos.y}
              width={ENTITY_BOX_W}
              height={ENTITY_BOX_H}
              rx="8"
              fill={isSelected ? "#1b1f28" : "#15181f"}
              stroke={isSelected ? "#818cf8" : "#3a4152"}
              strokeWidth={isSelected ? "2" : "1.5"}
            />
            <circle cx={pos.x + 16} cy={pos.y + ENTITY_BOX_H / 2} r="11" fill="#818cf8" />
            <text
              x={pos.x + 16}
              y={pos.y + ENTITY_BOX_H / 2}
              textAnchor="middle"
              dominantBaseline="central"
              fontSize="11"
              fontFamily="'JetBrains Mono', monospace"
              fill="#0d0f13"
            >
              {String(pos.index + 1).padStart(2, "0")}
            </text>
            <text
              x={pos.x + 40}
              y={pos.y + ENTITY_BOX_H / 2}
              dominantBaseline="central"
              fontSize="13"
              fontFamily="'JetBrains Mono', monospace"
              fontWeight="600"
              fill="#e7e9ee"
            >
              {name}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function FieldGraph({ entity }) {
  const order = entity.field_order;
  const width = FIELD_MARGIN_LEFT * 2 + FIELD_BOX_W;
  const height =
    FIELD_MARGIN_TOP * 2 + order.length * (FIELD_BOX_H + FIELD_V_GAP) - FIELD_V_GAP;

  const y = (index) => FIELD_MARGIN_TOP + index * (FIELD_BOX_H + FIELD_V_GAP);

  return (
    <svg
      role="img"
      aria-label="Field dependency graph"
      width="100%"
      viewBox={`0 0 ${width} ${Math.max(height, FIELD_BOX_H)}`}
      className="max-w-full"
    >
      <defs>
        <ArrowMarker id="field-arrow" color="#3a4152" />
      </defs>

      {/* Chain arrows follow the server's field_order (generation order). The /validate
          payload exposes the order but not per-field edges, so this shows generation flow
          rather than exact dependency edges. */}
      {order.slice(0, -1).map((name, index) => {
        const x = FIELD_MARGIN_LEFT + FIELD_BOX_W / 2;
        const y1 = y(index) + FIELD_BOX_H;
        const y2 = y(index + 1);
        return (
          <line
            key={`edge-${name}`}
            x1={x}
            y1={y1}
            x2={x}
            y2={y2}
            stroke="#3a4152"
            strokeWidth="1.5"
            markerEnd="url(#field-arrow)"
          />
        );
      })}

      {order.map((name, index) => {
        const info = entity.fields[name] ?? { generation_type: "unknown" };
        const style = styleForType(info.generation_type);
        return (
          <g key={name} aria-label={`field ${name}`}>
            <rect
              x={FIELD_MARGIN_LEFT}
              y={y(index)}
              width={FIELD_BOX_W}
              height={FIELD_BOX_H}
              rx="6"
              fill={style.fill}
              stroke={style.stroke}
              strokeWidth="1.5"
            />
            <text
              x={FIELD_MARGIN_LEFT + 12}
              y={y(index) + FIELD_BOX_H / 2}
              dominantBaseline="central"
              fontSize="12"
              fontWeight="600"
              fill={style.text}
            >
              {name}
            </text>
            <text
              x={FIELD_MARGIN_LEFT + FIELD_BOX_W - 12}
              y={y(index) + FIELD_BOX_H / 2}
              textAnchor="end"
              dominantBaseline="central"
              fontSize="10"
              fill={style.text}
            >
              {style.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
