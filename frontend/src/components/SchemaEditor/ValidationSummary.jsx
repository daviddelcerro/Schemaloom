/**
 * What the backend resolved out of a valid schema: its counts and the two generation orders
 * (entity-level and, per entity, field-level). It opens the "Inspect & validate" lane, above
 * the graph that draws the same order.
 *
 * @param {Object} props
 * @param {import("../../api/client.js").ValidationReport} props.report
 */
export default function ValidationSummary({ report }) {
  return (
    <div
      data-testid="validation-summary"
      className="rounded-lg border border-success-border bg-success-surface p-[18px]"
    >
      <div className="mb-3 flex items-center justify-between gap-3 border-b border-success-border pb-3">
        <p className="text-body text-ink-secondary">
          Schema <span className="font-mono font-semibold text-ink-primary">{report.name}</span>
        </p>
        <span className="whitespace-nowrap rounded bg-success-muted px-2.5 py-1 text-caption font-semibold text-success">
          ✓ Valid
        </span>
      </div>

      <div className="mb-4 flex gap-6 text-caption text-ink-secondary">
        <span>
          <strong className="font-semibold text-ink-primary">{report.entity_count}</strong> entities
        </span>
        <span>
          <strong className="font-semibold text-ink-primary">{report.field_count}</strong> fields
        </span>
      </div>

      {report.warnings?.length > 0 && (
        <ul
          role="status"
          aria-label="Schema warnings"
          className="mb-4 flex flex-col gap-2 rounded-md border border-warning bg-warning-muted px-3 py-2 text-caption text-ink-secondary"
        >
          {report.warnings.map(({ entity, field, message }) => (
            <li key={`${entity}.${field}`}>
              <span className="font-semibold text-warning">Warning</span>{" "}
              <span className="font-mono text-ink-primary">
                {entity}.{field}
              </span>
              : {message}
            </li>
          ))}
        </ul>
      )}

      <Kicker>Entity generation order</Kicker>
      <ol className="mb-3 mt-1 flex flex-col gap-0.5 font-mono text-caption text-ink-code">
        {report.entity_order.map((name, index) => (
          <li key={name} className="flex gap-2">
            <span className="text-ink-tertiary">{index + 1}.</span>
            {name}
          </li>
        ))}
      </ol>

      <Kicker>Field generation order</Kicker>
      <ul className="mt-1 flex flex-col gap-1 font-mono text-caption leading-relaxed text-ink-secondary">
        {report.entity_order.map((name) => (
          <li key={name}>
            <span className="font-medium text-ink-primary">{name}:</span>{" "}
            {report.entities[name].field_order.join(" → ")}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Kicker({ children }) {
  return (
    <p className="text-caption font-semibold uppercase tracking-wider text-ink-tertiary">
      {children}
    </p>
  );
}
