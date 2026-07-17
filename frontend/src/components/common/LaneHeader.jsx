/**
 * The header of a workbench lane: a mono step badge, a serif title, and an optional action
 * on the right. The step number is real — it is the stage of the flow the lane owns, the
 * same numbering the stepper shows.
 *
 * @param {Object} props
 * @param {number} props.step
 * @param {string} props.title
 * @param {React.ReactNode} [props.action]
 */
export default function LaneHeader({ step, title, action }) {
  return (
    <div className="flex min-h-9 items-center justify-between gap-3">
      <div className="flex items-center gap-3">
        <span
          aria-hidden="true"
          className="flex h-[26px] w-[26px] items-center justify-center rounded bg-accent-muted font-mono text-caption font-semibold text-accent-light"
        >
          {step}
        </span>
        <h2 className="font-serif text-title font-medium text-ink-primary">{title}</h2>
      </div>
      {action}
    </div>
  );
}
