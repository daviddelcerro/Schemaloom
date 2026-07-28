// One segmented control for the whole app (editor mode, output format). The active segment is
// a single sliding pill rather than a per-button background: the movement is what tells you the
// selection changed, so the colour doesn't have to shout.
//
// Segments are equal-width (a grid with `auto-cols-fr`) — the pill's travel is computed from the
// selected index, which only holds if every segment is the same width.

const GAP_PX = 3;

/**
 * @param {Object} props
 * @param {string} props.label          Accessible name of the group.
 * @param {string} props.value          Currently selected option value.
 * @param {Array<[string, string]>} props.options  [value, label] pairs, in display order.
 * @param {(value: string) => void} props.onChange
 * @param {boolean} [props.radio]  True for a single-choice *setting* (radiogroup semantics);
 *   false for a view toggle, which is a pressed button, not a value being chosen.
 * @param {boolean} [props.mono]   Render labels in mono (values from the data domain).
 * @param {boolean} [props.full]  Span the container instead of sizing to the labels. Needed
 *   once a control has enough segments that its natural width overflows the lane.
 */
export default function Segmented({
  label,
  value,
  options,
  onChange,
  radio = false,
  mono = false,
  full = false,
}) {
  const index = Math.max(
    0,
    options.findIndex(([optionValue]) => optionValue === value),
  );

  return (
    <div
      role={radio ? "radiogroup" : "group"}
      aria-label={label}
      className={[
        "relative auto-cols-fr grid-flow-col rounded-md bg-line-divider p-[3px]",
        full ? "grid w-full" : "inline-grid w-fit",
      ].join(" ")}
      style={{ gap: `${GAP_PX}px` }}
    >
      <span
        aria-hidden="true"
        className="pointer-events-none absolute inset-y-[3px] left-[3px] rounded border border-line-selected bg-surface-raised shadow-sm transition-transform duration-150 ease-out"
        style={{
          width: `calc((100% - ${2 * GAP_PX}px - ${(options.length - 1) * GAP_PX}px) / ${options.length})`,
          transform: `translateX(calc(${index} * (100% + ${GAP_PX}px)))`,
        }}
      />
      {options.map(([optionValue, optionLabel]) => {
        const active = optionValue === value;
        const state = radio ? { role: "radio", "aria-checked": active } : { "aria-pressed": active };
        return (
          <button
            key={optionValue}
            type="button"
            {...state}
            onClick={() => onChange(optionValue)}
            className={[
              "relative z-10 rounded py-1.5 text-caption font-semibold transition-colors",
              full ? "px-2" : "px-4",
              "focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-line-focus",
              mono ? "font-mono" : "",
              active ? "text-ink-primary" : "text-ink-secondary hover:text-ink-primary",
            ].join(" ")}
          >
            {optionLabel}
          </button>
        );
      })}
    </div>
  );
}
