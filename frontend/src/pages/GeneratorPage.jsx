import { useState } from "react";

import LaneHeader from "../components/common/LaneHeader.jsx";
import SchemaEditor from "../components/SchemaEditor/SchemaEditor.jsx";
import ValidationSummary from "../components/SchemaEditor/ValidationSummary.jsx";
import DependencyGraph from "../components/DependencyGraph/DependencyGraph.jsx";
import RunConfigForm from "../components/RunConfigForm/RunConfigForm.jsx";
import RunProgress from "../components/RunProgress/RunProgress.jsx";

// The generator screen: a three-lane workbench that mirrors the flow — define the schema,
// inspect what the backend resolved out of it, configure and start the run. The stepper states
// that sequence once, so no lane has to explain itself.
//
// The validated report *and* the exact text that produced it are both lifted here: the summary
// and the graph need the report, the run form needs the schema text. A started run's progress
// opens full width under the lanes — its tables need the room, and the schema stays in view.
// No routing library yet; a router is added only once a second real page exists.

const STEPS = [
  ["Define schema", "Template, description, or by hand"],
  ["Inspect & validate", "Generation order & dependencies"],
  ["Configure & run", "Rows, provider, output, seed"],
];

export default function GeneratorPage() {
  const [report, setReport] = useState(null);
  const [schemaContent, setSchemaContent] = useState(null);
  // The run whose progress is shown; null means no run has been started from this view.
  const [activeRun, setActiveRun] = useState(null);

  return (
    <div className="flex flex-col gap-7">
      <Stepper />

      <div className="grid grid-cols-1 items-start gap-8 xl:grid-cols-[minmax(0,1.06fr)_minmax(0,0.97fr)_minmax(0,0.97fr)]">
        <SchemaEditor onValidatedReport={setReport} onValidatedContent={setSchemaContent} />

        <section aria-label="Inspect and validate" className="flex flex-col gap-[18px]">
          <LaneHeader step={2} title="Inspect & validate" />
          {report && <ValidationSummary report={report} />}
          <DependencyGraph report={report} />
        </section>

        <section aria-label="Configure and run" className="flex flex-col gap-[18px]">
          <LaneHeader step={3} title="Configure & run" />
          {report && schemaContent ? (
            <RunConfigForm
              report={report}
              schemaContent={schemaContent}
              onRunStarted={setActiveRun}
            />
          ) : (
            <p className="rounded-lg border border-dashed border-line bg-surface p-6 text-center text-body text-ink-tertiary">
              Validate a schema to configure a run.
            </p>
          )}
        </section>
      </div>

      {activeRun && (
        <RunProgress
          key={activeRun.id}
          runId={activeRun.id}
          entityOrder={report?.entity_order ?? Object.keys(activeRun.config?.rows ?? {})}
          onReset={() => setActiveRun(null)}
        />
      )}
    </div>
  );
}

// The three stages, stated once. Static: every lane stays reachable at any time (the schema can
// be edited while a run streams), so no step is ever "the current one" in a way worth tracking.
function Stepper() {
  return (
    <ol className="flex flex-col overflow-hidden rounded-lg border border-line bg-surface md:flex-row md:items-stretch">
      {STEPS.map(([title, subtitle], index) => (
        <li key={title} className="flex flex-1 items-center">
          {index > 0 && (
            <span aria-hidden="true" className="hidden px-3 text-[20px] text-line-strong md:block">
              ›
            </span>
          )}
          <div
            className={`flex flex-1 items-center gap-3.5 px-6 py-[18px] ${
              index > 0 ? "border-t border-line-divider md:border-l md:border-t-0" : ""
            }`}
          >
            <span
              aria-hidden="true"
              className="flex h-[34px] w-[34px] shrink-0 items-center justify-center rounded-full bg-accent font-mono text-body font-semibold text-ink-on-accent"
            >
              {index + 1}
            </span>
            <div>
              <div className="text-body font-semibold text-ink-primary">{title}</div>
              <div className="text-caption text-ink-tertiary">{subtitle}</div>
            </div>
          </div>
        </li>
      ))}
    </ol>
  );
}
