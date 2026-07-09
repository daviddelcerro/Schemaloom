import { useState } from "react";

import SchemaEditor from "../components/SchemaEditor/SchemaEditor.jsx";
import DependencyGraph from "../components/DependencyGraph/DependencyGraph.jsx";
import RunConfigForm from "../components/RunConfigForm/RunConfigForm.jsx";
import RunProgress from "../components/RunProgress/RunProgress.jsx";

// The generator screen. Top: schema editing (left) and its dependency graph (right). Below,
// once a schema validates, the run flow: a configuration form that hands off to the live
// progress panel when a run starts. The validated report *and* the exact text that produced
// it are both lifted here — the graph needs the report, the run form needs the schema text.
// No routing library yet; a router is added only once a second real page exists.
export default function GeneratorPage() {
  const [report, setReport] = useState(null);
  const [schemaContent, setSchemaContent] = useState(null);
  // The run whose progress is currently shown; null means "still configuring".
  const [activeRun, setActiveRun] = useState(null);

  // A re-validation invalidates any in-progress configuration hand-off target but leaves an
  // already-started run's progress view alone (it owns its own lifecycle by run id).
  function handleReport(next) {
    setReport(next);
  }

  return (
    <div className="flex flex-col gap-8">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SchemaEditor onValidatedReport={handleReport} onValidatedContent={setSchemaContent} />
        <DependencyGraph report={report} />
      </div>

      {activeRun ? (
        <RunProgress
          key={activeRun.id}
          runId={activeRun.id}
          entityOrder={report?.entity_order ?? Object.keys(activeRun.config?.rows ?? {})}
          onReset={() => setActiveRun(null)}
        />
      ) : (
        report &&
        schemaContent && (
          <RunConfigForm
            report={report}
            schemaContent={schemaContent}
            onRunStarted={setActiveRun}
          />
        )
      )}
    </div>
  );
}
