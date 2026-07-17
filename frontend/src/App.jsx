import GeneratorPage from "./pages/GeneratorPage.jsx";

// The app shell: a full-width workbench. The header is chrome only — wordmark and section
// nav. "Runs" and "Docs" are inert text until those pages exist; a link that goes nowhere is
// worse than none.
export default function App() {
  return (
    <div className="min-h-screen bg-canvas text-ink-primary">
      <header className="border-b border-line bg-surface">
        <div className="mx-auto flex max-w-workbench items-center justify-between gap-6 px-[52px] py-4">
          <div className="flex items-center gap-3">
            <Logo />
            <h1 className="font-serif text-[22px] font-medium leading-none tracking-tight">
              Synthetic Data Generator
            </h1>
          </div>
          <nav aria-label="Sections" className="flex items-center gap-6 text-body">
            <span className="font-semibold text-ink-primary" aria-current="page">
              Build
            </span>
            <span className="text-ink-tertiary">Runs</span>
            <span className="text-ink-tertiary">Docs</span>
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-workbench px-[52px] pb-20 pt-6">
        <GeneratorPage />
      </main>
    </div>
  );
}

// Three bars = rows of data. CSS only, no asset.
function Logo() {
  return (
    <div
      aria-hidden="true"
      className="flex h-9 w-9 flex-col items-center justify-center gap-[3px] rounded-md bg-surface-raised"
    >
      <span className="h-[2.5px] w-[17px] rounded-sm bg-ink-primary" />
      <span className="h-[2.5px] w-[17px] rounded-sm bg-ink-tertiary" />
      <span className="h-[2.5px] w-[11px] rounded-sm bg-ink-tertiary" />
    </div>
  );
}
