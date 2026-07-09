import GeneratorPage from "./pages/GeneratorPage.jsx";

export default function App() {
  return (
    <div className="min-h-screen bg-canvas text-ink-primary">
      <header className="border-b border-line bg-surface">
        <div className="mx-auto max-w-7xl px-6 py-4">
          <h1 className="text-title font-semibold text-ink-primary">Synthetic Data Generator</h1>
          <p className="text-body text-ink-secondary">
            Define a schema, validate it, configure a run, and watch generation live.
          </p>
        </div>
      </header>
      <main className="mx-auto max-w-7xl px-6 py-6">
        <GeneratorPage />
      </main>
    </div>
  );
}
