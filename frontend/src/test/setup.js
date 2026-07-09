import "@testing-library/jest-dom/vitest";

// jsdom does not implement ResizeObserver, which CodeMirror 6 relies on. Provide a no-op
// so the editor can mount under the test runner. This is a test-only shim.
if (typeof globalThis.ResizeObserver === "undefined") {
  globalThis.ResizeObserver = class {
    observe() {}
    unobserve() {}
    disconnect() {}
  };
}
