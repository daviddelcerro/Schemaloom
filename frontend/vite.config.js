/// <reference types="vitest" />
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Vite serves the dev UI; Vitest (config colocated here) runs the component tests in
// jsdom. The frontend talks to the FastAPI backend only, over its documented HTTP API.
export default defineConfig({
  plugins: [react()],
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: "./src/test/setup.js",
    css: false,
  },
});
