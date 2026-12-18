import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import ProviderModelFields, {
  PROVIDERS,
  DEFAULT_MODEL,
  DEFAULT_PROVIDER,
  apiBaseError,
} from "./ProviderModelFields.jsx";

describe("ProviderModelFields", () => {
  it("lists every provider and never renders an API-key field", () => {
    render(
      <ProviderModelFields
        idPrefix="x"
        provider="ollama"
        model="llama3"
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
        apiBase=""
        onApiBaseChange={vi.fn()}
      />,
    );

    const select = screen.getByLabelText(/provider/i);
    expect(Array.from(select.options).map((o) => o.value)).toEqual(PROVIDERS);
    expect(screen.queryByLabelText(/key|token|secret/i)).toBeNull();
  });

  it("reports the picked provider's default model, leaving the adoption call to the caller", () => {
    const onProviderChange = vi.fn();
    render(
      <ProviderModelFields
        idPrefix="x"
        provider="ollama"
        model="llama3"
        onProviderChange={onProviderChange}
        onModelChange={vi.fn()}
        apiBase=""
        onApiBaseChange={vi.fn()}
      />,
    );

    fireEvent.change(screen.getByLabelText(/provider/i), { target: { value: "anthropic" } });
    expect(onProviderChange).toHaveBeenCalledWith("anthropic", DEFAULT_MODEL.anthropic);
  });

  it("keeps two instances independent by id prefix", () => {
    render(
      <>
        <ProviderModelFields
          idPrefix="run"
          provider="ollama"
          model="llama3"
          onProviderChange={vi.fn()}
          onModelChange={vi.fn()}
          apiBase=""
          onApiBaseChange={vi.fn()}
        />
        <ProviderModelFields
          idPrefix="init"
          provider="openai"
          model="gpt-4o-mini"
          onProviderChange={vi.fn()}
          onModelChange={vi.fn()}
          apiBase=""
          onApiBaseChange={vi.fn()}
        />
      </>,
    );

    expect(document.getElementById("run-provider")).toHaveValue("ollama");
    expect(document.getElementById("init-provider")).toHaveValue("openai");
  });

  it("defaults to a self-hosted open-weights model", () => {
    expect(DEFAULT_PROVIDER).toBe("openai");
    expect(DEFAULT_MODEL[DEFAULT_PROVIDER]).toBe("Qwen/Qwen4-35B-A3B");
  });

  it("reports base URL edits", () => {
    const onApiBaseChange = vi.fn();
    render(
      <ProviderModelFields
        idPrefix="x"
        provider="openai"
        model="Qwen/Qwen4-35B-A3B"
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
        apiBase=""
        onApiBaseChange={onApiBaseChange}
      />,
    );

    fireEvent.change(screen.getByLabelText(/base url/i), {
      target: { value: "http://localhost:8080/v1" },
    });
    expect(onApiBaseChange).toHaveBeenCalledWith("http://localhost:8080/v1");
  });

  it("flags a base URL that is not http(s)", () => {
    render(
      <ProviderModelFields
        idPrefix="x"
        provider="openai"
        model="Qwen/Qwen4-35B-A3B"
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
        apiBase="localhost:8080"
        onApiBaseChange={vi.fn()}
      />,
    );

    expect(screen.getByLabelText(/base url/i)).toHaveAttribute("aria-invalid", "true");
  });

  it("accepts an empty or http(s) base URL", () => {
    expect(apiBaseError("")).toBeNull();
    expect(apiBaseError("http://localhost:8080/v1")).toBeNull();
    expect(apiBaseError("https://host/v1")).toBeNull();
    expect(apiBaseError("ftp://host")).not.toBeNull();
  });
});
