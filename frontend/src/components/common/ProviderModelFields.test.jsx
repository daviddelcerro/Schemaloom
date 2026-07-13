import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import ProviderModelFields, { PROVIDERS, DEFAULT_MODEL } from "./ProviderModelFields.jsx";

describe("ProviderModelFields", () => {
  it("lists every provider and never renders an API-key field", () => {
    render(
      <ProviderModelFields
        idPrefix="x"
        provider="ollama"
        model="llama3"
        onProviderChange={vi.fn()}
        onModelChange={vi.fn()}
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
        />
        <ProviderModelFields
          idPrefix="init"
          provider="openai"
          model="gpt-4o-mini"
          onProviderChange={vi.fn()}
          onModelChange={vi.fn()}
        />
      </>,
    );

    expect(document.getElementById("run-provider")).toHaveValue("ollama");
    expect(document.getElementById("init-provider")).toHaveValue("openai");
  });
});
