import { useState } from "react";

import { styleForType } from "../DependencyGraph/generationTypes.js";
import {
  readModel,
  fieldBadge,
  fieldPreview,
  valueToText,
  coerceInput,
  setFieldParam,
  setEntityCount,
  setFieldGenerationType,
  setFieldRule,
  addField,
  removeField,
  addEntity,
  addRelation,
} from "./schemaModel.js";

// The Visual view is a structured, catalog-driven form over the SAME document as the YAML
// view. It never holds the schema itself — it parses `content` for display and calls
// `onChange(newYamlText)` for every edit, so the YAML text stays the single source of truth.

const GENERATION_TYPES = ["faker", "rule", "llm"];

/**
 * Structured schema editor.
 *
 * @param {Object} props
 * @param {string} props.content   Current YAML text (source of truth).
 * @param {import("../../api/client.js").DslCatalog} [props.catalog]  Cached /schema/dsl catalog.
 * @param {(nextYaml: string) => void} props.onChange  Called with re-emitted YAML on any edit.
 * @param {() => void} props.onStartTemplate  Load the starter template into an empty editor.
 */
export default function VisualSchemaEditor({ content, catalog, onChange, onStartTemplate }) {
  const [selected, setSelected] = useState(null); // { entity, field } | null

  const model = readModel(content);

  if (!model.ok) {
    // Invalid YAML: we cannot derive a faithful form. Say so plainly; the YAML view is the
    // escape hatch (and the error panel below the editor carries the specifics).
    return (
      <div
        data-testid="visual-editor"
        className="dot-grid rounded-lg border border-line bg-inset px-4 py-6"
      >
        <p className="text-body font-medium text-warning">YAML has errors — fix them to edit visually.</p>
        <p className="mt-1 text-caption text-ink-secondary">
          Switch to the <span className="font-medium text-ink-primary">YAML</span> view (or read the
          messages under the editor) to repair it, then come back.
        </p>
      </div>
    );
  }

  if (model.entities.length === 0) {
    return (
      <div
        data-testid="visual-editor"
        className="dot-grid rounded-lg border border-line bg-inset px-4 py-6"
      >
        <p className="text-body text-ink-secondary">
          No entities yet — start from a template or add one.
        </p>
        <div className="mt-3 flex gap-2">
          <SecondaryButton onClick={onStartTemplate}>Start from template</SecondaryButton>
          <SecondaryButton onClick={() => onChange(addEntity(content, "new_entity"))}>
            Add entity
          </SecondaryButton>
        </div>
      </div>
    );
  }

  const entityNames = model.entities.map((entity) => entity.name);

  return (
    <div
      data-testid="visual-editor"
      className="dot-grid flex flex-col gap-3 rounded-lg border border-line bg-inset p-3"
    >
      <div className="flex items-center justify-between">
        <Legend />
      </div>

      {model.entities.map((entity) => (
        <EntityCard
          key={entity.name}
          entity={entity}
          entityNames={entityNames}
          content={content}
          catalog={catalog}
          selected={selected}
          onSelect={setSelected}
          onChange={onChange}
        />
      ))}

      <div className="flex flex-wrap items-center gap-2 pt-1">
        <SecondaryButton onClick={() => onChange(addEntity(content, "new_entity"))}>
          Add entity
        </SecondaryButton>
        <SecondaryButton onClick={onStartTemplate}>Start from template</SecondaryButton>
        <button
          type="button"
          disabled
          title="Preview isn't wired to a backend yet."
          className="cursor-not-allowed rounded-md border border-line px-2.5 py-1 text-caption text-ink-tertiary"
        >
          Preview 5 rows
        </button>
      </div>
      <p className="text-caption text-ink-tertiary">
        Preview per field is derived from its declared parameters; live sample generation is not
        wired to a backend yet.
      </p>
    </div>
  );
}

function Legend() {
  return (
    <div className="flex items-center gap-3" aria-label="Field type legend">
      {["faker", "rule", "llm"].map((type) => (
        <span key={type} className="flex items-center gap-1.5 text-caption text-ink-secondary">
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{ backgroundColor: styleForType(type).stroke }}
          />
          <span className="font-mono">{type}</span>
        </span>
      ))}
    </div>
  );
}

function EntityCard({ entity, entityNames, content, catalog, selected, onSelect, onChange }) {
  return (
    <section className="rounded-lg border border-line bg-surface-raised p-3">
      <header className="flex items-center justify-between">
        <div className="flex items-baseline gap-2">
          <span className="font-mono text-code font-medium text-ink-primary">{entity.name}</span>
          <label className="flex items-center gap-1 text-caption text-ink-tertiary">
            count:
            <input
              type="number"
              defaultValue={entity.count ?? ""}
              key={`count-${entity.name}-${entity.count}`}
              onBlur={(event) =>
                onChange(setEntityCount(content, entity.name, coerceInput("integer", event.target.value)))
              }
              className="w-16 rounded border border-line bg-inset px-1 py-0.5 font-mono text-caption text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-line-focus"
              aria-label={`${entity.name} count`}
            />
          </label>
        </div>
        <SecondaryButton
          onClick={() => onChange(addField(content, entity.name, uniqueFieldName(entity), "faker"))}
        >
          Add field
        </SecondaryButton>
      </header>

      <ul className="mt-2 flex flex-col gap-1.5">
        {entity.fields.map((field) => {
          const isOpen =
            selected && selected.entity === entity.name && selected.field === field.name;
          return (
            <li key={field.name}>
              <FieldRow
                entity={entity}
                field={field}
                entityNames={entityNames}
                content={content}
                catalog={catalog}
                open={Boolean(isOpen)}
                onToggle={() =>
                  onSelect(isOpen ? null : { entity: entity.name, field: field.name })
                }
                onChange={onChange}
              />
            </li>
          );
        })}
      </ul>

      {entityNames.length > 1 && (
        <div className="mt-2">
          <SecondaryButton
            onClick={() =>
              onChange(
                addRelation(
                  content,
                  entity.name,
                  "new_relation",
                  entityNames.find((name) => name !== entity.name) ?? entity.name,
                ),
              )
            }
          >
            Add relation
          </SecondaryButton>
        </div>
      )}
    </section>
  );
}

function FieldRow({ entity, field, entityNames, content, catalog, open, onToggle, onChange }) {
  const badge = fieldBadge(field);
  const style = styleForType(badge.type);

  return (
    <div
      className={`rounded-md border ${open ? "border-accent" : "border-line"} bg-surface`}
    >
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
      >
        <span className="font-mono text-code text-ink-primary">{field.name}</span>
        <span
          className="rounded px-1.5 py-0.5 font-mono text-caption"
          style={{ color: style.stroke, backgroundColor: `${style.stroke}1a` }}
        >
          {badge.type} · {badge.detail}
        </span>
      </button>

      {open && (
        <FieldControls
          entity={entity}
          field={field}
          entityNames={entityNames}
          content={content}
          catalog={catalog}
          onChange={onChange}
        />
      )}
    </div>
  );
}

function FieldControls({ entity, field, entityNames, content, catalog, onChange }) {
  const tag = field.generationType === "rule" ? field.rule : field.generationType;
  const catalogFields = catalog?.tags?.[tag]?.fields ?? [];
  const ruleNames = catalog?.tags
    ? Object.keys(catalog.tags).filter((name) => name !== "faker" && name !== "llm")
    : [];

  // Catalog fields minus the two discriminators (which get dedicated selects below).
  const paramFields = catalogFields.filter(
    (candidate) => candidate.name !== "generation_type" && candidate.name !== "rule",
  );

  return (
    <div className="border-t border-line px-2.5 py-2">
      <div className="flex flex-wrap gap-3">
        <SelectControl
          label="generation_type"
          value={field.generationType ?? ""}
          options={GENERATION_TYPES}
          onChange={(value) =>
            onChange(setFieldGenerationType(content, entity.name, field.name, value))
          }
        />
        {field.generationType === "rule" && (
          <SelectControl
            label="rule"
            value={field.rule ?? ""}
            options={ruleNames}
            onChange={(value) => onChange(setFieldRule(content, entity.name, field.name, value))}
          />
        )}
      </div>

      {paramFields.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-3">
          {paramFields.map((catalogField) => (
            <ParamControl
              key={catalogField.name}
              catalogField={catalogField}
              value={field.params?.[catalogField.name]}
              onCommit={(raw) =>
                onChange(
                  setFieldParam(
                    content,
                    entity.name,
                    field.name,
                    catalogField.name,
                    coerceInput(catalogField.type, raw),
                  ),
                )
              }
            />
          ))}
        </div>
      )}

      <p className="mt-2 text-caption text-ink-secondary">
        <span className="text-ink-tertiary">Preview:</span> {fieldPreview(field)}
      </p>

      <div className="mt-2">
        <button
          type="button"
          onClick={() => onChange(removeField(content, entity.name, field.name))}
          className="rounded border border-line px-2 py-0.5 text-caption text-ink-secondary transition hover:border-error hover:text-error focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
        >
          Remove field
        </button>
      </div>
      {/* entityNames is available for future relation-aware controls (e.g. context refs). */}
      <span className="hidden">{entityNames.length}</span>
    </div>
  );
}

function ParamControl({ catalogField, value, onCommit }) {
  const { name, type, description } = catalogField;

  if (type === "boolean") {
    return (
      <label className="flex flex-col gap-1 text-caption text-ink-secondary" title={description || undefined}>
        <span className="font-mono">{name}</span>
        <select
          value={value === true ? "true" : "false"}
          onChange={(event) => onCommit(event.target.value)}
          className="rounded border border-line bg-inset px-1.5 py-1 font-mono text-caption text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-line-focus"
        >
          <option value="false">false</option>
          <option value="true">true</option>
        </select>
      </label>
    );
  }

  const numeric = type === "integer" || type === "float";
  const text = valueToText(value);
  return (
    <label className="flex flex-col gap-1 text-caption text-ink-secondary" title={description || undefined}>
      <span className="font-mono">
        {name}
        {type === "list" ? " (comma-separated)" : ""}
      </span>
      <input
        type={numeric ? "number" : "text"}
        defaultValue={text}
        key={`${name}-${text}`}
        onBlur={(event) => onCommit(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
        aria-label={name}
        className="min-w-[8rem] rounded border border-line bg-inset px-1.5 py-1 font-mono text-caption text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-line-focus"
      />
    </label>
  );
}

function SelectControl({ label, value, options, onChange }) {
  return (
    <label className="flex flex-col gap-1 text-caption text-ink-secondary">
      <span className="font-mono">{label}</span>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value)}
        aria-label={label}
        className="rounded border border-line bg-inset px-1.5 py-1 font-mono text-caption text-ink-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-line-focus"
      >
        {value === "" && <option value="">—</option>}
        {options.map((option) => (
          <option key={option} value={option}>
            {option}
          </option>
        ))}
      </select>
    </label>
  );
}

function SecondaryButton({ onClick, children }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className="rounded-md border border-line bg-surface px-2.5 py-1 text-caption text-accent transition hover:border-line-focus hover:text-accent-hover focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-line-focus"
    >
      {children}
    </button>
  );
}

function uniqueFieldName(entity) {
  const existing = new Set(entity.fields.map((field) => field.name));
  let index = 1;
  let name = "new_field";
  while (existing.has(name)) {
    index += 1;
    name = `new_field_${index}`;
  }
  return name;
}
