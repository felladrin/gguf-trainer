// What the form for a command shows, separate from the DOM that shows it, so a
// test can check every command gets one field per flag.

import type { CliCommand, CliFlag, PathKind } from "./schema.ts";

export type FieldKind = "text" | "number" | "checkbox" | "select" | "path";

/** Every kind the view renders; its renderer table is keyed by this type, so TypeScript rejects a missing one. */
export const FIELD_KINDS: readonly FieldKind[] = ["text", "number", "checkbox", "select", "path"];

export interface FieldSpec {
  flag: string;
  kind: FieldKind;
  label: string;
  help: string;
  required: boolean;
  /** The value the field starts with: the flag's default, as the field holds it. */
  initial: string | boolean;
  placeholder: string;
  choices: string[];
  pathKind: PathKind | null;
}

export interface FormSpec {
  command: string;
  title: string;
  summary: string;
  details: string | null;
  gpu: boolean;
  fields: FieldSpec[];
}

function fieldKind(f: CliFlag): FieldKind {
  if (f.type === "boolean") return "checkbox";
  if (f.choices && f.choices.length > 0) return "select";
  if (f.path) return "path";
  if (f.type === "number") return "number";
  return "text";
}

export function fieldFor(f: CliFlag): FieldSpec {
  return {
    flag: f.name,
    kind: fieldKind(f),
    label: `--${f.name}`,
    help: f.describe,
    required: f.required,
    initial: f.type === "boolean"
      ? f.default === true
      : f.default === null
      ? ""
      : String(f.default),
    placeholder: f.placeholder ?? "",
    choices: f.choices ?? [],
    pathKind: f.path,
  };
}

/** The form for one command: one field per flag, in the CLI's order. */
export function describeForm(c: CliCommand): FormSpec {
  return {
    command: c.name,
    title: c.name,
    summary: c.summary,
    details: c.details,
    gpu: c.gpu,
    fields: c.flags.map(fieldFor),
  };
}
