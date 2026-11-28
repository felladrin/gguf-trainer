// Form fields, one renderer per field kind. Shared by the command forms and the
// recipe steps, so a flag looks and behaves the same everywhere.

import type { FieldKind, FieldSpec } from "../shared/form.ts";
import { rpc } from "./app.ts";
import { el } from "./dom.ts";

type Renderer = (
  f: FieldSpec,
  id: string,
  value: string | boolean,
  set: (v: string | boolean) => void,
) => HTMLElement;

const textInput = (
  f: FieldSpec,
  id: string,
  value: string,
  set: (v: string) => void,
  mode?: string,
) => {
  const input = el("input", {
    type: "text",
    id,
    value,
    placeholder: f.placeholder,
    spellcheck: false,
  });
  if (mode) input.inputMode = mode;
  input.oninput = () => set(input.value);
  return input;
};

/** Keyed by FieldKind, so a kind added to the form spec without a renderer does not compile. */
const RENDER: Record<FieldKind, Renderer> = {
  text: (f, id, v, set) => textInput(f, id, String(v), set),
  number: (f, id, v, set) => textInput(f, id, String(v), set, "decimal"),
  checkbox: (f, id, v, set) => {
    const box = el("input", { type: "checkbox", id, checked: v === true });
    box.onchange = () => set(box.checked);
    return el("label", { className: "check", htmlFor: id }, box, f.label);
  },
  select: (f, id, v, set) => {
    const s = el(
      "select",
      { id },
      ...f.choices.map((c) => el("option", { value: c, textContent: c })),
    );
    s.value = String(v);
    s.onchange = () => set(s.value);
    return s;
  },
  path: (f, id, v, set) => {
    const input = textInput(f, id, String(v), set);
    const browse = el("button", { className: "button", type: "button", textContent: "Browse…" });
    browse.setAttribute("aria-label", `Browse for ${f.label}`);
    browse.onclick = async () => {
      const { path } = await rpc.request.pickPath(
        { kind: f.pathKind!, current: input.value },
        { maxRequestTime: Infinity },
      );
      if (path === null) return;
      input.value = path;
      set(path);
      input.focus();
    };
    return el("div", { className: "path-row" }, input, browse);
  },
};

let seq = 0;

export interface Field {
  box: HTMLElement;
  setError(message: string): void;
}

/** One labelled field. Its help text and its error sit under it, tied to the input for screen readers. */
export function field(
  f: FieldSpec,
  value: string | boolean,
  set: (v: string | boolean) => void,
): Field {
  const id = `f-${f.flag}-${++seq}`;
  const help = el("div", { className: "help", id: `${id}-help`, textContent: f.help });
  const error = el("div", { className: "field-error", id: `${id}-error`, role: "alert" });
  const control = RENDER[f.kind](f, id, value, (v) => {
    box.classList.remove("invalid");
    error.textContent = "";
    set(v);
  });
  const input = control.querySelector("input, select") ?? control;
  input.setAttribute("aria-describedby", `${id}-help ${id}-error`);
  const box = el(
    "div",
    { className: "field" },
    f.kind === "checkbox" ? null : el(
      "label",
      { htmlFor: id },
      f.label,
      f.required ? el("span", { className: "required", textContent: "required" }) : null,
    ),
    control,
    help,
    error,
  );
  return {
    box,
    setError(message) {
      box.classList.toggle("invalid", message !== "");
      error.textContent = message;
    },
  };
}

/** A value the user cannot change here, with the reason close by. */
export function readonlyRow(label: string, value: string): HTMLElement {
  return el(
    "div",
    { className: "readonly-row" },
    el("span", { className: "readonly-label", textContent: label }),
    el("code", { textContent: value }),
  );
}
