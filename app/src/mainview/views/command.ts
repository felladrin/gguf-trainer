// "Advanced: all commands": the generic form for any command, every flag shown.

import { buildArgv, displayCommand, type FormValues } from "../../shared/argv.ts";
import { describeForm } from "../../shared/form.ts";
import { go, rpc, state } from "../app.ts";
import { el } from "../dom.ts";
import { field } from "../fields.ts";

/** Form values per command, kept while the app runs so switching away loses nothing. */
const kept = new Map<string, FormValues>();

export function renderCommand(name: string, preset: FormValues | undefined, main: HTMLElement) {
  const cmd = state.schema!.commands.find((c) => c.name === name);
  if (!cmd) {
    main.append(el("p", { className: "empty", textContent: `The CLI has no ${name} command.` }));
    return;
  }
  const form = describeForm(cmd);
  const values: FormValues = preset ? { ...preset } : kept.get(name) ?? {};
  kept.set(name, values);

  const preview = el("code", { className: "command-line" });
  const error = el("span", { className: "form-error", role: "alert" });
  const refresh = () => {
    try {
      preview.textContent = displayCommand("bun cli.ts", name, buildArgv(cmd, values));
    } catch (e) {
      preview.textContent = (e as Error).message;
    }
  };
  const fields = form.fields.map((f) => ({
    spec: f,
    field: field(f, f.flag in values ? values[f.flag] : f.initial, (v) => {
      values[f.flag] = v;
      error.textContent = "";
      refresh();
    }),
  }));

  const run = el("button", {
    className: "button primary",
    type: "submit",
    textContent: `Run ${name}`,
  });
  const formEl = el(
    "form",
    { className: "page", noValidate: true },
    el(
      "div",
      { className: "page-head" },
      el("h1", { textContent: form.title }),
      form.gpu ? el("span", { className: "badge", textContent: "uses the GPU" }) : null,
    ),
    el("p", { className: "summary", textContent: form.summary }),
    form.details
      ? el(
        "details",
        { className: "about" },
        el("summary", { textContent: "About this command" }),
        el("p", { textContent: form.details }),
      )
      : null,
    fields.length
      ? el("div", { className: "fields" }, ...fields.map((f) => f.field.box))
      : el("p", { className: "note", textContent: "This command takes no flags." }),
    el(
      "div",
      { className: "actions" },
      preview,
      el("div", { className: "actions-row" }, run, error),
    ),
  );
  formEl.onsubmit = async (e) => {
    e.preventDefault();
    const missing = fields.filter(({ spec }) =>
      spec.required && !String(values[spec.flag] ?? spec.initial).trim()
    );
    for (const m of missing) m.field.setError(`${m.spec.label} is required.`);
    if (missing.length) {
      error.textContent = "Fill in the required fields first.";
      (missing[0].field.box.querySelector("input, select") as HTMLElement | null)?.focus();
      return;
    }
    run.disabled = true;
    try {
      const { id } = await rpc.request.startJob({ command: name, argv: buildArgv(cmd, values) });
      go({ kind: "run", id });
    } catch (err) {
      error.textContent = (err as Error).message;
      run.disabled = false;
    }
  };
  refresh();
  main.append(formEl);
}
