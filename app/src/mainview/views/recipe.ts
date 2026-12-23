// A guided recipe: one step at a time, each one CLI command (or a file or a
// choice), with the step's outputs feeding the next step's flags.

import { displayCommand, type FormValues } from "../../shared/argv.ts";
import { fieldFor } from "../../shared/form.ts";
import {
  budget,
  completeStep,
  ctxOf,
  type JobStep,
  newRecipeState,
  type Preset,
  presetFromState,
  previewArgv,
  type Recipe,
  recipeModel,
  type RecipeState,
  SIZE_PRESETS,
  stateFromPreset,
  stepArgv,
} from "../../shared/recipes.ts";
import { guideRunSection } from "../../shared/runs.ts";
import { type PreflightResult, preflightView } from "../../shared/preflight.ts";
import { go, listen, recipeById, rpc, saveRecipe, state } from "../app.ts";
import { badge, button, compact, el, kids, note } from "../dom.ts";
import { field, readonlyRow } from "../fields.ts";
import { renderChat } from "./chat.ts";
import { notesBox } from "./notes.ts";
import { progressBar, statusText } from "./run.ts";

const newId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
const finished = (r: Recipe, s: RecipeState) =>
  r.steps.every((step) =>
    s.steps[step.id]?.status === "done" || s.steps[step.id]?.status === "skipped"
  );

/** A folder name the CLI and every OS accept. */
const projectName = (v: string) => v.trim().replace(/[^\w.-]+/g, "-").replace(/^[-.]+|[-.]+$/g, "");

async function start(
  recipe: Recipe,
  project: string,
  outputs?: Record<string, string>,
  preset?: Preset,
) {
  let s = preset
    ? stateFromPreset(recipe, preset, newId(), project, Date.now())
    : newRecipeState(newId(), recipe, project, Date.now());
  // Opened from the model page: the model is already picked.
  const first = recipe.steps[0];
  const takesFile = first?.kind === "pick" ||
    (first?.kind === "job" && first.alternative?.output === "base");
  if (outputs?.base && takesFile) {
    s = completeStep(recipe, s, 0, { file: outputs.base }, Date.now());
  }
  await saveRecipe(s);
  go({ kind: "recipe", id: s.id });
}

export function renderNewRecipe(
  recipeId: string,
  outputs: Record<string, string> | undefined,
  main: HTMLElement,
  preset?: Preset,
) {
  const recipe = recipeById(recipeId);
  if (!recipe) return;
  if (!recipe.project) {
    void start(recipe, "", outputs, preset);
    return;
  }
  const suggested = outputs?.base
    ? projectName(outputs.base.split(/[\\/]/).pop()!.replace(/\.gguf$/i, ""))
    : "my-model";
  const input = el("input", { id: "project", type: "text", value: suggested, spellcheck: false });
  const where = el("p", { className: "note mono" });
  const error = el("span", { className: "field-error", role: "alert" });
  const update =
    () => (where.textContent = `${state.info?.workspace ?? ""}/${projectName(input.value) || "…"}`);
  input.oninput = () => {
    error.textContent = "";
    update();
  };
  const form = el(
    "form",
    { className: "page narrow" },
    el("h1", { textContent: recipe.title }),
    el("p", { className: "summary", textContent: recipe.blurb }),
    preset
      ? note(
        `With the settings of the preset "${preset.name}". The guide asks for its files again.`,
      )
      : null,
    el(
      "div",
      { className: "field" },
      el("label", { htmlFor: "project", textContent: "Name this project" }),
      input,
      el("div", {
        className: "help",
        textContent: "Its files go in a folder with this name, inside your workspace folder:",
      }),
      where,
      error,
    ),
    el(
      "div",
      { className: "actions-row" },
      el("button", { className: "button primary", type: "submit", textContent: "Start" }),
      button("Back", () => go({ kind: "home" })),
    ),
  );
  form.onsubmit = (e) => {
    e.preventDefault();
    const name = projectName(input.value);
    if (!name) {
      error.textContent = "Type a name with at least one letter or number.";
      input.focus();
      return;
    }
    void start(recipe, name, outputs, preset);
  };
  update();
  main.append(form);
  input.select();
}

export function renderRecipe(id: string, main: HTMLElement): () => void {
  const s = state.recipes.get(id);
  const recipe = s && recipeById(s.recipe);
  if (!s || !recipe) {
    main.append(el("p", { className: "empty", textContent: "This guide is not saved any more." }));
    return () => {};
  }
  let selected = s.current;
  // Guides without a project folder (Check my setup, Evaluate) have nowhere to keep notes.
  const notes = recipe.project && s.project ? notesBox(s.project) : null;
  const stepper = el("ol", { className: "stepper" });
  const panel = el("div", { className: "step-panel" });
  const disposers: (() => void)[] = [];

  const header = el(
    "div",
    { className: "page-head" },
    el("h1", { textContent: recipe.title }),
    s.project ? el("span", { className: "badge", textContent: s.project }) : null,
  );
  const remove = button("Delete this guide", async () => {
    if (!confirm("Delete this guide's progress? Its runs and files stay where they are.")) return;
    await rpc.request.deleteRecipe({ id });
    state.recipes.delete(id);
    go({ kind: "home" });
  }, "link small");

  main.append(
    el(
      "div",
      { className: "page wide" },
      header,
      s.project
        ? el("p", {
          className: "summary mono",
          textContent: `${state.info?.workspace ?? ""}/${s.project}`,
        })
        : null,
      el("div", { className: "recipe" }, stepper, panel),
      notes?.section ?? null,
      savePresetBox(id, recipe),
      remove,
    ),
  );

  const renderStepper = () => {
    const cur = state.recipes.get(id)!;
    stepper.replaceChildren(
      ...recipe.steps.map((step, i) => {
        const st = cur.steps[step.id];
        const run = st?.jobId ? state.runs.get(st.jobId) : undefined;
        const status = st?.status === "done"
          ? "done"
          : st?.status === "skipped"
          ? "skipped"
          : st?.status === "blocked"
          ? "blocked"
          : run && (run.status === "running" || run.status === "queued")
          ? "running"
          : i === cur.current
          ? "current"
          : "pending";
        const b = el(
          "button",
          { className: `step-item ${status}`, type: "button" },
          el("span", {
            className: "step-num",
            textContent: status === "done" ? "✓" : status === "blocked" ? "!" : String(i + 1),
          }),
          el("span", { className: "step-title", textContent: step.title }),
        );
        b.setAttribute("aria-current", String(i === selected));
        b.disabled = i > cur.current && st?.status !== "done";
        b.onclick = () => {
          selected = i;
          renderAll();
        };
        return el("li", {}, b);
      }),
    );
  };

  const renderAll = () => {
    for (const d of disposers.splice(0)) d();
    renderStepper();
    const cur = state.recipes.get(id)!;
    panel.replaceChildren();
    if (finished(recipe, cur)) {
      const model = recipeModel(cur);
      panel.append(
        el("h2", { textContent: "Done" }),
        el("p", { textContent: "Every step of this guide has finished." }),
        el(
          "div",
          { className: "actions-row wrap" },
          model
            ? button("Open the model", () => go({ kind: "model", path: model }), "button primary")
            : null,
          button("Back home", () => go({ kind: "home" })),
        ),
        el("hr", { className: "rule" }),
      );
    }
    renderStep(cur, selected);
  };

  const update = async (next: RecipeState) => {
    await saveRecipe(next);
    selected = next.current;
    renderAll();
  };

  const renderStep = (cur: RecipeState, index: number) => {
    const step = recipe.steps[index];
    const st = cur.steps[step.id] ?? { values: {} };
    panel.append(...kids(
      el("h2", { textContent: `${index + 1}. ${step.title}` }),
      el("p", { textContent: step.purpose }),
      step.note ? note(step.note) : null,
      st.status === "blocked" && st.blocked ? note(st.blocked, "error") : null,
    ));
    const skip = step.optional && st.status !== "done"
      ? button(
        "Skip this step",
        () =>
          void update({
            ...cur,
            current: Math.min(index + 1, recipe.steps.length - 1),
            steps: { ...cur.steps, [step.id]: { ...st, status: "skipped" } },
          }),
      )
      : null;

    if (step.kind === "pick") {
      const spec = {
        ...fieldFor({
          name: step.output,
          type: "string",
          describe: "",
          alias: null,
          required: true,
          default: null,
          choices: null,
          placeholder: step.placeholder,
          path: step.pathKind,
        }),
        label: step.label,
        help: "Pick the file, or type its path.",
      };
      let value = cur.outputs[step.output] ?? "";
      const f = field(spec, value, (v) => (value = String(v)));
      panel.append(
        f.box,
        el(
          "div",
          { className: "actions-row" },
          button("Use this file", () => {
            if (!value.trim()) return f.setError("Pick a file first.");
            void update(completeStep(recipe, cur, index, { file: value.trim() }, Date.now()));
          }, "button primary"),
          skip,
        ),
      );
      return;
    }

    if (step.kind === "size") {
      let chosen = cur.outputs.size || "tiny";
      const corpus = Number(cur.outputs.corpusTokens) || null;
      const group = el("div", { className: "choices", role: "radiogroup" });
      for (const p of step.presets) {
        const radio = el("input", {
          type: "radio",
          name: "size",
          value: p.id,
          checked: p.id === chosen,
          id: `size-${p.id}`,
        });
        radio.onchange = () => (chosen = p.id);
        const steps = Number(p.values.steps),
          batch = Number(p.values.batch),
          seq = Number(p.values["seq-len"]);
        const b = steps && batch && seq ? budget(steps, batch, seq, corpus, p.params) : null;
        group.append(el(
          "label",
          { className: "choice", htmlFor: `size-${p.id}` },
          radio,
          el(
            "span",
            {},
            el("span", { className: "choice-title", textContent: p.label }),
            el("span", { className: "choice-blurb", textContent: p.blurb }),
            b
              ? el("span", { className: "choice-blurb mono", textContent: budgetText(b, p.params) })
              : null,
          ),
        ));
      }
      panel.append(
        group,
        el(
          "div",
          { className: "actions-row" },
          button(
            "Continue",
            () => void update(completeStep(recipe, cur, index, { preset: chosen }, Date.now())),
            "button primary",
          ),
        ),
      );
      return;
    }

    if (step.kind === "chat") {
      const model = cur.outputs.base ?? cur.outputs.model;
      if (!model) {
        panel.append(note("Pick a model in the first step first.", "warn"));
        return;
      }
      disposers.push(renderChat(model, panel, false));
      panel.append(
        el(
          "div",
          { className: "actions-row" },
          button(
            "Done",
            () =>
              void update({
                ...cur,
                steps: { ...cur.steps, [step.id]: { ...st, status: "done" } },
              }),
            "button primary",
          ),
        ),
      );
      return;
    }

    renderJobStep(cur, index, step, st, skip);
  };

  const renderJobStep = (
    cur: RecipeState,
    index: number,
    step: JobStep,
    st: RecipeState["steps"][string],
    skip: HTMLElement | null,
  ) => {
    const schema = state.schema!;
    const cmd = schema.commands.find((c) => c.name === step.command)!;
    const ctx = ctxOf(cur, schema);
    const edits: FormValues = { ...st.values };
    let useAlt = st.alternative !== undefined ||
      (st.jobId === undefined && step.alternative?.first === true);
    let altPath = st.alternative ?? "";
    const preview = el("code", { className: "command-line" });
    const budgetBox = el("p", { className: "note mono" });
    const error = el("span", { className: "form-error", role: "alert" });
    let saveTimer: ReturnType<typeof setTimeout> | undefined;
    // A training step's dry run, rerun after each change: Run waits for it, and a
    // FAIL keeps Run off until a change fixes it.
    const training = step.command === "pretrain" || step.command === "finetune";
    const checksBox = el("div", { className: "preflight" });
    let checkSeq = 0;
    let checkTimer: ReturnType<typeof setTimeout> | undefined;
    let checking = false;
    let failed = false;
    const setRunState = () => {
      const r = st.jobId ? state.runs.get(st.jobId) : undefined;
      runButton.disabled = r?.status === "running" || r?.status === "queued" ||
        (training && (checking || failed));
    };
    const check = () => {
      if (!training) return;
      clearTimeout(checkTimer);
      const seq = ++checkSeq;
      checking = true;
      setRunState();
      checksBox.replaceChildren(el("p", { className: "note", textContent: "Checking the run…" }));
      checkTimer = setTimeout(async () => {
        let r: PreflightResult;
        try {
          r = await rpc.request.preflight({ command: step.command, argv: current().argv });
        } catch (e) {
          r = { error: (e as Error).message };
        }
        if (seq !== checkSeq) return;
        checking = false;
        failed = preflightView(r).blocked;
        checksBox.replaceChildren(...checksView(r));
        setRunState();
      }, 400);
    };

    const current = () =>
      stepArgv(
        step,
        { ...cur, steps: { ...cur.steps, [step.id]: { ...st, values: edits } } },
        schema,
      );
    const refresh = () => {
      const { argv, values } = current();
      preview.textContent = useAlt
        ? "(no command: your own file is used as it is)"
        : displayCommand("bun cli.ts", step.command, argv);
      if (step.command === "pretrain" || step.command === "finetune") {
        const n = (k: string) => Number(values[k] ?? cmd.flags.find((f) => f.name === k)?.default);
        const preset = SIZE_PRESETS.find((p) => p.id === cur.outputs.size);
        budgetBox.textContent = budgetText(
          budget(
            n("steps"),
            n("batch"),
            n("seq-len"),
            Number(cur.outputs.corpusTokens) || null,
            preset?.params ?? null,
          ),
          preset?.params ?? null,
        );
      }
      check();
      clearTimeout(saveTimer);
      saveTimer = setTimeout(
        () =>
          void saveRecipe({
            ...state.recipes.get(cur.id)!,
            steps: { ...state.recipes.get(cur.id)!.steps, [step.id]: { ...st, values: edits } },
          }),
        400,
      );
    };

    const prefill = step.prefill(ctx);
    const locked = step.locked?.(ctx) ?? null;
    const lockedNames = new Set(
      (locked?.argv ?? []).filter((t) => t.startsWith("--")).map((t) => t.slice(2)),
    );
    const main = step.main(ctx);
    const value = (name: string) => {
      const spec = fieldFor(cmd.flags.find((f) => f.name === name)!);
      return name in edits ? edits[name] : name in prefill ? prefill[name] : spec.initial;
    };
    const mk = (name: string) => {
      const flag = cmd.flags.find((f) => f.name === name)!;
      return field(fieldFor(flag), value(name), (v) => {
        edits[name] = v;
        error.textContent = "";
        refresh();
      }).box;
    };
    const fromEarlier = Object.keys(prefill).filter((k) =>
      !main.includes(k) && !lockedNames.has(k) && typeof prefill[k] === "string" &&
      cmd.flags.find((f) => f.name === k)?.path
    );
    const rest = cmd.flags.map((f) => f.name).filter((n) =>
      !main.includes(n) && !lockedNames.has(n)
    );

    const jobBody = el(
      "div",
      {},
      main.length ? el("div", { className: "fields" }, ...main.map(mk)) : null,
      fromEarlier.length
        ? el(
          "div",
          { className: "section" },
          el("h3", { textContent: "Files from earlier steps" }),
          ...fromEarlier.map((k) => readonlyRow(`--${k}`, String(edits[k] ?? prefill[k]))),
        )
        : null,
      locked
        ? el(
          "div",
          { className: "section" },
          el("h3", { textContent: "Shape flags (read-only)" }),
          el("code", { className: "command-line", textContent: locked.argv.join(" ") }),
          note(locked.reason),
        )
        : null,
      step.command === "pretrain" || step.command === "finetune" ? budgetBox : null,
      rest.length
        ? el(
          "details",
          { className: "more" },
          el("summary", { textContent: `More options (${rest.length})` }),
          el("div", { className: "fields" }, ...rest.map(mk)),
        )
        : null,
    );

    // A flag's value picked from a list (fetch-model's .gguf files), read by a
    // quick query that writes nothing.
    if (step.choose) {
      const ch = step.choose;
      const list = el("div", { className: "choices", role: "radiogroup" });
      const status = el("span", { className: "form-error", role: "alert" });
      const show = button(ch.label, async () => {
        status.textContent = "";
        show.disabled = true;
        try {
          const r = await rpc.request.runQuick({ args: ch.argv(current().values) });
          if (r.code !== 0) {
            list.replaceChildren();
            status.textContent = (r.stderr || r.stdout).trim();
            return;
          }
          list.replaceChildren(
            ...ch.choices(r.stdout).map((c, i) => {
              const radio = el("input", {
                type: "radio",
                name: `choose-${step.id}`,
                id: `choose-${step.id}-${i}`,
                checked: c.value === current().values[ch.flag],
              });
              radio.onchange = () => {
                edits[ch.flag] = c.value;
                const input = jobBody.querySelector<HTMLInputElement>(`input[id^="f-${ch.flag}-"]`);
                if (input) input.value = c.value;
                refresh();
              };
              return el(
                "label",
                { className: "choice compact", htmlFor: radio.id },
                radio,
                el("span", { className: "choice-title", textContent: c.label }),
              );
            }),
          );
        } catch (e) {
          status.textContent = (e as Error).message;
        } finally {
          show.disabled = false;
        }
      });
      jobBody.insertBefore(
        el(
          "div",
          { className: "section" },
          el("div", { className: "actions-row" }, show, status),
          list,
        ),
        jobBody.children[1] ?? null,
      );
    }

    let altBox: HTMLElement | null = null;
    if (step.alternative) {
      const alt = step.alternative;
      const modes = el("div", { className: "choices row", role: "radiogroup" });
      const opt = (id: string, label: string, on: boolean) => {
        const r = el("input", {
          type: "radio",
          name: `mode-${step.id}`,
          id: `mode-${id}`,
          checked: on,
        });
        r.onchange = () => {
          useAlt = id === "alt";
          jobBody.hidden = useAlt;
          altBox!.hidden = !useAlt;
          refresh();
        };
        return el(
          "label",
          { className: "choice compact", htmlFor: `mode-${id}` },
          r,
          el("span", { className: "choice-title", textContent: label }),
        );
      };
      const cmdOpt = opt("cmd", `Download with ${step.command}`, !useAlt);
      const altOpt = opt("alt", alt.label, useAlt);
      modes.append(...(alt.first ? [altOpt, cmdOpt] : [cmdOpt, altOpt]));
      const f = field(
        {
          ...fieldFor({
            name: alt.output,
            type: "string",
            describe: "",
            alias: null,
            required: true,
            default: null,
            choices: null,
            placeholder: alt.placeholder,
            path: alt.pathKind,
          }),
          label: alt.fieldLabel,
          help: alt.help,
        },
        altPath,
        (v) => (altPath = String(v)),
      );
      altBox = f.box;
      altBox.hidden = !useAlt;
      jobBody.hidden = useAlt;
      panel.append(modes, altBox);
    }

    const run = st.jobId ? state.runs.get(st.jobId) : undefined;
    const runBox = el("div", { className: "run-box" });
    const renderRunBox = () => {
      const r = st.jobId ? state.runs.get(st.jobId) : undefined;
      runBox.replaceChildren();
      if (!r) return;
      runBox.append(...kids(
        el(
          "div",
          { className: "actions-row wrap" },
          el("strong", { textContent: "Run: " }),
          badge(r.status, statusText(r)),
          r.lastStep
            ? el("span", {
              className: "note mono",
              textContent: `step ${r.lastStep.step}, loss ${
                r.lastStep.loss.toFixed(4)
              }, ${r.lastStep.eta} left`,
            })
            : null,
          button(
            "Open the run",
            () => go({ kind: "run", id: r.id, section: guideRunSection(r.status) }),
            "link",
          ),
        ),
        r.status === "running" ? progressBar(r) : null,
        r.status === "failed"
          ? note(
            "This step failed. Open the run to read the error, change what it says, and run the step again.",
            "error",
          )
          : null,
      ));
    };
    renderRunBox();

    const runButton = el("button", {
      className: "button primary",
      type: "button",
      textContent: run?.status === "failed" || run?.status === "cancelled" ||
          run?.status === "ended"
        ? "Run this step again"
        : st.status === "done"
        ? "Run this step again"
        : "Run this step",
    });
    setRunState();
    runButton.onclick = async () => {
      if (useAlt) {
        if (!altPath.trim()) return void (error.textContent = "Pick the file first.");
        await update(completeStep(recipe, cur, index, { file: altPath.trim() }, Date.now()));
        return;
      }
      const { argv, values } = current();
      const missing = cmd.flags.filter((f) =>
        f.required && !lockedNames.has(f.name) && !String(values[f.name] ?? "").trim()
      );
      if (missing.length) {
        error.textContent = `Fill in ${missing.map((f) => `--${f.name}`).join(", ")} first.`;
        return;
      }
      runButton.disabled = true;
      try {
        const { id: jobId } = await rpc.request.startJob({ command: step.command, argv });
        const latest = state.recipes.get(cur.id)!;
        await saveRecipe({
          ...latest,
          updatedAt: Date.now(),
          steps: {
            ...latest.steps,
            [step.id]: { values: edits, jobId, ran: values, alternative: undefined },
          },
        });
        renderAll();
      } catch (e) {
        error.textContent = (e as Error).message;
        setRunState();
      }
    };

    // A data step can show its corpus first, through `preview` as a quick query:
    // it needs no GPU and is not recorded as a run.
    let previewBox: HTMLElement | null = null;
    const previewCmd = schema.commands.find((c) => c.name === "preview");
    if (step.preview && previewCmd) {
      const flag = (name: string) => previewCmd.flags.find((f) => f.name === name)!;
      let data = step.preview(ctx);
      let samples = String(flag("samples").default ?? "");
      const out = el("pre", { className: "log" });
      out.hidden = true;
      const status = el("span", { className: "form-error", role: "alert" });
      const show = button("Show samples", async () => {
        status.textContent = "";
        show.disabled = true;
        try {
          const r = await rpc.request.runQuick({ args: previewArgv(data.trim(), samples.trim()) });
          out.textContent = r.code === 0 ? r.stdout : r.stderr || r.stdout;
          out.hidden = false;
          if (r.code !== 0) status.textContent = "The preview failed; its message is below.";
        } catch (e) {
          status.textContent = (e as Error).message;
        } finally {
          show.disabled = false;
        }
      });
      previewBox = el(
        "details",
        { className: "more" },
        el("summary", { textContent: "Look at the data first" }),
        note(
          "The first documents of this corpus, as the trainer will read them. Wrong language, repeats and damage show here, before the GPU time goes in.",
        ),
        el(
          "div",
          { className: "fields" },
          field(fieldFor(flag("data")), data, (v) => (data = String(v))).box,
          field(fieldFor(flag("samples")), samples, (v) => (samples = String(v))).box,
        ),
        el("div", { className: "actions-row" }, show, status),
        out,
      );
    }

    panel.append(
      ...kids(jobBody, previewBox),
      el("h3", { textContent: "Command" }),
      preview,
      ...kids(training ? checksBox : null),
      el("div", { className: "actions-row" }, ...kids(runButton, skip, error)),
      runBox,
    );
    refresh();
    // A dry run still out when the step is left has nothing to update.
    disposers.push(() => {
      clearTimeout(checkTimer);
      checkSeq++;
    });
    disposers.push(listen({
      jobUpdate: (job) => {
        if (job && job.id === st.jobId) {
          renderRunBox();
          renderStepper();
        }
      },
    }));
  };

  renderAll();
  const stop = listen({
    recipes: () => {
      const cur = state.recipes.get(id);
      if (
        cur && cur.current !== selected && cur.steps[recipe.steps[selected]?.id]?.status === "done"
      ) {
        selected = cur.current;
        renderAll();
      }
    },
  });
  return () => {
    notes?.dispose();
    stop();
    for (const d of disposers.splice(0)) d();
  };
}

/** A dry run's checks: each FAIL with its fix, each WARN as a note, the rest as a list, then the plan. */
function checksView(r: PreflightResult): HTMLElement[] {
  const v = preflightView(r);
  if (v.error !== null) {
    return [note(`This run could not be checked before it starts. ${v.error}`, "warn")];
  }
  return [
    ...v.fails.map((f) => note(f, "error")),
    ...v.warns.map((w) => note(w, "warn")),
    el(
      "ul",
      { className: "checks note mono" },
      ...v.passes.map((p) => el("li", { textContent: p })),
    ),
    v.plan === null ? el("span") : el("p", { className: "note mono plan", textContent: v.plan }),
  ];
}

/** "Save as preset": a name, then where the file went, or the choice to replace one. */
function savePresetBox(id: string, recipe: Recipe): HTMLElement {
  const box = el("div", { className: "save-preset" });
  const open = button("Save as preset", () => show(), "link small");
  const show = () => {
    const input = el("input", {
      id: "preset-name",
      type: "text",
      value: state.recipes.get(id)?.project || recipe.title,
      spellcheck: false,
    });
    const message = el("p", { className: "note", role: "status" });
    const save = async (replace: boolean) => {
      message.className = "note";
      message.replaceChildren();
      try {
        const preset = presetFromState(
          recipe,
          state.recipes.get(id)!,
          state.schema!,
          input.value.trim(),
          state.info!.workspace,
        );
        const r = await rpc.request.savePreset({ preset, replace });
        message.replaceChildren(
          ...(r.saved
            ? [`Saved in ${r.path}. Home lists it; copy that file to share it.`]
            : [`${r.path} exists. `, button("Replace it", () => void save(true), "link")]),
        );
      } catch (e) {
        message.className = "field-error";
        message.textContent = `Not saved: ${(e as Error).message}`;
      }
    };
    const form = el(
      "form",
      { className: "actions-row wrap" },
      el("label", { htmlFor: "preset-name", textContent: "Preset name" }),
      input,
      el("button", { className: "button", type: "submit", textContent: "Save" }),
      button("Cancel", () => box.replaceChildren(open), "link small"),
    );
    form.onsubmit = (e) => {
      e.preventDefault();
      void save(false);
    };
    box.replaceChildren(form, message);
    input.select();
  };
  box.append(open);
  return box;
}

function budgetText(b: ReturnType<typeof budget>, params: number | null): string {
  const parts = [`${compact(b.tokens)} tokens seen`];
  if (b.epochs !== null) {
    parts.push(
      `${b.epochs < 10 ? b.epochs.toFixed(2) : Math.round(b.epochs)} epochs of this corpus`,
    );
  } else parts.push("epochs: known once the corpus is tokenized");
  if (b.tokensPerParam !== null && params) {
    parts.push(
      `${b.tokensPerParam.toFixed(1)} tokens per parameter at ${compact(params)} parameters`,
    );
  } else parts.push("pretrain prints the parameter count when it starts");
  return parts.join("  ·  ");
}
