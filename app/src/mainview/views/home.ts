// Home: what would you like to do?

import type { JobState } from "../../shared/jobs.ts";
import {
  isReportJob,
  latestReportJob,
  parseReport,
  REPORT_ARGV,
  REPORT_COMMAND,
  rowCells,
  shouldAutoStart,
} from "../../shared/machine-report.ts";
import {
  parsePreset,
  type Preset,
  type Recipe,
  recipes,
  SIZE_PRESETS,
} from "../../shared/recipes.ts";
import { go, listen, recipeById, rpc, state } from "../app.ts";
import { badge, button, el, note, when } from "../dom.ts";
import { statusText } from "./run.ts";

let autoStarted = false;
let autoStartError = "";

/** At first launch, measure what this machine can train; it queues behind any GPU job. */
export async function autoStartMachineReport() {
  if (autoStarted || !shouldAutoStart(state.runs.values(), state.info?.selftest ?? false)) return;
  autoStarted = true;
  try {
    await rpc.request.startJob({ command: REPORT_COMMAND, argv: REPORT_ARGV });
  } catch (e) {
    autoStartError = `Could not start the measurement: ${(e as Error).message}`;
    if (state.view.kind === "home") go(state.view);
  }
}

const COLUMNS = [
  ["shape", "Size"],
  ["params", "Parameters"],
  ["context", "Context x batch"],
  ["rate", "Measured rate (batch 1)"],
  ["billion", "1B tokens takes"],
  ["memory", "Memory at that batch"],
  ["verdict", "Verdict"],
] as const;

// What the table cannot show: bench times batch 1 only, and WebGPU does not report a
// separate graphics card's own memory, so the verdict compares against system RAM.
const REPORT_CAPTION = "The days column assumes the batch-1 rate for every batch. Memory is " +
  "compared with this computer's RAM: on a separate graphics card with its own, smaller " +
  "memory, a fit can be optimistic.";

/** The report section: it follows the newest report job and redraws on its updates. */
function machineReport(): { section: HTMLElement; dispose: () => void } {
  const body = el("div", {});
  const error = el("span", { className: "form-error", role: "alert", textContent: autoStartError });
  const measure = () => {
    const b = button("Measure this machine", () => {
      if (b.disabled) return;
      b.disabled = true;
      error.textContent = "";
      rpc.request.startJob({ command: REPORT_COMMAND, argv: REPORT_ARGV }).catch((e) => {
        b.disabled = false;
        error.textContent = `Could not start the measurement: ${(e as Error).message}`;
      });
    });
    return b;
  };
  let shown: string | null = null;
  const refresh = async (job: JobState | null) => {
    if (!job) {
      body.replaceChildren(
        el("p", {
          className: "note",
          textContent:
            "Not measured yet. It trains a few steps of each size on this GPU and reports the rate, the memory and whether the size fits.",
        }),
        measure(),
        error,
      );
      return;
    }
    if (job.status === "queued" || job.status === "running") {
      body.replaceChildren(
        el("p", {
          className: "note",
          textContent: job.status === "queued"
            ? "Waiting for the GPU: another job is using it."
            : "Measuring: a few training steps at each size.",
        }),
        button("Open the run", () => go({ kind: "run", id: job.id }), "link small"),
      );
      return;
    }
    if (job.status !== "succeeded") {
      body.replaceChildren(
        note(`The last measurement ${statusText(job)}.`, "warn"),
        button("Open the run", () => go({ kind: "run", id: job.id }), "link small"),
        measure(),
        error,
      );
      return;
    }
    if (shown === job.id) return;
    try {
      const { lines } = await rpc.request.getRunLog({ id: job.id, tail: 1_000_000 });
      const report = parseReport(
        lines.filter((l) => l.stream === "out").map((l) => l.text).join("\n"),
      );
      shown = job.id;
      body.replaceChildren(
        el("p", {
          className: "note",
          textContent: `${report.device}, ${
            (report.memoryBytes / 2 ** 30).toFixed(1)
          } GiB of memory, measured ${when(job.endedAt)}.`,
        }),
        el(
          "table",
          { className: "table" },
          el("thead", {}, el("tr", {}, ...COLUMNS.map(([, h]) => el("th", { textContent: h })))),
          el(
            "tbody",
            {},
            ...report.rows.map((r) => {
              const c = rowCells(r);
              return el("tr", {}, ...COLUMNS.map(([k]) => el("td", { textContent: c[k] })));
            }),
          ),
        ),
        el("p", { className: "note", textContent: REPORT_CAPTION }),
        el("div", { className: "actions-row" }, measure(), error),
      );
    } catch (e) {
      body.replaceChildren(
        note(`The last measurement could not be read: ${(e as Error).message}`, "error"),
        measure(),
        error,
      );
    }
  };
  void refresh(latestReportJob(state.runs.values()));
  const section = el(
    "section",
    { className: "section" },
    el("h2", { textContent: "What this machine can train" }),
    body,
  );
  const dispose = listen({
    jobUpdate: (job) => {
      if (isReportJob(job)) void refresh(latestReportJob(state.runs.values()));
    },
  });
  return { section, dispose };
}

export async function openModelPicker() {
  const { path } = await rpc.request.pickPath({ kind: "file-in", current: "" }, {
    maxRequestTime: Infinity,
  });
  if (path) go({ kind: "model", path });
}

/** What a preset sets, for its line on Home. */
const presetSummary = (p: Preset, r: Recipe) =>
  [
    p.size ? `size ${SIZE_PRESETS.find((s) => s.id === p.size)!.label}` : null,
    ...Object.entries(p.steps).map(([id, values]) =>
      `${r.steps.find((s) => s.id === id)!.title}: ${
        Object.entries(values).map(([k, v]) =>
          v === true ? `--${k}` : v === false ? `--no-${k}` : `--${k} ${v}`
        ).join(" ")
      }`
    ),
  ].filter(Boolean).join("; ") || "It changes no value.";

/** The saved presets, under the guides. Each one starts its guide with its values. */
function presetsSection(): HTMLElement {
  const section = el("section", { className: "section presets" });
  section.hidden = true;
  const title = el("h2", { textContent: "Start from a preset" });
  rpc.request.listPresets({}).then(({ dir, files }) => {
    if (!files.length) return;
    const rows = files.map(({ file, data, error }) => {
      let preset: Preset;
      try {
        if (error) throw new Error(error);
        preset = parsePreset(data, state.schema!);
      } catch (e) {
        return el(
          "li",
          { className: "preset-error" },
          el("span", { className: "mono", textContent: file }),
          el("span", {
            className: "note",
            textContent: `  cannot be used: ${(e as Error).message}`,
          }),
        );
      }
      const recipe = recipeById(preset.recipe)!;
      return el(
        "li",
        {},
        button(preset.name, () => go({ kind: "new-recipe", recipe: recipe.id, preset }), "link"),
        el("span", {
          className: "note",
          textContent: `  ${recipe.title}. ${presetSummary(preset, recipe)}`,
        }),
      );
    });
    section.replaceChildren(
      title,
      el("p", {
        className: "note",
        textContent:
          `The files in ${dir}. A preset file copied there from another machine shows here too.`,
      }),
      el("ul", { className: "list" }, ...rows),
    );
    section.hidden = false;
  }, (e) => {
    section.replaceChildren(
      title,
      note(`The presets could not be read: ${(e as Error).message}`, "error"),
    );
    section.hidden = false;
  });
  return section;
}

export function renderHome(main: HTMLElement): () => void {
  const report = machineReport();
  const cards = recipes().map((r) => {
    const card = el(
      "button",
      { className: "card", type: "button" },
      el("span", { className: "card-title", textContent: r.title }),
      el("span", { className: "card-blurb", textContent: r.blurb }),
    );
    card.onclick = () => go({ kind: "new-recipe", recipe: r.id });
    return card;
  });

  const open = [...state.recipes.values()].filter((s) => {
    const r = recipeById(s.recipe);
    return r &&
      !r.steps.every((step) =>
        s.steps[step.id]?.status === "done" || s.steps[step.id]?.status === "skipped"
      );
  });
  const runs = [...state.runs.values()].sort((a, b) => b.queuedAt - a.queuedAt).slice(0, 5);

  main.append(
    el(
      "div",
      { className: "page" },
      el("h1", { textContent: "What would you like to do?" }),
      el("p", {
        className: "summary",
        textContent:
          "Each guide runs the trainer's own commands, one step at a time, and shows the exact command line of every step.",
      }),
      el("div", { className: "cards" }, ...cards),
      el(
        "div",
        { className: "actions-row" },
        button("Open a model file…", () => void openModelPicker()),
      ),
      presetsSection(),
      open.length
        ? el(
          "section",
          { className: "section" },
          el("h2", { textContent: "Pick up where you left off" }),
          el(
            "ul",
            { className: "list" },
            ...open.map((s) => {
              const r = recipeById(s.recipe)!;
              const b = button(`${r.title}${s.project ? `: ${s.project}` : ""}`, () =>
                go({ kind: "recipe", id: s.id }), "link");
              return el(
                "li",
                {},
                b,
                el("span", {
                  className: "note",
                  textContent: `  step ${s.current + 1} of ${r.steps.length}, ${when(s.updatedAt)}`,
                }),
              );
            }),
          ),
        )
        : null,
      report.section,
      el(
        "section",
        { className: "section" },
        el("h2", { textContent: "Recent runs" }),
        runs.length
          ? el(
            "ul",
            { className: "list" },
            ...runs.map((r) =>
              el(
                "li",
                {},
                button(r.command, () => go({ kind: "run", id: r.id }), "link"),
                " ",
                badge(r.status, statusText(r)),
                el("span", { className: "note", textContent: `  ${when(r.queuedAt)}` }),
              )
            ),
          )
          : el(
            "div",
            { className: "empty-state" },
            el("p", {
              textContent:
                "No runs yet. Start with Check my setup: it trains a tiny model for a few seconds and tells you whether everything works.",
            }),
            button(
              "Check my setup",
              () => go({ kind: "new-recipe", recipe: "check" }),
              "button primary",
            ),
          ),
      ),
    ),
  );
  return report.dispose;
}

export const deliberateTypeError: number = "not a number";
