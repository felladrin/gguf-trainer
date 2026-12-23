// The Models page: every .gguf under the workspace folder, newest first, each
// row opening the model page. The architecture, size and step come from
// `inspect --json`, run as quick queries (not recorded runs), a few at a time.

import {
  groupModels,
  modelFacts,
  type ModelFile,
  type ModelGroup,
  runForModel,
} from "../../shared/models.ts";
import { go, rpc, state } from "../app.ts";
import { button, compact, el, kids, note, when } from "../dom.ts";

/** inspect children at once: each is a short CLI process that reads a file's header. */
const PARALLEL = 4;

/** A button inside a row: its click is its own, not the row's. */
function inner(text: string, onClick: () => void, className = "link") {
  const b = button(text, onClick, className);
  b.onclick = (e) => {
    e.stopPropagation();
    onClick();
  };
  return b;
}

export function renderModels(main: HTMLElement): () => void {
  let open = true;
  const body = el(
    "div",
    {},
    el("p", { className: "note", textContent: "Looking for .gguf files…" }),
  );
  main.append(
    el(
      "div",
      { className: "page wide" },
      el("div", { className: "page-head" }, el("h1", { textContent: "Models" })),
      body,
    ),
  );

  const queue: (() => Promise<void>)[] = [];
  let active = 0;
  const pump = () => {
    while (open && active < PARALLEL && queue.length) {
      const next = queue.shift()!;
      active++;
      void next().finally(() => {
        active--;
        pump();
      });
    }
  };

  /** The architecture, parameter and step cells, filled when the file's inspect answers. */
  const factCells = (f: ModelFile, row: HTMLElement) => {
    const cells = [0, 1, 2].map(() => el("td", { className: "note", textContent: "…" }));
    queue.push(async () => {
      let error = "";
      try {
        const { code, stdout, stderr } = await rpc.request.runQuick({
          args: ["inspect", "--model", f.path, "--json"],
        });
        if (code === 0) {
          const m = modelFacts(stdout);
          cells[0].textContent = m.architecture ?? "not one this build loads";
          cells[1].textContent = compact(m.parameters);
          cells[2].textContent = m.step === null
            ? "–"
            : m.steps === null
            ? String(m.step)
            : `${m.step} of ${m.steps}`;
          for (const c of cells) c.className = "";
          return;
        }
        error = stderr.trim() || `inspect exited ${code}`;
      } catch (e) {
        error = (e as Error).message;
      }
      // Listed with its error, not hidden: the model page says the same.
      const cell = el("td", { className: "model-error", colSpan: 3, textContent: error });
      cells[0].replaceWith(cell);
      cells[1].remove();
      cells[2].remove();
      row.classList.add("unreadable");
    });
    pump();
    return cells;
  };

  const writtenBy = (f: ModelFile) => {
    const m = f.manifest;
    if (!m) return el("td", { className: "note", textContent: "–" });
    if ("error" in m) {
      return el("td", { className: "model-error", textContent: `run.json unreadable: ${m.error}` });
    }
    const run = runForModel(f.path, m.command, state.runs.values());
    const date = new Date(m.date);
    const resumed = m.entries > 1 ? `, the last of ${m.entries} runs` : "";
    return el(
      "td",
      {},
      run
        ? inner(m.command, () => go({ kind: "run", id: run }))
        : el("span", { textContent: m.command, title: "The app no longer lists this run." }),
      el("span", {
        className: "note",
        textContent: ` ${isNaN(date.getTime()) ? m.date : date.toLocaleDateString()}${resumed}`,
      }),
    );
  };

  const row = (root: string, f: ModelFile, extra: Node | null, step: boolean) => {
    const rel = f.path.startsWith(root) ? f.path.slice(root.length).replace(/^[\\/]/, "") : f.path;
    const tr = el("tr", { className: step ? "model-row step-row" : "model-row" });
    tr.onclick = () => go({ kind: "model", path: f.path });
    const name = inner(rel, () => go({ kind: "model", path: f.path }), "link mono");
    name.title = f.path;
    tr.append(
      el("td", {}, name, extra),
      ...factCells(f, tr),
      el("td", { className: "nowrap", textContent: `${(f.bytes / 1e6).toFixed(1)} MB` }),
      el("td", { className: "nowrap", textContent: when(f.modifiedAt) }),
      writtenBy(f),
    );
    return tr;
  };

  const group = (root: string, g: ModelGroup): HTMLElement[] => {
    if (g.steps.length === 0) return [row(root, g.file, null, false)];
    let stepRows: HTMLElement[] | null = null;
    const toggle = inner(
      `${g.steps.length} kept step file${g.steps.length === 1 ? "" : "s"}`,
      () => {
        // Read when first shown: a long run can keep many.
        stepRows ??= g.steps.map((s) => row(root, s, null, true));
        const shown = stepRows[0].isConnected;
        if (shown) { for (const r of stepRows) r.remove(); }
        else head.after(...stepRows);
        toggle.setAttribute("aria-expanded", String(!shown));
      },
      "link small step-toggle",
    );
    toggle.setAttribute("aria-expanded", "false");
    const head = row(root, g.file, el("div", {}, toggle), false);
    return [head];
  };

  void rpc.request.listModels({}).then(
    ({ workspace, files, skipped }) => {
      if (!open) return;
      const groups = groupModels(files);
      body.replaceChildren(...kids(
        el("p", {
          className: "summary",
          textContent:
            `Every .gguf file in ${workspace}, newest first. Kept step files sit under their run's file.`,
        }),
        groups.length
          ? el(
            "table",
            { className: "table models" },
            el(
              "thead",
              {},
              el(
                "tr",
                {},
                ...["File", "Architecture", "Parameters", "Step", "Size", "Modified", "Written by"]
                  .map((t) => el("th", { textContent: t })),
              ),
            ),
            el("tbody", {}, ...groups.flatMap((g) => group(workspace, g))),
          )
          : el("div", {
            className: "empty-state",
            textContent:
              "No .gguf files in the workspace folder yet. The guides write their models here, in each project's folder.",
          }),
        ...skipped.map((s) => note(`Not searched: ${s.path} (${s.error})`, "warn")),
      ));
    },
    (e) => {
      if (open) body.replaceChildren(note((e as Error).message, "error"));
    },
  );

  return () => {
    open = false;
    queue.length = 0;
  };
}
