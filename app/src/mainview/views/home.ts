// Home: what would you like to do?

import { recipes } from "../../shared/recipes.ts";
import { go, recipeById, rpc, state } from "../app.ts";
import { badge, button, el, when } from "../dom.ts";
import { statusText } from "./run.ts";

export async function openModelPicker() {
  const { path } = await rpc.request.pickPath({ kind: "file-in", current: "" }, {
    maxRequestTime: Infinity,
  });
  if (path) go({ kind: "model", path });
}

export function renderHome(main: HTMLElement) {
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
}
