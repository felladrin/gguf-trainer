// The window: the sidebar and the router. Each view lives in views/.

import type { SelftestStep } from "../shared/rpc.ts";
import { groupCommands } from "../shared/schema.ts";
import {
  advanceRecipes,
  go,
  listen,
  onRoute,
  recipeById,
  rpc,
  setRenderer,
  state,
  type View,
} from "./app.ts";
import { $, badge, button, el } from "./dom.ts";
import { renderChat } from "./views/chat.ts";
import { renderCommand } from "./views/command.ts";
import { renderCompare } from "./views/compare.ts";
import { autoStartMachineReport, openModelPicker, renderHome } from "./views/home.ts";
import { renderModel } from "./views/model.ts";
import { renderModels } from "./views/models.ts";
import { renderNewRecipe, renderRecipe } from "./views/recipe.ts";
import { progressBar, renderRun, statusText } from "./views/run.ts";

setRenderer((v: View, main) => {
  switch (v.kind) {
    case "home":
      return renderHome(main);
    case "new-recipe":
      return renderNewRecipe(v.recipe, v.outputs, main, v.preset);
    case "recipe":
      return renderRecipe(v.id, main);
    case "run":
      return renderRun(v.id, main, v.section);
    case "compare":
      return renderCompare(main);
    case "models":
      return renderModels(main);
    case "command":
      return renderCommand(v.name, v.values, main);
    case "model":
      return renderModel(v.path, main);
    case "chat": {
      const page = el("div", { className: "page" });
      main.append(page);
      return renderChat(v.model, page);
    }
  }
});

function navItem(label: Node | string, current: boolean, onClick: () => void, extra?: Node | null) {
  const b = el(
    "button",
    { className: "nav-item", type: "button" },
    el("span", { className: "nav-label" }, label),
    extra ?? null,
  );
  b.setAttribute("aria-current", String(current));
  b.onclick = onClick;
  return b;
}

/** The sidebar always shows what is running, with its progress, whatever view is open. */
function renderSidebar() {
  const v = state.view;
  const running = [...state.runs.values()].filter((r) =>
    r.status === "running" || r.status === "queued"
  );
  const runs = [...state.runs.values()].sort((a, b) => b.queuedAt - a.queuedAt).slice(0, 30);
  const open = [...state.recipes.values()].filter((s) => {
    const r = recipeById(s.recipe);
    return r &&
      !r.steps.every((step) => ["done", "skipped"].includes(s.steps[step.id]?.status ?? ""));
  });

  $("top-nav").replaceChildren(
    navItem("Home", v.kind === "home", () => go({ kind: "home" })),
    navItem("Models", v.kind === "models", () => go({ kind: "models" })),
    navItem("Open a model…", v.kind === "model", () => void openModelPicker()),
    navItem("Compare evals", v.kind === "compare", () => go({ kind: "compare" })),
  );

  $("running").replaceChildren(
    ...(running.length
      ? running.map((r) =>
        el(
          "div",
          { className: "running-item" },
          navItem(
            r.command,
            v.kind === "run" && v.id === r.id,
            () => go({ kind: "run", id: r.id }),
            badge(r.status, statusText(r)),
          ),
          r.lastStep
            ? el("div", {
              className: "running-detail mono",
              textContent: `step ${r.lastStep.step}  loss ${
                r.lastStep.loss.toFixed(3)
              }  ${r.lastStep.eta}`,
            })
            : null,
          progressBar(r),
        )
      )
      : [el("p", { className: "side-note", textContent: "Nothing is running." })]),
  );

  $("guides").replaceChildren(
    ...open.map((s) =>
      navItem(
        `${recipeById(s.recipe)!.title}${s.project ? `: ${s.project}` : ""}`,
        v.kind === "recipe" && v.id === s.id,
        () => go({ kind: "recipe", id: s.id }),
      )
    ),
  );
  $("guides-section").hidden = open.length === 0;

  $("runs").replaceChildren(
    ...(runs.length
      ? runs.map((r) =>
        el(
          "li",
          {},
          navItem(
            r.command,
            v.kind === "run" && v.id === r.id,
            () => go({ kind: "run", id: r.id }),
            badge(r.status),
          ),
        )
      )
      : [
        el("li", {
          className: "side-note",
          textContent: "No runs yet. Start with Check my setup.",
        }),
      ]),
  );

  const groups = groupCommands(state.schema!);
  $("commands").replaceChildren(
    ...groups.flatMap(({ group, commands }) => [
      el("h3", { className: "group-heading", textContent: group }),
      ...commands.map((c) =>
        navItem(
          c.name,
          v.kind === "command" && v.name === c.name,
          () => go({ kind: "command", name: c.name }),
        )
      ),
    ]),
  );
  $("workspace-path").textContent = state.info?.workspace ?? "";
}

$("workspace-change").onclick = async () => {
  state.info = await rpc.request.chooseWorkspace({}, { maxRequestTime: Infinity });
  renderSidebar();
};

async function start() {
  try {
    const [schema, info, runs, recipes] = await Promise.all([
      rpc.request.getSchema({}),
      rpc.request.getInfo({}),
      rpc.request.listRuns({}),
      rpc.request.listRecipes({}),
    ]);
    state.schema = schema;
    state.info = info;
    for (const r of runs) state.runs.set(r.id, r);
    for (const r of recipes) state.recipes.set(r.id, r);
    onRoute(renderSidebar);
    listen({ jobUpdate: () => renderSidebar(), recipes: () => renderSidebar() });
    go({ kind: "home" });
    void advanceRecipes(null);
    void autoStartMachineReport();
    if (info.selftest) {
      // The self-test driver (src/bun/selftest.ts) reports through this.
      (window as unknown as { __ggufSelftest: unknown }).__ggufSelftest = {
        step: (s: SelftestStep) => rpc.send.selftestStep(s),
        done: () => rpc.send.selftestDone({}),
      };
      rpc.send.selftestReady({});
    }
  } catch (e) {
    $("main").replaceChildren(
      el(
        "div",
        { className: "page" },
        el("h1", { textContent: "The trainer did not start" }),
        el("p", { className: "callout error", textContent: (e as Error).message }),
        button("Try again", () => location.reload()),
      ),
    );
  }
}

void start();
