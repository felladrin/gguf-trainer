// The window's shared state: the RPC to the main process, the runs and recipes
// it knows about, and the router between views.

import { Electroview } from "electrobun/view";
import type { FormValues } from "../shared/argv.ts";
import type { JobState } from "../shared/jobs.ts";
import { completeStep, type Preset, recipes, type RecipeState } from "../shared/recipes.ts";
import type { AppInfo, AppRPC, LogLine } from "../shared/rpc.ts";
import type { RunSection } from "../shared/runs.ts";
import type { CliSchema } from "../shared/schema.ts";

export type View =
  | { kind: "home" }
  | { kind: "new-recipe"; recipe: string; outputs?: Record<string, string>; preset?: Preset }
  | { kind: "recipe"; id: string }
  | { kind: "run"; id: string; section?: RunSection }
  | { kind: "compare" }
  | { kind: "models" }
  | { kind: "command"; name: string; values?: FormValues }
  | { kind: "model"; path: string }
  | { kind: "chat"; model: string };

export const state = {
  schema: null as CliSchema | null,
  info: null as AppInfo | null,
  runs: new Map<string, JobState>(),
  recipes: new Map<string, RecipeState>(),
  view: { kind: "home" } as View,
};

interface Listener {
  jobUpdate?: (job: JobState) => void;
  recipes?: () => void;
  jobLines?: (id: string, from: number, lines: LogLine[]) => void;
}
const listeners = new Set<Listener>();

/** Subscribe to job events; the returned function unsubscribes. */
export function listen(l: Listener): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

export const rpc = Electroview.defineRPC<AppRPC>({
  maxRequestTime: 60_000,
  handlers: {
    requests: {},
    messages: {
      jobUpdate: (job) => {
        state.runs.set(job.id, job);
        for (const l of listeners) l.jobUpdate?.(job);
        void advanceRecipes(job);
      },
      jobLines: ({ id, from, lines }) => {
        for (const l of listeners) l.jobLines?.(id, from, lines);
      },
    },
  },
});
new Electroview({ rpc });

// --- Routing ---------------------------------------------------------------------

type Render = (v: View, main: HTMLElement) => (() => void) | void;
let render: Render = () => {};
let dispose: (() => void) | void;
const routeListeners = new Set<() => void>();

export function setRenderer(r: Render) {
  render = r;
}

export function onRoute(f: () => void) {
  routeListeners.add(f);
}

export function go(v: View) {
  dispose?.();
  state.view = v;
  const main = document.getElementById("main")!;
  main.replaceChildren();
  main.scrollTop = 0;
  dispose = render(v, main);
  for (const f of routeListeners) f();
  main.focus({ preventScroll: true });
}

// --- Recipes advance on their own --------------------------------------------------

export const recipeById = (id: string) => recipes().find((r) => r.id === id);

export async function saveRecipe(s: RecipeState) {
  state.recipes.set(s.id, s);
  await rpc.request.saveRecipe({ state: s });
  for (const l of listeners) l.recipes?.();
}

/** A job step's stdout, which the recipe reads its outputs from. */
async function stdoutOf(jobId: string): Promise<string[]> {
  const { lines } = await rpc.request.getRunLog({ id: jobId, tail: 1_000_000 });
  return lines.filter((l) => l.stream === "out").map((l) => l.text);
}

const advancing = new Set<string>();

/**
 * When a recipe step's job succeeds, its outputs go into the recipe and the
 * recipe moves on, whether or not its view is open. Called on every job update,
 * and once for every recipe at startup, for jobs that ended while the app was
 * closed.
 */
export async function advanceRecipes(job: JobState | null) {
  for (const s of state.recipes.values()) {
    const recipe = recipeById(s.recipe);
    if (!recipe) continue;
    for (const [index, step] of recipe.steps.entries()) {
      const st = s.steps[step.id];
      if (step.kind !== "job" || !st?.jobId || st.status === "done" || st.status === "blocked") {
        continue;
      }
      if (job && job.id !== st.jobId) continue;
      const run = job ?? state.runs.get(st.jobId);
      if (run?.status !== "succeeded" || advancing.has(st.jobId)) continue;
      advancing.add(st.jobId);
      try {
        const latest = state.recipes.get(s.id)!;
        const ran = latest.steps[step.id]?.ran ?? st.values;
        const next = completeStep(recipe, latest, index, {
          values: ran,
          stdout: await stdoutOf(st.jobId),
        }, Date.now());
        await saveRecipe(next);
        if (state.view.kind === "recipe" && state.view.id === s.id) go(state.view);
      } finally {
        advancing.delete(st.jobId);
      }
    }
  }
}
