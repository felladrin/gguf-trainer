// The main process: one window, the job runner, and the RPC between them.

import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { basename, dirname, isAbsolute, join, sep } from "node:path";
import Electrobun, { BrowserView, BrowserWindow, Utils } from "electrobun/main";
import type { RecipeState } from "../shared/recipes.ts";
import type { AppInfo, AppRPC } from "../shared/rpc.ts";
import { type CliSchema, parseSchema } from "../shared/schema.ts";
import { locateEngine, loginShellPath } from "./engine.ts";
import { JobRunner } from "./jobs.ts";

const userData = Utils.paths.userData;
const runsDir = join(userData, "runs");
const settingsPath = join(userData, "settings.json");
const recipesDir = join(userData, "recipes");
mkdirSync(userData, { recursive: true });

const engine = locateEngine();
const cli = join(engine.dir, "cli.ts");
console.log(
  `engine: ${engine.dir} (${
    engine.source === "bundle" ? "inside the app bundle" : "the checkout, dev build"
  })`,
);

function loadWorkspace(): string {
  try {
    const s = JSON.parse(readFileSync(settingsPath, "utf8"));
    if (typeof s.workspace === "string" && s.workspace) return s.workspace;
  } catch {
    // No settings yet: the first run uses the default below.
  }
  return join(Utils.paths.documents, "GGUF Trainer");
}
let workspace = loadWorkspace();

const shellPath = loginShellPath();
const env = shellPath.then(({ path }) => ({ ...process.env, PATH: path }));

/** Spawned once: the app learns every command and flag from the CLI itself. */
const schema: Promise<CliSchema> = env.then(async (e) => {
  const proc = Bun.spawn([process.execPath, "--no-install", cli, "help", "--json"], {
    cwd: engine.dir,
    env: e,
    stdout: "pipe",
    stderr: "pipe",
  });
  const [out, err, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  if (code !== 0) throw new Error(`help --json exited ${code}: ${err.trim()}`);
  return parseSchema(JSON.parse(out));
});
schema.then(
  (s) => console.log(`schema: ${s.commands.length} commands`),
  (e) => console.error(`schema: ${(e as Error).message}`),
);

async function info(): Promise<AppInfo> {
  return {
    workspace,
    runsDir,
    engineDir: engine.dir,
    engineSource: engine.source,
    pathSource: (await shellPath).source,
  };
}

const rpc = BrowserView.defineRPC<AppRPC>({
  maxRequestTime: Infinity,
  handlers: {
    requests: {
      getSchema: () => schema,
      getInfo: () => info(),
      chooseWorkspace: async () => {
        const [picked] = await Utils.openFileDialog({
          startingFolder: existsSync(workspace) ? workspace : Utils.paths.documents,
          canChooseFiles: false,
          canChooseDirectory: true,
          allowsMultipleSelection: false,
        });
        if (picked) {
          workspace = picked;
          writeFileSync(settingsPath, JSON.stringify({ workspace }, null, 2));
        }
        return info();
      },
      pickPath: async ({ kind, current }) => {
        const near = current && isAbsolute(current) ? dirname(current) : workspace;
        const [picked] = await Utils.openFileDialog({
          startingFolder: existsSync(near)
            ? near
            : existsSync(workspace)
            ? workspace
            : Utils.paths.documents,
          canChooseFiles: kind === "file-in",
          canChooseDirectory: kind !== "file-in",
          allowsMultipleSelection: false,
        });
        if (!picked) return { path: null };
        // There is no save dialog: for a file to write, the user picks its
        // folder and the name already typed is kept, or typed next.
        if (kind === "file-out" || kind === "prefix-out") {
          const name = current ? basename(current) : "";
          return { path: name ? join(picked, name) : picked + sep };
        }
        return { path: picked };
      },
      startJob: async ({ command, argv }) => ({
        id: (await (await runner).start(command, argv)).id,
      }),
      cancelJob: async ({ id }) => ({ ok: (await runner).cancel(id) }),
      listRuns: async () => (await runner).list(),
      getRunLog: async ({ id, tail }) => (await runner).log(id, tail),
      getRunSeries: async ({ id }) => (await runner).series(id),
      runQuick: async ({ args }) => {
        const s = await schema;
        const cmd = s.commands.find((c) => c.name === args[0]);
        if (!cmd) throw new Error(`unknown command "${args[0]}"`);
        // A query that needs the GPU would skip the one-GPU-job queue.
        if (cmd.gpu) throw new Error(`${cmd.name} needs the GPU, so it runs as a job`);
        const proc = Bun.spawn([process.execPath, "--no-install", cli, ...args], {
          cwd: existsSync(workspace) ? workspace : userData,
          env: await env,
          stdout: "pipe",
          stderr: "pipe",
        });
        const [stdout, stderr, code] = await Promise.all([
          new Response(proc.stdout).text(),
          new Response(proc.stderr).text(),
          proc.exited,
        ]);
        return { code, stdout, stderr };
      },
      listRecipes: () => {
        mkdirSync(recipesDir, { recursive: true });
        return readdirSync(recipesDir)
          .filter((f) => f.endsWith(".json"))
          .flatMap((f) => {
            try {
              return [JSON.parse(readFileSync(join(recipesDir, f), "utf8")) as RecipeState];
            } catch (e) {
              console.warn(`recipes: skipping ${f}: ${(e as Error).message}`);
              return [];
            }
          })
          .sort((a, b) => b.updatedAt - a.updatedAt);
      },
      saveRecipe: ({ state }) => {
        if (!/^[\w-]+$/.test(state.id)) throw new Error(`bad recipe id "${state.id}"`);
        mkdirSync(recipesDir, { recursive: true });
        writeFileSync(join(recipesDir, `${state.id}.json`), JSON.stringify(state, null, 2));
        return { ok: true };
      },
      deleteRecipe: ({ id }) => {
        if (!/^[\w-]+$/.test(id)) throw new Error(`bad recipe id "${id}"`);
        rmSync(join(recipesDir, `${id}.json`), { force: true });
        return { ok: true };
      },
    },
    messages: {},
  },
});

// Set once the runner exists, so the quit handler can stop jobs synchronously.
let runnerNow: JobRunner | null = null;
const runner = env.then((e) =>
  runnerNow = new JobRunner({
    runsDir,
    cli,
    env: e,
    schema: () => schema,
    workspace: () => workspace,
    onUpdate: (job) => rpc.send.jobUpdate(job),
    onLines: (id, from, lines) => rpc.send.jobLines({ id, from, lines }),
  })
);

new BrowserWindow({
  title: "GGUF Trainer",
  url: "views://mainview/index.html",
  frame: { width: 1280, height: 800, x: 120, y: 80 },
  rpc,
});

// before-quit does not wait for a promise, so this has to finish synchronously.
Electrobun.events.on("before-quit", () => runnerNow?.shutdown());
