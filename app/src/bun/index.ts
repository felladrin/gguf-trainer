// The main process: one window, the job runner, and the RPC between them.

import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { basename, dirname, isAbsolute, join, sep } from "node:path";
import Electrobun, { BrowserView, BrowserWindow, Utils } from "electrobun/main";
import { endNotice, type JobState, shouldNotify } from "../shared/jobs.ts";
import type { RecipeState } from "../shared/recipes.ts";
import type { AppInfo, AppRPC } from "../shared/rpc.ts";
import { type CliSchema, parseSchema } from "../shared/schema.ts";
import { parseFailureTable } from "../shared/failures.ts";
import { locateEngine } from "./engine.ts";
import { loginShellPath } from "./shell-path.ts";
import { JobRunner, writeJson } from "./jobs.ts";
import { scanModels } from "./models.ts";
import { readNotes, writeNotes } from "./notes.ts";
import { listPresets, savePreset } from "./presets.ts";
import { runAgainPlan } from "./run-again.ts";
import {
  dryRun,
  latestOnly,
  PREFLIGHT_COMMANDS,
  preflightArgs,
  rateManifests,
  reportFile,
} from "./preflight.ts";
import { driverSource, record, selftestSetup, TICK_JS, TICK_MS } from "./selftest.ts";

const selftest = selftestSetup(Bun.env.GGUF_TRAINER_APP_SELFTEST);
const userData = selftest?.userData ?? Utils.paths.userData;
const runsDir = join(userData, "runs");
const settingsPath = join(userData, "settings.json");
const recipesDir = join(userData, "recipes");
const presetsDir = join(userData, "presets");
mkdirSync(userData, { recursive: true });

const engine = locateEngine();
const cli = join(engine.dir, "cli.ts");
console.log(
  `engine: ${engine.dir} (${
    engine.source === "bundle" ? "inside the app bundle" : "the checkout, dev build"
  })`,
);

function loadWorkspace(): string {
  if (selftest) return selftest.workspace;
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
    selftest: selftest !== null,
  };
}

/** A CLI process in the workspace that is not recorded as a job. */
async function spawnQuick(args: string[]) {
  return Bun.spawn([process.execPath, "--no-install", cli, ...args], {
    cwd: existsSync(workspace) ? workspace : userData,
    env: await env,
    stdout: "pipe",
    stderr: "pipe",
  });
}

/** A CLI run in the workspace that is not recorded as a job. */
async function quick(
  args: string[],
): Promise<{ code: number | null; stdout: string; stderr: string }> {
  const proc = await spawnQuick(args);
  const [stdout, stderr, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ]);
  return { code, stdout, stderr };
}

// Under the window's 60 s request limit (app/src/mainview/app.ts), so the window
// gets the reason instead of a timeout.
const dryRuns = latestOnly(spawnQuick, 55_000);

/** The self-test driver was sent to the window (see selftestReady). */
let selftestStarted = false;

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
          writeJson(settingsPath, { workspace });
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
      runAgainPlan: async ({ id }) => {
        const job = (await runner).list().find((j) => j.id === id);
        if (!job) return { ok: false, reason: `no run ${id}` };
        return runAgainPlan(job, (await schema).commands.find((c) => c.name === job.command));
      },
      sendChatTurn: async ({ model, messages, maxTokens }) =>
        (await runner).chatTurn(model, messages, maxTokens),
      endChat: async ({ model }) => {
        (await runner).endChat(model);
        return { ok: true };
      },
      cancelJob: async ({ id }) => ({ ok: (await runner).cancel(id) }),
      listRuns: async () => (await runner).list(),
      getRunLog: async ({ id, tail }) => (await runner).log(id, tail),
      getRunSeries: async ({ id }) => (await runner).series(id),
      listScores: async () => (await runner).scores(),
      // Read on each call: the engine's own agents.md, so the fix is the manual's text.
      getRunFailure: async ({ id }: AppRPC["bun"]["requests"]["getRunFailure"]["params"]) =>
        (await runner).failure(
          id,
          parseFailureTable(readFileSync(join(engine.dir, "agents.md"), "utf8")),
        ),
      pathExists: ({ path }) => existsSync(path),
      deleteCheckpoint: async ({ id, path }) => (await runner).deleteCheckpoint(id, path),
      runQuick: async ({ args }) => {
        const s = await schema;
        const cmd = s.commands.find((c) => c.name === args[0]);
        if (!cmd) throw new Error(`unknown command "${args[0]}"`);
        // A query that needs the GPU would skip the one-GPU-job queue.
        if (cmd.gpu) throw new Error(`${cmd.name} needs the GPU, so it runs as a job`);
        return await quick(args);
      },
      // Not a job: a dry run trains nothing, and with this machine's report it opens
      // no GPU adapter (src/train/preflight.ts), so it does not wait behind a run.
      preflight: async ({ command, argv }) => {
        const cmd = (await schema).commands.find((c) => c.name === command);
        if (!cmd || !PREFLIGHT_COMMANDS.includes(command)) {
          throw new Error(`a dry run is for ${PREFLIGHT_COMMANDS.join(" and ")}, not ${command}`);
        }
        const runs = (await runner).list();
        const ops = { isAbsolute, join, exists: existsSync, dirname, basename };
        const where = {
          workspace,
          cwd: existsSync(workspace) ? workspace : userData,
          manifests: rateManifests(runs, ops),
        };
        return await dryRun(
          (report) => preflightArgs(cmd, argv, { ...where, report }, ops),
          reportFile(runs, runsDir, ops),
          dryRuns.request(),
        );
      },
      listModels: async () => ({ workspace, ...(await scanModels(workspace)) }),
      readNotes: ({ project }) => ({ text: readNotes(workspace, project) }),
      writeNotes: ({ project, text }) => {
        writeNotes(workspace, project, text);
        return { ok: true };
      },
      listPresets: () => ({ dir: presetsDir, files: listPresets(presetsDir) }),
      savePreset: ({ preset, replace }) => savePreset(presetsDir, preset, replace),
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
        writeJson(join(recipesDir, `${state.id}.json`), state);
        return { ok: true };
      },
      deleteRecipe: ({ id }) => {
        if (!/^[\w-]+$/.test(id)) throw new Error(`bad recipe id "${id}"`);
        rmSync(join(recipesDir, `${id}.json`), { force: true });
        return { ok: true };
      },
    },
    messages: {
      // Self-test only: ignored unless GGUF_TRAINER_APP_SELFTEST is set.
      selftestReady: async () => {
        if (!selftest) return;
        // Once: a second ready means the window loaded again, which ended the
        // driver running in it. Another driver and another tick would start a
        // second run over the first one's state, so the self-test ends here.
        if (selftestStarted) {
          record(selftest, {
            done: false,
            error: "the window loaded again during the self-test, which ended its driver",
          });
          Utils.quit();
          return;
        }
        selftestStarted = true;
        const s = await schema;
        record(selftest, {
          start: { engine: engine.dir, engineSource: engine.source, bun: Bun.version, ...selftest },
        });
        win.webview.executeJavascript(
          driverSource({
            corpus: selftest.corpus,
            tinyCorpus: selftest.tinyCorpus,
            commands: s.commands.map((c) => c.name),
          }),
        );
        setInterval(() => win.webview.executeJavascript(TICK_JS), TICK_MS);
      },
      selftestStep: (step) => {
        if (selftest) record(selftest, { step });
      },
      selftestDone: () => {
        if (!selftest) return;
        record(selftest, { done: true });
        Utils.quit();
      },
    },
  },
});

/** A desktop notification for a job that ended (see shouldNotify). */
function notifyEnded(job: JobState) {
  const runner = runnerNow!;
  const rows = parseFailureTable(readFileSync(join(engine.dir, "agents.md"), "utf8"));
  const lines = runner.log(job.id, 200).lines.map((l) => l.text);
  Utils.showNotification(endNotice(job, runner.failure(job.id, rows)?.meaning ?? null, lines));
}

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
    onStatus: (before, after) => {
      if (shouldNotify(before.status, after, selftest !== null)) notifyEnded(after);
    },
    onLines: (id, from, lines) => rpc.send.jobLines({ id, from, lines }),
  })
);

const win = new BrowserWindow({
  title: "GGUF Trainer",
  url: "views://mainview/index.html",
  frame: { width: 1280, height: 800, x: 120, y: 80 },
  rpc,
});

// A self-test that stalls still ends: it records why and quits.
if (selftest) {
  setTimeout(() => {
    record(selftest, { done: false, error: "the self-test did not finish in 30 minutes" });
    Utils.quit();
  }, 30 * 60_000);
}

// before-quit does not wait for a promise, so this has to finish synchronously. A dry
// run is a child process, and one that hangs would outlive the app.
Electrobun.events.on("before-quit", () => {
  dryRuns.stop();
  runnerNow?.shutdown();
});
