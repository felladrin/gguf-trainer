// Run the app's self-test (src/bun/selftest.ts) and print what it found.
//
//   bun scripts/selftest.ts dev                 build and run the dev app (electrobun dev)
//   bun scripts/selftest.ts packaged [APP]      run a built app, by default the one
//                                               in build/stable-* (GGUF Trainer.app on
//                                               macOS, GGUFTrainer on Linux)
//
// The app opens its window, drives it through the real UI and quits itself;
// this waits for that and prints one line per step. Exit 0 only when every
// asserted step passed. A packaged app is copied into a temporary folder first,
// because its first launch unpacks itself in place, and the build stays as built.
// Its workspace and data folders are temporary too: nothing touches Documents.
// A pass removes them and this run's own folder; anything else keeps both
// folders, and the last lines name them.
// On Linux HOME and the XDG folders point into the temporary folder in both
// modes: the window keeps its WebKit data and cache under the home, whatever
// userData the app uses, and the packaged launcher installs the app there,
// starts the installed copy in a session of its own and exits, so the app is
// whatever runs from that folder.

import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join, relative, resolve } from "node:path";
import {
  builtApp,
  launcherIn,
  processesIn,
  runFolders,
  scratchHome,
  stableBuild,
  tryRemove,
} from "./check-bundle.ts";

const appDir = resolve(dirname(Bun.main), "..");
const [mode, appArg] = Bun.argv.slice(2);
if (mode !== "dev" && mode !== "packaged") {
  console.error("usage: bun scripts/selftest.ts dev | packaged [path/to/GGUF Trainer.app]");
  process.exit(1);
}
/** How long the app's window gets to open, in ms (see the wait loop below). */
const startLimit = Number(Bun.env.GGUF_TRAINER_APP_SELFTEST_START_MS ?? 5 * 60_000);
if (!Number.isInteger(startLimit) || startLimit <= 0) {
  console.error(
    `GGUF_TRAINER_APP_SELFTEST_START_MS must be a whole number of ms above 0, ` +
      `not "${Bun.env.GGUF_TRAINER_APP_SELFTEST_START_MS}"`,
  );
  process.exit(1);
}

const scratch = mkdtempSync(join(tmpdir(), "gguf-trainer-selftest-run-"));
const results = join(scratch, "results.jsonl");

const env: Record<string, string | undefined> = { ...Bun.env, GGUF_TRAINER_APP_SELFTEST: results };
const installs = mode === "packaged" && process.platform === "linux";
if (process.platform === "linux") {
  const home = join(scratch, "home");
  mkdirSync(home);
  Object.assign(env, scratchHome(home));
  // `electrobun dev` builds with the toolchain kept in ~/.hutch, and would
  // download it again under the new HOME. The same lookup as its bootstrap,
  // node_modules/electrobun/bin/resolve-hutch.cjs (hutchHomePath).
  if (mode === "dev") {
    env.HUTCH_HOME = Bun.env.HUTCH_HOME || Bun.env.DASH_HOME || join(homedir(), ".hutch");
  }
}

let argv: string[];
if (mode === "dev") {
  argv = [process.execPath, "run", "dev"];
} else {
  let built: string;
  try {
    built = resolve(appArg ?? builtApp(stableBuild(join(appDir, "build"))));
  } catch (e) {
    console.error((e as Error).message);
    process.exit(1);
  }
  const launcher = launcherIn(built);
  if (!launcher) {
    console.error(`no app launcher in ${built}: build it with bunx electrobun build --env=stable`);
    process.exit(1);
  }
  const copy = join(scratch, basename(built));
  cpSync(built, copy, { recursive: true, verbatimSymlinks: true });
  argv = [join(copy, relative(built, launcher))];
}

console.log(`self-test (${mode}): ${argv.join(" ")}\nresults: ${results}`);
const proc = Bun.spawn(argv, {
  cwd: appDir,
  env,
  stdout: "inherit",
  stderr: "inherit",
  // Its own process group: the app, and whatever it started, can be ended
  // together if it hangs, without touching anything this script did not start.
  detached: true,
});

type Entry = {
  step?: { id: string; name: string; pass: boolean | null; evidence: string };
  done?: boolean;
  error?: string;
  start?: Record<string, unknown>;
};
const read = (): Entry[] =>
  existsSync(results)
    ? readFileSync(results, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l))
    : [];

const launcherRuns = () => proc.exitCode === null && proc.signalCode === null;
// The installed Linux app runs in a session of its own, out of the launcher's
// process group: it is found by the folder its executables run from. The
// launcher counts too, because until its exec it still runs this script's Bun.
const running = () => launcherRuns() || (installs && processesIn(scratch).length > 0);
// The group's number stays the app's only while the group has a process in it:
// once it is seen empty, Linux may give the number to another group, so the
// group is never checked or signalled again.
let groupGone = false;
/** Whether anything is left in the app's process group, its leader gone or not. */
function groupRuns(): boolean {
  if (groupGone) return false;
  try {
    process.kill(-proc.pid, 0);
    return true;
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code !== "ESRCH") throw e;
    groupGone = true;
    return false;
  }
}
/** `signal` to the app's process group, and to what runs from the run folder. */
function signalApp(signal: "SIGTERM" | "SIGKILL") {
  const group = groupRuns() ? [-proc.pid] : [];
  for (const pid of [...group, ...(installs ? processesIn(scratch) : [])]) {
    try {
      process.kill(pid, signal);
    } catch (e) {
      if ((e as NodeJS.ErrnoException).code !== "ESRCH") throw e;
    }
  }
}
// Electrobun's main process handles SIGTERM on the app's own threads, so an app
// that hangs there (a window that never opened) outlives it: SIGKILL follows.
async function end() {
  signalApp("SIGTERM");
  const left = () => groupRuns() || running();
  let by = Date.now() + 10_000;
  while (left() && Date.now() < by) await Bun.sleep(200);
  if (left()) {
    console.error("the app still ran 10 s after SIGTERM: sending SIGKILL");
    signalApp("SIGKILL");
    // A killed process stays in its group as a zombie until its parent reaps it,
    // and an orphan's parent is init or a subreaper, which may take a while: wait
    // for that, so that nothing from the app is seen running once this exits.
    by = Date.now() + 2_000;
    while (left() && Date.now() < by) await Bun.sleep(50);
    if (left()) console.error("the app's process was still there 2 s after SIGKILL");
  }
}

// The app writes its start entry once its window has loaded. The window gets 5
// minutes (GGUF_TRAINER_APP_SELFTEST_START_MS overrides it, in ms): a dev run
// builds the app first, and the first one on a machine also downloads
// Electrobun's toolchain. A window that never opens ends there: the app's own
// 30-minute limit is a timer set after the window, in a process whose event loop
// may have stopped. 35 minutes is the backstop for a run that started.
const startBy = Date.now() + startLimit;
const deadline = Date.now() + 35 * 60_000;
let printed = 0;
for (;;) {
  const entries = read();
  for (const e of entries.slice(printed)) {
    if (e.step) {
      const mark = e.step.pass === null ? "INFO" : e.step.pass ? "PASS" : "FAIL";
      console.log(`\n${mark} ${e.step.id}. ${e.step.name}\n     ${e.step.evidence}`);
    } else if (e.start) console.log(`started: ${JSON.stringify(e.start)}`);
  }
  printed = entries.length;
  if (entries.some((e) => e.done !== undefined)) break;
  if (!running()) break;
  if (!entries.some((e) => e.start) && Date.now() > startBy) {
    const display = process.platform === "linux"
      ? ` (DISPLAY ${env.DISPLAY ? `is ${env.DISPLAY}` : "is not set"})`
      : "";
    console.error(
      `the app's window never opened within ${startLimit / 1000} s${display}: ending it`,
    );
    await end();
    break;
  }
  if (Date.now() > deadline) {
    console.error("the app never finished the self-test: ending it");
    await end();
    break;
  }
  await Bun.sleep(500);
}

// It quits itself after the last step. A dev session or a launcher that stays
// behind afterwards is this script's to end.
const quitBy = Date.now() + 60_000;
while (running() && Date.now() < quitBy) await Bun.sleep(500);
if (running()) {
  console.log("the app did not exit within a minute of finishing: ending it");
  await end();
}
// What end() stopped gets a moment to exit before its folder is removed.
const goneBy = Date.now() + 10_000;
while (running() && Date.now() < goneBy) await Bun.sleep(200);

const entries = read();
const steps = entries.flatMap((e) => (e.step ? [e.step] : []));
const failed = steps.filter((s) => s.pass === false);
const done = entries.find((e) => e.done !== undefined);
const passed = failed.length === 0 && done?.done === true && steps.length > 0;
console.log(
  `\n${steps.filter((s) => s.pass === true).length} passed, ${failed.length} failed, ` +
    `${steps.filter((s) => s.pass === null).length} reported` +
    (done?.done ? "" : `; the self-test did not finish${done?.error ? `: ${done.error}` : ""}`),
);
// A pass leaves nothing behind: the app's workspace holds every model the
// self-test trained, hundreds of MB. Otherwise both folders stay, because the
// runs and logs in them explain the failure. A folder that cannot be removed
// is kept and named with the error, and the pass stands.
const folders = runFolders(scratch, entries.find((e) => e.start)?.start, tmpdir());
if (passed && !running()) {
  const removed = folders.filter(tryRemove);
  if (removed.length > 0) console.log(`removed: ${removed.join(" ")}`);
} else {
  const why = passed ? " (the app still runs)" : "";
  for (const f of folders) console.log(`kept: ${f}${why}`);
}
process.exit(passed ? 0 : 1);
