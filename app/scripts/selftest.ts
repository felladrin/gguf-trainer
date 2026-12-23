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

import { cpSync, existsSync, mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, relative, resolve } from "node:path";
import { builtApp, launcherIn, stableBuild } from "./check-bundle.ts";

const appDir = resolve(dirname(Bun.main), "..");
const [mode, appArg] = Bun.argv.slice(2);
if (mode !== "dev" && mode !== "packaged") {
  console.error("usage: bun scripts/selftest.ts dev | packaged [path/to/GGUF Trainer.app]");
  process.exit(1);
}

const scratch = mkdtempSync(join(tmpdir(), "gguf-trainer-selftest-run-"));
const results = join(scratch, "results.jsonl");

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
  env: { ...Bun.env, GGUF_TRAINER_APP_SELFTEST: results },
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

// The app has its own 30-minute limit; this one is the backstop for an app that
// never started the self-test at all.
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
  if (proc.exitCode !== null || proc.signalCode !== null) break;
  if (Date.now() > deadline) {
    console.error("the app never finished the self-test: ending it");
    process.kill(-proc.pid, "SIGTERM");
    break;
  }
  await Bun.sleep(500);
}

// It quits itself after the last step. A dev session or a launcher that stays
// behind afterwards is this script's to end.
const exited = await Promise.race([
  proc.exited.then(() => true),
  Bun.sleep(60_000).then(() => false),
]);
if (!exited) {
  console.log("the app did not exit within a minute of finishing: ending its process group");
  process.kill(-proc.pid, "SIGTERM");
}

const entries = read();
const steps = entries.flatMap((e) => (e.step ? [e.step] : []));
const failed = steps.filter((s) => s.pass === false);
const done = entries.find((e) => e.done !== undefined);
console.log(
  `\n${steps.filter((s) => s.pass === true).length} passed, ${failed.length} failed, ` +
    `${steps.filter((s) => s.pass === null).length} reported` +
    (done?.done ? "" : `; the self-test did not finish${done?.error ? `: ${done.error}` : ""}`),
);
process.exit(failed.length === 0 && done?.done === true && steps.length > 0 ? 0 : 1);
