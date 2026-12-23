// app/scripts/check-bundle.ts picks the app's own archive out of a build folder,
// and finds the built app and its launcher for `selftest packaged`. On Linux,
// `selftest packaged` also runs a fake app whose launcher installs it and exits,
// as the real one does: the run must follow the installed copy, in its own home.
//
// The Windows CI build failed this check with "more than one .tar.zst": a
// Windows build holds its installer, GGUF Trainer-Setup.tar.zst, at the top
// and the app bundle under GGUFTrainer/Resources. Each layout here is built on
// disk as the build leaves it and walked with the script's own walk(), so the
// paths are the ones the script sees.
//
// Run:  bun tests/app-bundle.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  builtApp,
  launcherIn,
  pickArchive,
  processesIn,
  stableBuild,
  walk,
} from "../app/scripts/check-bundle.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-bundle-pick-"));
let seq = 0;
/** A build folder holding `files` (empty), and what pickArchive makes of it. */
function pick(files: string[]): string {
  const dir = path.join(tmp, String(seq++));
  for (const f of files) {
    fs.mkdirSync(path.dirname(path.join(dir, f)), { recursive: true });
    fs.writeFileSync(path.join(dir, f), "");
  }
  try {
    const got = pickArchive(walk(dir));
    return got === null ? "none" : path.relative(dir, got).split(path.sep).join("/");
  } catch (e) {
    return `error: ${(e as Error).message}`;
  }
}

try {
  console.log("=== app bundle archive ===\n");
  const cases: [string, string[], string | RegExp][] = [
    [
      "Windows: the archive under Resources, not the installer at the top",
      [
        "GGUF Trainer-Setup.tar.zst",
        "GGUF Trainer-Setup.exe",
        "GGUFTrainer/Resources/3rfazhukpvrur.tar.zst",
        "GGUFTrainer/bin/launcher.exe",
      ],
      "GGUFTrainer/Resources/3rfazhukpvrur.tar.zst",
    ],
    [
      "macOS: the archive in Contents/Resources, beside a disk image",
      [
        "GGUF Trainer.app/Contents/Resources/25vo83az1hq1q.tar.zst",
        "GGUF Trainer.app/Contents/MacOS/launcher",
        "GGUFTrainer-stable.dmg",
      ],
      "GGUF Trainer.app/Contents/Resources/25vo83az1hq1q.tar.zst",
    ],
    ["no Resources archive: the one at the top", ["app.tar.zst", "x/launcher"], "app.tar.zst"],
    ["no archive at all: none, and the folder is searched as it is", ["engine/cli.ts"], "none"],
    [
      "two archives under Resources: refused",
      ["A/Resources/a.tar.zst", "B/Resources/b.tar.zst"],
      /^error: more than one app archive/,
    ],
    ["two at the top and none under Resources: refused", ["a.tar.zst", "b.tar.zst"], /^error/],
  ];
  for (const [name, files, want] of cases) {
    const got = pick(files);
    check(name, typeof want === "string" ? got === want : want.test(got), got);
  }

  // `selftest packaged` with no path starts the app of the one build/stable-*
  // folder, on every system: before, it looked for the macOS bundle only.
  console.log("\n=== packaged app lookup ===\n");
  /** A folder holding `files` (empty), and what the lookup makes of its build/. */
  function lookup(files: string[]): string {
    const dir = path.join(tmp, String(seq++));
    for (const f of files) {
      fs.mkdirSync(path.dirname(path.join(dir, f)), { recursive: true });
      fs.writeFileSync(path.join(dir, f), "");
    }
    try {
      const app = builtApp(stableBuild(path.join(dir, "build")));
      const rel = (p: string) => path.relative(dir, p).split(path.sep).join("/");
      return `${rel(app)} -> ${rel(launcherIn(app)!)}`;
    } catch (e) {
      return `error: ${(e as Error).message}`;
    }
  }
  const apps: [string, string[], string | RegExp][] = [
    [
      "Linux: the app folder and bin/launcher",
      [
        "build/stable-linux-x64/GGUFTrainer/bin/launcher",
        "build/stable-linux-x64/GGUFTrainer/Resources/app.tar.zst",
        "build/stable-linux-x64/GGUFTrainer/GGUFTrainer.desktop",
      ],
      "build/stable-linux-x64/GGUFTrainer -> build/stable-linux-x64/GGUFTrainer/bin/launcher",
    ],
    [
      "macOS: the bundle, not the disk image beside it",
      [
        "build/stable-macos-arm64/GGUF Trainer.app/Contents/MacOS/launcher",
        "build/stable-macos-arm64/GGUF Trainer.app/Contents/Resources/25vo8.tar.zst",
        "build/stable-macos-arm64/GGUFTrainer-stable.dmg",
      ],
      "build/stable-macos-arm64/GGUF Trainer.app -> " +
      "build/stable-macos-arm64/GGUF Trainer.app/Contents/MacOS/launcher",
    ],
    [
      "Windows: the app folder, not the installer beside it",
      [
        "build/stable-win-x64/GGUF Trainer-Setup.exe",
        "build/stable-win-x64/GGUF Trainer-Setup.tar.zst",
        "build/stable-win-x64/GGUFTrainer/bin/launcher.exe",
      ],
      "build/stable-win-x64/GGUFTrainer -> build/stable-win-x64/GGUFTrainer/bin/launcher.exe",
    ],
    ["no build: refused", ["cli.ts"], /^error: expected one build\/stable-\* folder, found 0/],
    [
      "two builds: refused",
      ["build/stable-linux-x64/A/bin/launcher", "build/stable-macos-arm64/B/bin/launcher"],
      /^error: expected one build\/stable-\* folder, found 2/,
    ],
    [
      "a build with no launcher in it: refused",
      ["build/stable-linux-x64/GGUFTrainer/Resources/a.tar.zst"],
      /^error: expected one app with a launcher in .*stable-linux-x64, found 0/,
    ],
  ];
  for (const [name, files, want] of apps) {
    const got = lookup(files);
    check(name, typeof want === "string" ? got === want : want.test(got), got);
  }

  console.log("\n=== selftest packaged, with an app that installs itself ===\n");
  if (process.platform !== "linux") {
    console.log("  skipped: only the Linux launcher installs the app");
  } else {
    const selftest = path.join(import.meta.dir, "../app/scripts/selftest.ts");
    /** Run `selftest packaged` on a fake Linux app whose installed copy runs `body`. */
    function fakeRun(body: string) {
      const app = path.join(tmp, String(seq++), "GGUFTrainer");
      fs.mkdirSync(path.join(app, "bin"), { recursive: true });
      // As the real launcher does: install into $XDG_DATA_HOME (by default
      // ~/.local/share), start the installed copy in a session of its own, and exit.
      fs.writeFileSync(
        path.join(app, "bin/launcher"),
        `#!/bin/sh\nd="\${XDG_DATA_HOME:-$HOME/.local/share}/gguf-trainer-fake-app"\n` +
          `mkdir -p "$d" && cp "$(dirname "$0")/app" "$d/app" || exit 1\n` +
          `setsid "$d/app" </dev/null >/dev/null 2>&1 &\n`,
        { mode: 0o755 },
      );
      fs.writeFileSync(
        path.join(app, "bin/app"),
        `#!/bin/sh\nr="$GGUF_TRAINER_APP_SELFTEST"\necho "{\\"start\\":{\\"home\\":\\"$HOME\\",\\"app\\":\\"$0\\"}}" >> "$r"\nsleep 2\n${body}\n`,
        { mode: 0o755 },
      );
      const t0 = Date.now();
      const run = Bun.spawnSync([process.execPath, selftest, "packaged", app], {
        env: { ...Bun.env, TMPDIR: tmp },
        timeout: 60_000,
      });
      const out = run.stdout.toString();
      const scratch = path.dirname(out.match(/^results: (.*)$/m)?.[1] ?? "");
      const start = JSON.parse(out.match(/^started: (.*)$/m)?.[1] ?? "{}");
      return { code: run.exitCode, out, ms: Date.now() - t0, left: processesIn(scratch), start };
    }

    const done = fakeRun(
      `echo '{"step":{"id":"a","name":"after the launcher","pass":true,"evidence":"-"}}' >> "$r"\n` +
        `echo '{"done":true}' >> "$r"`,
    );
    check(
      "the run waits for the installed copy, past the launcher's exit",
      done.code === 0 && done.out.includes("PASS a. after the launcher") &&
        done.out.includes("1 passed, 0 failed"),
      `exit ${done.code}: ${done.out.trim().split("\n").at(-1)}`,
    );
    check(
      "it installs into the run's own home folder, not the user's",
      [done.start.home, done.start.app].every((p) => `${p}`.startsWith(`${tmp}/`)),
      JSON.stringify(done.start),
    );
    check("nothing from the run is left running", done.left.length === 0, `${done.left}`);

    const died = fakeRun("exit 1");
    check(
      "an installed copy that ends without finishing ends the run",
      died.code === 1 && died.out.includes("did not finish") && died.ms < 30_000,
      `exit ${died.code} after ${died.ms} ms`,
    );
  }
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== app bundle archive checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} app bundle archive failures`);
