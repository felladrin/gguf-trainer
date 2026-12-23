// app/scripts/check-bundle.ts picks the app's own archive out of a build folder,
// and finds the built app and its launcher for `selftest packaged`.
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
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== app bundle archive checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} app bundle archive failures`);
