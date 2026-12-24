// app/scripts/check-bundle.ts picks the app's own archive out of a build folder,
// and finds the built app and its launcher for `selftest packaged`. On Linux,
// `selftest packaged` also runs a fake app whose launcher installs it and exits,
// as the real one does: the run must follow the installed copy, in its own home,
// and end that copy if it stays, but not a `tail` that only names its folder.
// After a pass it removes its own folder and the app's; after a failure it
// keeps both and names them. `selftest dev` on Linux gives the app a home inside
// its run folder, where the window keeps its WebKit data, and leaves
// Electrobun's toolchain where it is. An app whose window never opens is ended
// at the start limit, with SIGKILL when it ignores SIGTERM, in either mode; a dev
// run exits only once the killed app is reaped.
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
  runFolders,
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

  // After a pass, the script removes its own folder and the app's, and only
  // those: the app's is named by the start entry, and must be one it made.
  console.log("\n=== the folders a passing run removes ===\n");
  const t = path.join("/", "tmp");
  const run = path.join(t, "gguf-trainer-selftest-run-abc");
  const own = path.join(t, "gguf-trainer-selftest-xyz");
  const start = (userData: unknown, workspace: unknown) => ({ userData, workspace, bun: "1" });
  const folderCases: [string, Record<string, unknown> | undefined, string[]][] = [
    [
      "the start entry's folder, made by the app",
      start(path.join(own, "userdata"), path.join(own, "workspace")),
      [run, own],
    ],
    ["no start entry (the app never started): its own only", undefined, [run]],
    [
      "data and workspace in different folders: its own only",
      start(path.join(own, "userdata"), path.join(t, "gguf-trainer-selftest-other", "workspace")),
      [run],
    ],
    [
      "a folder outside the temporary folder: its own only",
      start(
        "/home/me/gguf-trainer-selftest-a/userdata",
        "/home/me/gguf-trainer-selftest-a/workspace",
      ),
      [run],
    ],
    [
      "a folder the app did not make: its own only",
      start(path.join(t, "Documents", "userdata"), path.join(t, "Documents", "workspace")),
      [run],
    ],
    [
      "the script's own folder named again: once",
      start(path.join(run, "userdata"), path.join(run, "workspace")),
      [run],
    ],
    ["paths that are not text: its own only", start(1, null), [run]],
  ];
  for (const [name, entry, want] of folderCases) {
    const got = runFolders(run, entry, t);
    check(name, JSON.stringify(got) === JSON.stringify(want), got.join(", "));
  }

  console.log("\n=== the start limit's setting ===\n");
  const bad = Bun.spawnSync(
    [process.execPath, path.join(import.meta.dir, "../app/scripts/selftest.ts"), "packaged", tmp],
    { env: { ...Bun.env, TMPDIR: tmp, GGUF_TRAINER_APP_SELFTEST_START_MS: "5m" } },
  );
  check(
    "a start limit that is not a whole number of ms is refused before anything starts",
    bad.exitCode === 1 && bad.stderr.toString().includes(`not "5m"`) &&
      !fs.readdirSync(tmp).some((n) => n.startsWith("gguf-trainer-selftest-run-")),
    `exit ${bad.exitCode}: ${bad.stderr.toString().trim()}`,
  );

  console.log("\n=== selftest packaged, with an app that installs itself ===\n");
  if (process.platform !== "linux") {
    console.log("  skipped: only the Linux launcher installs the app");
  } else {
    const selftest = path.join(import.meta.dir, "../app/scripts/selftest.ts");
    /** Run `selftest packaged` on a fake Linux app whose installed copy writes
     * its start entry (unless `start` is false), then runs `body`, with a
     * `tail -F` on the results file it prints for the whole run. With `deaf`,
     * the copy ignores SIGTERM from its first line. */
    async function fakeRun(
      body: string,
      opts: { start?: boolean; deaf?: boolean; env?: Record<string, string> } = {},
    ) {
      const app = path.join(tmp, String(seq++), "GGUFTrainer");
      fs.mkdirSync(path.join(app, "bin"), { recursive: true });
      // As the real launcher does: install into $XDG_DATA_HOME (by default
      // ~/.local/share), start the installed copy in a session of its own, and
      // exit. The copy runs on a shell copied in with it, as the real one runs
      // its own Bun: its executable is inside the install.
      fs.writeFileSync(
        path.join(app, "bin/launcher"),
        `#!/bin/sh\nd="\${XDG_DATA_HOME:-$HOME/.local/share}/gguf-trainer-fake-app"\n` +
          `mkdir -p "$d" && cp "$(dirname "$0")/app" "$(command -v sh)" "$d" || exit 1\n` +
          `setsid "$d/sh" "$d/app" </dev/null >/dev/null 2>&1 &\n`,
        { mode: 0o755 },
      );
      // Its data and workspace in a folder of its own, as selftestSetup makes them,
      // and named by its start entry, which a window that never opens never writes.
      const startEntry = opts.start === false
        ? ""
        : `echo "{\\"start\\":{\\"home\\":\\"$HOME\\",\\"app\\":\\"$0\\",` +
          `\\"userData\\":\\"$b/userdata\\",\\"workspace\\":\\"$b/workspace\\"}}" >> "$r"\n`;
      // A trap in `body` would come after the sleep below: a SIGTERM during the
      // sleep would end the copy before it ignores the signal (CI hit that).
      fs.writeFileSync(
        path.join(app, "bin/app"),
        (opts.deaf ? `trap '' TERM\n` : "") +
          `r="$GGUF_TRAINER_APP_SELFTEST"\n` +
          `b=$(mktemp -d "$TMPDIR/gguf-trainer-selftest-XXXXXX") && mkdir "$b/userdata" "$b/workspace"\n` +
          `${startEntry}sleep 2\n${body}\n`,
      );
      const selftestFolders = () =>
        new Set(fs.readdirSync(tmp).filter((n) => n.startsWith("gguf-trainer-selftest-")));
      const before = selftestFolders();
      const t0 = Date.now();
      const run = Bun.spawn([process.execPath, selftest, "packaged", app], {
        env: { ...Bun.env, TMPDIR: tmp, ...opts.env },
        stdout: "pipe",
        stderr: "pipe",
      });
      const errText = new Response(run.stderr).text();
      // Someone following the run the way the script invites: it names the run
      // folder, but it is not the app, so it must be neither waited for nor ended.
      let out = "";
      let tail: Bun.Subprocess | undefined;
      const decoder = new TextDecoder();
      const timer = setTimeout(() => run.kill(), 90_000);
      for await (const chunk of run.stdout) {
        out += decoder.decode(chunk);
        const results = out.match(/^results: (.*)$/m)?.[1];
        if (results && !tail) {
          tail = Bun.spawn(["tail", "-F", results], { stdout: "ignore", stderr: "ignore" });
        }
      }
      await run.exited;
      clearTimeout(timer);
      const err = await errText;
      const results = out.match(/^results: (.*)$/m)?.[1];
      const left = results ? processesIn(path.dirname(results)) : [];
      // SIGKILL: what is left may ignore SIGTERM, as a hung app does.
      for (const pid of left) process.kill(pid, "SIGKILL");
      const tailEnded = await Promise.race([
        tail?.exited.then(() => true) ?? true,
        Bun.sleep(500).then(() => false),
      ]);
      tail?.kill();
      const start = JSON.parse(out.match(/^started: (.*)$/m)?.[1] ?? "{}");
      /** The run's folders still in the temporary folder: its own and the app's. */
      const made = [...selftestFolders()].filter((n) => !before.has(n)).map((n) =>
        path.join(tmp, n)
      );
      const last = out.trim().split("\n").slice(-2);
      return {
        code: run.exitCode,
        out,
        err,
        ms: Date.now() - t0,
        left,
        start,
        tailEnded,
        made,
        last,
      };
    }

    const done = await fakeRun(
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
    check(
      "a pass removes the run's folder and the app's, and says so",
      done.made.length === 0 &&
        /^removed: \S+gguf-trainer-selftest-run-\S+ \S+$/.test(done.last[1]),
      `left [${done.made}], last line: ${done.last[1]}`,
    );

    // A pass whose app folder cannot be removed (here a folder without write
    // permission; on Windows a file still held open) still passes, and the
    // kept line names the folder and the error.
    const locked = await fakeRun(
      `mkdir "$b/workspace/locked" && touch "$b/workspace/locked/f" && chmod 555 "$b/workspace/locked"\n` +
        `echo '{"step":{"id":"a","name":"locked","pass":true,"evidence":"-"}}' >> "$r"\n` +
        `echo '{"done":true}' >> "$r"`,
    );
    for (const f of locked.made) {
      const dir = path.join(f, "workspace", "locked");
      if (fs.existsSync(dir)) fs.chmodSync(dir, 0o755);
    }
    check(
      "a pass whose folder cannot be removed still passes, and the kept line says why",
      locked.code === 0 && locked.made.length === 1 &&
        locked.last.includes(`kept: ${locked.made[0]} (could not remove: EACCES)`) &&
        locked.last.some((l) => /^removed: \S+gguf-trainer-selftest-run-\S+$/.test(l)),
      `exit ${locked.code}, left [${locked.made}], last lines: ${locked.last.join(" | ")}` +
        (locked.err.trim() ? `, stderr: ${locked.err.trim().split("\n")[0]}` : ""),
    );

    const died = await fakeRun("exit 1");
    check(
      "an installed copy that ends without finishing ends the run, whatever names its folder",
      died.code === 1 && died.out.includes("did not finish") && died.ms < 30_000 &&
        !died.tailEnded,
      `exit ${died.code} after ${died.ms} ms, tail ${died.tailEnded ? "ended" : "running"}`,
    );
    check(
      "a failed run keeps both folders, and its last lines name them",
      died.made.length === 2 &&
        died.made.every((f) => died.last.includes(`kept: ${f}`)),
      `kept [${died.made}], last lines: ${died.last.join(" | ")}`,
    );

    // A copy that finishes and never quits: the script waits its minute, then
    // ends the copy, and only the copy.
    const stays = await fakeRun(
      `echo '{"step":{"id":"a","name":"stays","pass":true,"evidence":"-"}}' >> "$r"\n` +
        `echo '{"done":true}' >> "$r"\nwhile :; do sleep 1; done`,
    );
    check(
      "a copy that does not quit is ended, and only it",
      stays.code === 0 && stays.out.includes("did not exit within a minute") &&
        stays.left.length === 0 && !stays.tailEnded && stays.made.length === 0,
      `exit ${stays.code}, left [${stays.left}], tail ${stays.tailEnded ? "ended" : "running"}, ` +
        `folders [${stays.made}]`,
    );

    // A window that never opens writes no start entry: the run ends the app at
    // the start limit, not at its 35-minute backstop, and says why.
    const never = await fakeRun("while :; do sleep 1; done", {
      start: false,
      env: { GGUF_TRAINER_APP_SELFTEST_START_MS: "3000", DISPLAY: ":42" },
    });
    check(
      "an app whose window never opens is ended at the start limit, and the run says why",
      never.code === 1 && never.err.includes("window never opened within 3 s (DISPLAY is :42)") &&
        never.ms < 30_000 && never.left.length === 0 && !never.tailEnded &&
        !never.err.includes("SIGKILL"),
      `exit ${never.code} after ${never.ms} ms, left [${never.left}]: ${never.err.trim()}`,
    );

    // A hung app ignores SIGTERM (Electrobun handles it on the thread that
    // hangs): 10 s later it gets SIGKILL.
    const deaf = await fakeRun("while :; do sleep 1; done", {
      start: false,
      deaf: true,
      env: { GGUF_TRAINER_APP_SELFTEST_START_MS: "2000" },
    });
    check(
      "an app that ignores SIGTERM gets SIGKILL 10 s later, and nothing is left",
      deaf.code === 1 && deaf.err.includes("window never opened") &&
        deaf.err.includes("sending SIGKILL") && deaf.left.length === 0 && deaf.ms < 30_000,
      `exit ${deaf.code} after ${deaf.ms} ms, left [${deaf.left}]: ${deaf.err.trim()}`,
    );

    // The limit is for the start only: a run that started keeps going past it.
    const slow = await fakeRun(
      `sleep 3\necho '{"step":{"id":"a","name":"slow","pass":true,"evidence":"-"}}' >> "$r"\n` +
        `echo '{"done":true}' >> "$r"`,
      { env: { GGUF_TRAINER_APP_SELFTEST_START_MS: "2000" } },
    );
    check(
      "a run that started keeps going past the start limit",
      slow.code === 0 && !slow.err.includes("never opened") && slow.ms > 5000,
      `exit ${slow.code} after ${slow.ms} ms`,
    );
  }

  console.log("\n=== selftest dev, with a fake app ===\n");
  if (process.platform !== "linux") {
    console.log("  skipped: the run gets a home of its own on Linux only");
  } else {
    /** A copy of the script beside a fake app whose `bun run dev` runs `devScript`:
     * the script finds the app from its own folder. */
    function devApp(devScript: string) {
      const app = path.join(tmp, String(seq++), "app");
      for (
        const f of ["scripts/selftest.ts", "scripts/check-bundle.ts", "src/shared/failures.ts"]
      ) {
        fs.mkdirSync(path.dirname(path.join(app, f)), { recursive: true });
        fs.copyFileSync(path.join(import.meta.dir, "../app", f), path.join(app, f));
      }
      fs.writeFileSync(
        path.join(app, "package.json"),
        JSON.stringify({ scripts: { dev: "sh dev.sh" } }),
      );
      fs.writeFileSync(path.join(app, "dev.sh"), devScript);
      return app;
    }
    /** Run the script for a fake app whose `bun run dev` runs `devScript`. */
    function devRun(devScript: string, env: Record<string, string | undefined>) {
      const app = devApp(devScript);
      const t0 = Date.now();
      const run = Bun.spawnSync([process.execPath, path.join(app, "scripts/selftest.ts"), "dev"], {
        env: { ...env, TMPDIR: tmp },
        timeout: 90_000,
      });
      const out = run.stdout.toString();
      const runDir = path.dirname(out.match(/^results: (.*)$/m)?.[1] ?? "");
      return { code: run.exitCode, out, err: run.stderr.toString(), runDir, ms: Date.now() - t0 };
    }

    // The fake app reports the folders it was given.
    const vars = [
      "HOME",
      "XDG_DATA_HOME",
      "XDG_CONFIG_HOME",
      "XDG_CACHE_HOME",
      "XDG_STATE_HOME",
      "HUTCH_HOME",
    ];
    // With no HUTCH_HOME or DASH_HOME of its own, the toolchain is the one in ~/.hutch.
    const { HUTCH_HOME: _hutch, DASH_HOME: _dash, ...outer } = Bun.env;
    const homes = devRun(
      `r="$GGUF_TRAINER_APP_SELFTEST"\n` +
        `echo "{\\"start\\":{${vars.map((v) => `\\"${v}\\":\\"$${v}\\"`).join(",")}}}" >> "$r"\n` +
        `echo '{"step":{"id":"a","name":"dev","pass":true,"evidence":"-"}}' >> "$r"\n` +
        `echo '{"done":true}' >> "$r"\n`,
      outer,
    );
    const start = JSON.parse(homes.out.match(/^started: (.*)$/m)?.[1] ?? "{}");
    check(
      "HOME and the XDG folders are inside the run folder, and the toolchain stays in ~/.hutch",
      homes.code === 0 &&
        vars.slice(0, -1).every((v) => `${start[v]}`.startsWith(`${homes.runDir}/`)) &&
        start.HUTCH_HOME === path.join(os.homedir(), ".hutch"),
      `exit ${homes.code}: ${JSON.stringify(start)}`,
    );

    // A dev app that hangs before its window, as Electrobun's does on a display
    // that never answers: it ignores SIGTERM and stays in the process group of
    // `bun run dev`, while what started it (here the dev.sh shell) ends on
    // SIGTERM, and `bun run dev` with it. Once dev.sh ends, the app's parent is
    // init or a subreaper, and a killed process stays there as a zombie until that
    // parent reaps it: here the parent is fixtures/subreaper.py, which reaps every
    // 500 ms, and the run must not exit before the reap. fixtures/hung-dev-app.ts
    // runs the script and checks for the app before that reap can come.
    const python = Bun.which("python3");
    if (!python) {
      console.log(
        "SKIP: python3 not found, so the hung dev app check was skipped (python3 adopts the " +
          "app as a slow subreaper).",
      );
    } else {
      const app = devApp(
        `sh -c 'echo $$ > "$(dirname "$GGUF_TRAINER_APP_SELFTEST")/app.pid"; ` +
          `trap "" TERM; while :; do sleep 1; done' &\nwait\n`,
      );
      const fixtures = path.join(import.meta.dir, "fixtures");
      const run = Bun.spawnSync([
        python,
        "-I",
        path.join(fixtures, "subreaper.py"),
        "0.5",
        process.execPath,
        path.join(fixtures, "hung-dev-app.ts"),
        app,
      ], {
        env: { ...outer, GGUF_TRAINER_APP_SELFTEST_START_MS: "2000", TMPDIR: tmp },
        timeout: 90_000,
      });
      const out = run.stdout.toString().trim();
      const hung = JSON.parse(out.split("\n").at(-1) || "{}");
      check(
        "a hung dev app that ignores SIGTERM is ended with SIGKILL, and reaped",
        run.exitCode === 0 && hung.code === 1 &&
          hung.err.includes("window never opened within 2 s") &&
          hung.err.includes("sending SIGKILL") && hung.alive === false && hung.ms < 30_000,
        `exit ${hung.code} after ${hung.ms} ms, app ${hung.alive ? "still there" : "ended"}: ` +
          `${hung.err ?? out}`.trim().replaceAll("\n", " | ") +
          (run.exitCode === 0 ? "" : ` | subreaper exit ${run.exitCode}: ${run.stderr}`),
      );
    }
  }
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== app bundle archive checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} app bundle archive failures`);
