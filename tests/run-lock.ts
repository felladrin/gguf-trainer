// Two training runs on one --out would rename their checkpoints over each
// other, so a run takes `<out>.lock` first (issue #134). These checks need no
// GPU: the verdict on an existing lock is pure, the helper is plain file I/O,
// and a usage error exits before the adapter. tests/pretrain-sigint.ts covers
// the lock across real runs: a second run refused while the first trains, a
// dead pid's lock taken over, and the lock gone after every exit path.
//
// Run:  bun --no-install tests/run-lock.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { acquireRunLock, judgeRunLock, runLockPath } from "../src/io.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-run-lock-"));

/** A pid that existed and has exited: nothing runs under it now. */
function deadPid(): number {
  const r = Bun.spawnSync([process.execPath, "-e", ""]);
  return r.pid;
}

try {
  console.log("=== the verdict on an existing lock ===");
  const here = { host: "box", bootedAt: Date.UTC(2026, 11, 13, 9, 0) };
  const started = new Date(2026, 11, 13, 14, 2).getTime();
  const owner = { pid: 4242, host: "box", startedAt: started, command: "pretrain" };
  {
    const v = judgeRunLock("out.gguf", owner, here, () => true);
    check(
      "a live pid on this host holds the lock, with the issue's message",
      v.kind === "held" &&
        v.message ===
          "another run (pid 4242, started 2026-12-13 14:02) is writing out.gguf; " +
            "stop it first, or pick another --out",
      v.kind === "held" ? v.message : v.kind,
    );
  }
  {
    const v = judgeRunLock("out.gguf", owner, here, () => false);
    check(
      "a dead pid's lock is stale, and says which pid",
      v.kind === "stale" && v.line.includes("pid 4242") && v.line.includes("not running"),
      v.kind === "stale" ? v.line : v.kind,
    );
  }
  {
    // A power loss, then a reboot that hands the old pid to something else:
    // the pid is alive, but not the run that took the lock.
    const v = judgeRunLock(
      "out.gguf",
      { ...owner, startedAt: here.bootedAt - 3_600_000 },
      here,
      () => true,
    );
    check(
      "a lock from before this machine booted is stale even if its pid is alive",
      v.kind === "stale" && v.line.includes("before this machine booted"),
      v.kind === "stale" ? v.line : v.kind,
    );
  }
  {
    const v = judgeRunLock("out.gguf", { ...owner, host: "other" }, here, () => false);
    check(
      "a lock from another host is held, whatever this host's pids say",
      v.kind === "held" && v.message.includes("on other") && v.message.includes("pid 4242") &&
        v.message.includes("out.gguf.lock"),
      v.kind === "held" ? v.message : v.kind,
    );
  }
  {
    const v = judgeRunLock("out.gguf", null, here, () => true);
    check(
      "an unreadable lock is stale",
      v.kind === "stale" && v.line.includes("unreadable"),
      v.kind === "stale" ? v.line : v.kind,
    );
  }
  {
    // Created and not written yet: its run is between the two calls.
    const young = judgeRunLock("out.gguf", null, here, () => true, 100);
    const old = judgeRunLock("out.gguf", null, here, () => true, 60_000);
    check(
      "an unreadable lock younger than the write grace is held, an older one stale",
      young.kind === "held" && young.message.includes("has not written") && old.kind === "stale",
      young.kind === "held" ? young.message : young.kind,
    );
  }

  console.log("\n=== the lock file ===");
  const out = path.join(dir, "a.gguf");
  // Names under the working directory, not under `dir`: on Windows CI the temp
  // folder (C:) and the checkout (D:) are on different drives, and a relative
  // path between drives is the absolute one, which "./" then breaks.
  check(
    "the lock name is resolved, so out/a.gguf and ./out/a.gguf share one",
    runLockPath(path.join("out", "a.gguf")) === runLockPath(`.${path.sep}out${path.sep}a.gguf`) &&
      runLockPath(path.join("out", "a.gguf")) ===
        runLockPath(path.join(process.cwd(), "out", "a.gguf")) &&
      runLockPath(out) === `${path.resolve(out)}.lock`,
    runLockPath(path.join("out", "a.gguf")),
  );
  {
    const a = await acquireRunLock(out);
    check("a free --out is taken", a.kind === "taken" && a.line === undefined);
    const lock = JSON.parse(fs.readFileSync(runLockPath(out), "utf8"));
    check(
      "the lock names this process, host, start time and command",
      lock.pid === process.pid && lock.host === os.hostname() &&
        typeof lock.startedAt === "number" && typeof lock.command === "string",
      JSON.stringify(lock),
    );
    const b = await acquireRunLock(out);
    check(
      "a second take by a live process is refused",
      b.kind === "held" && b.message.includes(`pid ${process.pid}`),
      b.kind === "held" ? b.message : b.kind,
    );
    if (a.kind === "taken") a.release();
    check("release removes it", !fs.existsSync(runLockPath(out)));
  }
  {
    const pid = deadPid();
    fs.writeFileSync(
      runLockPath(out),
      JSON.stringify({ pid, host: os.hostname(), startedAt: Date.now(), command: "pretrain" }),
    );
    const a = await acquireRunLock(out);
    check(
      "a dead pid's lock is taken over with one line",
      a.kind === "taken" && a.line !== undefined && a.line.includes(`pid ${pid}`),
      a.kind === "taken" ? a.line ?? "no line" : a.message,
    );
    const lock = JSON.parse(fs.readFileSync(runLockPath(out), "utf8"));
    check("and the lock is now this process's", lock.pid === process.pid);
    if (a.kind === "taken") a.release();
  }
  {
    // Someone else's lock: release must not remove it.
    const a = await acquireRunLock(out);
    check("a free --out is taken again", a.kind === "taken");
    const theirs = JSON.stringify({ pid: deadPid(), host: "elsewhere", startedAt: 1 });
    fs.writeFileSync(runLockPath(out), theirs);
    if (a.kind === "taken") a.release();
    check(
      "release leaves a lock that is not this process's",
      fs.existsSync(runLockPath(out)) && fs.readFileSync(runLockPath(out), "utf8") === theirs,
    );
    fs.rmSync(runLockPath(out), { force: true });
  }

  console.log("\n=== runs that start at the same moment ===");
  // Real processes, released together by a shared start time: a lock checked in
  // one process says nothing about two racing. Each worker takes the lock,
  // holds it while the others try, and prints whether it got it. Both review
  // races on 0287e89 showed up within a few rounds: a lock seen before its
  // owner wrote it (fresh), and a stale lock removed after another run had
  // already replaced it (stale).
  {
    const io = path.join(root, "src", "io.ts");
    const worker = `
      const { acquireRunLock } = await import(${JSON.stringify(io)});
      const [out, at] = [process.argv[1], Number(process.argv[2])];
      while (Date.now() < at) {}
      const r = await acquireRunLock(out);
      console.log(r.kind);
      if (r.kind === "taken") await new Promise((ok) => setTimeout(ok, 900));
    `;
    const WORKERS = 12;
    const modes = ["fresh", "stale"] as const;
    const counts: Record<string, number[]> = { fresh: [], stale: [] };
    for (let round = 0; round < 3; round++) {
      // Both modes at once, on their own --out, to keep the test short.
      await Promise.all(modes.map(async (mode) => {
        const out = path.join(dir, `race-${mode}-${round}.gguf`);
        if (mode === "stale") {
          fs.writeFileSync(
            runLockPath(out),
            JSON.stringify({ pid: deadPid(), host: os.hostname(), startedAt: Date.now() }),
          );
        }
        const at = String(Date.now() + 700);
        const procs = Array.from(
          { length: WORKERS },
          () => Bun.spawn([process.execPath, "-e", worker, out, at], { stdout: "pipe" }),
        );
        const lines = await Promise.all(procs.map((p) => new Response(p.stdout).text()));
        await Promise.all(procs.map((p) => p.exited));
        counts[mode].push(lines.filter((l) => l.trim() === "taken").length);
      }));
    }
    for (const mode of modes) {
      check(
        `${WORKERS} runs started together on one --out (${mode} lock): exactly one takes it, every round`,
        counts[mode].every((n) => n === 1),
        `holders per round: ${counts[mode].join(", ")}`,
      );
    }
  }
  {
    // The settle window, without a race to win: another run that judged an
    // older lock stale removes this run's new lock 100 ms after it was written
    // and writes its own. The taker must see that and back off.
    const out = path.join(dir, "late.gguf");
    const taking = acquireRunLock(out); // creates and writes before it first waits
    // The rival is the parent process: alive, on this host, and never this pid.
    // With this pid it could only differ from the taker by start time, and both
    // ways of making that differ failed: 1 ms earlier collides when Date.now()
    // ticks between the two calls (about 1 run in 40), and a minute earlier is
    // before boot on a CI runner up for less than a minute, so it reads as stale.
    const theirs = { pid: process.ppid, host: os.hostname(), startedAt: Date.now() };
    await new Promise((ok) => setTimeout(ok, 100));
    fs.rmSync(runLockPath(out));
    fs.writeFileSync(runLockPath(out), JSON.stringify(theirs));
    const r = await taking;
    check(
      "a run whose lock was replaced 100 ms after it took it backs off",
      r.kind === "held" && r.message.includes(`pid ${process.ppid}`),
      r.kind === "held" ? r.message : "took it",
    );
    if (r.kind === "taken") r.release();
    fs.rmSync(runLockPath(out), { force: true });
  }
  if (process.platform === "win32") {
    console.log(
      "  SKIP SIGTERM removes the lock: Windows has no signals between processes, and a kill " +
        "with SIGTERM terminates the child, so no handler runs. The lock stays, and the next " +
        "run takes it over because its pid is gone.",
    );
  } else {
    // SIGTERM skips the exit handlers; the lock must go anyway, and the process
    // must still die of the signal (the app reports "stopped by SIGTERM").
    const out = path.join(dir, "term.gguf");
    const io = path.join(root, "src", "io.ts");
    const p = Bun.spawn([
      process.execPath,
      "-e",
      `const { acquireRunLock } = await import(${JSON.stringify(io)});
       const r = await acquireRunLock(process.argv[1]);
       console.log(r.kind);
       setTimeout(() => {}, 10000);`,
      out,
    ], { stdout: "pipe" });
    const reader = p.stdout.getReader();
    const first = new TextDecoder().decode((await reader.read()).value);
    const held = fs.existsSync(runLockPath(out));
    p.kill("SIGTERM");
    await p.exited;
    check(
      "SIGTERM removes the lock, and the run still dies of SIGTERM",
      first.trim() === "taken" && held && !fs.existsSync(runLockPath(out)) &&
        p.signalCode === "SIGTERM",
      `printed ${first.trim()}, held ${held}, signal ${p.signalCode}, code ${p.exitCode}`,
    );
  }

  console.log("\n=== the CLI ===");
  function cli(...args: string[]) {
    return Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args], {
      cwd: dir,
    });
  }
  {
    fs.writeFileSync(
      path.join(dir, "held.gguf.lock"),
      JSON.stringify({ pid: process.pid, host: os.hostname(), startedAt: Date.now() }),
    );
    const r = cli("pretrain", "--data", "missing.tokens", "--out", "held.gguf", "--steps", "1");
    const err = r.stderr.toString();
    check(
      "pretrain on a held --out exits 1 before reading anything",
      r.exitCode === 1 && err.includes(`another run (pid ${process.pid}`) &&
        err.includes("held.gguf") && !err.includes("missing.tokens"),
      `code=${r.exitCode} ${err.trim()}`,
    );
    check(
      "and leaves the other run's lock in place",
      fs.existsSync(path.join(dir, "held.gguf.lock")),
    );
  }
  {
    // grpo writes the same checkpoint pair, so it takes the same lock: a run on
    // the --out (pretrain, finetune or another grpo) refuses it before anything
    // is read, and a dead run's lock is taken over and removed at exit.
    const grpo = (out: string) =>
      cli(
        "grpo",
        "--resume",
        "missing.gguf",
        "--data",
        "missing.jsonl",
        "--out",
        out,
        "--updates",
        "1",
      );
    const r = grpo("held.gguf");
    const err = r.stderr.toString();
    check(
      "grpo on a held --out exits 1 before reading anything",
      r.exitCode === 1 && err.includes("another run") && !err.includes("missing"),
      `code=${r.exitCode} ${err.trim()}`,
    );
    const dead = deadPid();
    fs.writeFileSync(
      path.join(dir, "dead.gguf.lock"),
      JSON.stringify({ pid: dead, host: os.hostname(), startedAt: Date.now() }),
    );
    const t = grpo("dead.gguf");
    check(
      "grpo takes over a dead run's lock and removes it at exit",
      t.stdout.toString().includes(`took over`) && t.exitCode === 1 &&
        !fs.existsSync(path.join(dir, "dead.gguf.lock")),
      `code=${t.exitCode} ${(t.stdout.toString() + t.stderr.toString()).trim()}`,
    );
  }
  {
    // --dry-run (#149) writes nothing, so it neither takes the lock nor is refused
    // by one: on a held --out it gets as far as the data, and the lock is untouched.
    const held = fs.readFileSync(path.join(dir, "held.gguf.lock"), "utf8");
    const r = cli(
      "pretrain",
      "--dry-run",
      "--data",
      "missing.tokens",
      "--out",
      "held.gguf",
      "--steps",
      "1",
    );
    const err = r.stderr.toString();
    check(
      "a --dry-run on a held --out is not refused by the lock",
      r.exitCode === 1 && err.includes("missing.tokens") && !err.includes("another run"),
      `code=${r.exitCode} ${err.trim()}`,
    );
    check(
      "and leaves the other run's lock as it was",
      fs.readFileSync(path.join(dir, "held.gguf.lock"), "utf8") === held,
    );
  }
  {
    const r = cli(
      "pretrain",
      "--data",
      "missing.tokens",
      "--out",
      "nowhere/x.gguf",
      "--steps",
      "1",
    );
    const err = r.stderr.toString();
    check(
      "an --out in a missing folder is a usage error naming the folder, not the lock",
      r.exitCode === 1 && err.includes("the folder of --out does not exist") &&
        err.includes("nowhere") && !err.includes(".lock"),
      `code=${r.exitCode} ${err.trim()}`,
    );
  }
  // Through the run manifest (#192): the folder of --out stays the user's, so a
  // refused run leaves neither a folder nor a lock nor a manifest behind.
  for (
    const [name, args] of [
      ["pretrain", ["--data", "missing.tokens", "--steps", "1"]],
      ["grpo", ["--resume", "missing.gguf", "--data", "missing.jsonl", "--updates", "1"]],
    ] as const
  ) {
    const r = cli(name, ...args, "--out", `new-${name}/x.gguf`);
    check(
      `a refused ${name} on a new --out folder leaves no folder, lock or manifest`,
      r.exitCode === 1 && r.stderr.toString().includes("the folder of --out does not exist") &&
        !fs.existsSync(path.join(dir, `new-${name}`)),
      `code=${r.exitCode} ${r.stderr.toString().trim()}`,
    );
  }
  {
    const r = cli("pretrain", "--data", "missing.tokens", "--out", "die.gguf", "--steps", "1");
    check(
      "an error exit (die) removes the run's own lock",
      r.exitCode === 1 && r.stderr.toString().includes("missing.tokens") &&
        !fs.existsSync(path.join(dir, "die.gguf.lock")),
      `code=${r.exitCode} ${r.stderr.toString().trim()}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(failures === 0 ? "\n=== run-lock checks passed ===" : `\n=== ${failures} FAILURES ===`);
if (failures > 0) throw new Error(`${failures} run-lock failures`);
