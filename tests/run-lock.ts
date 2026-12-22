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

  console.log("\n=== the lock file ===");
  const out = path.join(dir, "a.gguf");
  check(
    "the lock name is resolved, so out/a.gguf and ./out/a.gguf share one",
    runLockPath(path.relative(process.cwd(), out)) ===
        runLockPath(`./${path.relative(process.cwd(), out)}`) &&
      runLockPath(out) === `${path.resolve(out)}.lock`,
    runLockPath(out),
  );
  {
    const a = acquireRunLock(out);
    check("a free --out is taken", a.kind === "taken" && a.line === undefined);
    const lock = JSON.parse(fs.readFileSync(runLockPath(out), "utf8"));
    check(
      "the lock names this process, host, start time and command",
      lock.pid === process.pid && lock.host === os.hostname() &&
        typeof lock.startedAt === "number" && typeof lock.command === "string",
      JSON.stringify(lock),
    );
    const b = acquireRunLock(out);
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
    const a = acquireRunLock(out);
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
    const a = acquireRunLock(out);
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
