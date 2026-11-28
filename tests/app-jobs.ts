// The desktop app's job runner (app/src/bun/jobs.ts), without Electrobun: the
// one-GPU-job queue, cancel escalation, what quitting does, the scheduler's
// guards, persistence across a restart, and the login-shell PATH lookup.
//
// Most cases inject a fake spawn and a fake clock, so a 120 s grace period
// takes no time. One case runs real processes, because a process-group kill
// is only proven by a grandchild that is really gone.
//
// Run:  bun tests/app-jobs.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  ADOPTED_POLL_MS,
  CANCEL_GRACE_MS,
  type Child,
  JobRunner,
  KILL_GRACE_MS,
  type Signal,
} from "../app/src/bun/jobs.ts";
import { loginShellPath } from "../app/src/bun/shell-path.ts";
import { type JobState, newJob } from "../app/src/shared/jobs.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";
import { formatCkptLine, formatStepLine, STOP_LINE } from "../src/train/progress.ts";

let failures = 0;
function check(what: string, ok: boolean, detail = ""): void {
  if (!ok) failures++;
  console.log(`  ${ok ? "ok  " : "FAIL"} ${what}${detail ? `  ${detail}` : ""}`);
}

const SCHEMA = parseSchema(JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts"))));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-app-jobs-"));
const enc = new TextEncoder();

class FakeChild implements Child {
  readonly stdout: ReadableStream<Uint8Array>;
  readonly stderr: ReadableStream<Uint8Array>;
  readonly exited: Promise<unknown>;
  exitCode: number | null = null;
  signalCode: string | number | null = null;
  readonly signals: Signal[] = [];
  private out!: ReadableStreamDefaultController<Uint8Array>;
  private err!: ReadableStreamDefaultController<Uint8Array>;
  private resolveExit!: () => void;
  constructor(readonly pid: number, readonly argv: string[]) {
    this.stdout = new ReadableStream({ start: (c) => void (this.out = c) });
    this.stderr = new ReadableStream({ start: (c) => void (this.err = c) });
    this.exited = new Promise<void>((r) => (this.resolveExit = r));
  }
  print(line: string) {
    this.out.enqueue(enc.encode(line + "\n"));
  }
  exit(code: number | null, signal: string | null = null) {
    this.exitCode = code;
    this.signalCode = signal;
    this.out.close();
    this.err.close();
    this.resolveExit();
  }
  kill(signal: Signal) {
    this.signals.push(signal);
  }
}

/** A runner over a fresh runs folder, with a fake spawn, signals and clock. */
interface FakeOpts {
  throwFor?: (argv: string[]) => boolean;
  /** Which runs recorded by an earlier session are still alive. Default: none. */
  alive?: (job: JobState) => boolean;
}

function fakeRunner(name: string, o: FakeOpts = {}) {
  const runsDir = path.join(tmp, name, "runs");
  const spawned: FakeChild[] = [];
  /** Every signal sent, by pid: also the ones to runs this runner did not spawn. */
  const kills: { pid: number; pgid: number | null; signal: Signal }[] = [];
  let clock = 1_000_000;
  const timers: { at: number; fn: () => void }[] = [];
  const runner = new JobRunner({
    runsDir,
    cli: "cli.ts",
    env: {},
    schema: async () => SCHEMA,
    workspace: () => path.join(tmp, name, "workspace"),
    onUpdate: () => {},
    onLines: () => {},
    spawn: (argv) => {
      if (o.throwFor?.(argv)) throw new Error("spawn refused");
      const c = new FakeChild(spawned.length + 1, argv);
      spawned.push(c);
      return c;
    },
    kill: (pid, pgid, signal) => {
      kills.push({ pid, pgid, signal });
      spawned.find((c) => c.pid === pid)?.kill(signal);
    },
    alive: o.alive ?? (() => false),
    now: () => clock,
    after: (ms, fn) => void timers.push({ at: clock + ms, fn }),
  });
  /** Move the fake clock and fire every timer that comes due, in order. */
  const advance = (ms: number) => {
    const end = clock + ms;
    for (;;) {
      const due = timers.filter((t) => t.at <= end).sort((a, b) => a.at - b.at)[0];
      if (!due) break;
      timers.splice(timers.indexOf(due), 1);
      clock = due.at;
      due.fn();
    }
    clock = end;
  };
  const job = (id: string) => runner.list().find((j) => j.id === id)!;
  return { runner, runsDir, spawned, kills, advance, job };
}

/** Let the stream pumps and exit handlers run. */
async function settle(until: () => boolean = () => false) {
  for (let i = 0; i < 200 && !until(); i++) await Bun.sleep(1);
}

const command = (c: FakeChild) => c.argv[3];
const ckpt = (step: number) =>
  formatCkptLine({
    step,
    file: "m.gguf",
    bytes: 1e6,
    optBytes: 2e6,
    loss: 3,
    rate: 1,
    etaSec: 10,
    mem: { pool: 0, state: 0, total: 0 },
  });

try {
  console.log("one GPU job at a time; jobs without the GPU start at once");
  {
    const { runner, spawned, job } = fakeRunner("queue");
    const g1 = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const g2 = await runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    const n = await runner.start("tokenize", ["--text", "a.txt", "--out", "a"]);
    check(
      "the first GPU job and the CPU job run, the second GPU job waits",
      job(g1.id).status === "running" && job(n.id).status === "running" &&
        job(g2.id).status === "queued",
      spawned.map(command).join(", "),
    );
    spawned[0].exit(0);
    await settle(() => spawned.length === 3);
    check("the second GPU job starts when the first exits", job(g2.id).status === "running");
    check("each job spawned once", spawned.length === 3, `${spawned.length} spawns`);
    runner.shutdown();
  }

  console.log("cancel: SIGINT, then SIGTERM after the grace period, then SIGKILL");
  {
    const { runner, spawned, advance, job } = fakeRunner("cancel");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const child = spawned[0];
    child.print(formatStepLine(10, 3, 1, 1, 100));
    runner.cancel(a.id);
    runner.cancel(a.id);
    check(
      "one SIGINT, even when Cancel is pressed twice",
      child.signals.join() === "SIGINT",
      child.signals.join(),
    );
    advance(CANCEL_GRACE_MS - 1);
    check("nothing more before the grace period ends", child.signals.length === 1);
    advance(1);
    check("SIGTERM when it ends", child.signals.join() === "SIGINT,SIGTERM");
    check("the job records the fallback", job(a.id).escalated === "SIGTERM");
    advance(KILL_GRACE_MS);
    check("SIGKILL after that", child.signals.join() === "SIGINT,SIGTERM,SIGKILL");
    child.exit(null, "SIGKILL");
    await settle(() => job(a.id).status !== "running");
    check("the job is cancelled", job(a.id).status === "cancelled", job(a.id).status);

    const b = await runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    const childB = spawned[1];
    runner.cancel(b.id);
    childB.print(ckpt(12));
    childB.exit(2);
    await settle(() => job(b.id).status !== "running");
    advance(CANCEL_GRACE_MS + KILL_GRACE_MS);
    check(
      "a job that saves its checkpoint and exits 2 in time gets SIGINT only",
      childB.signals.join() === "SIGINT" && job(b.id).escalated === null,
      childB.signals.join(),
    );
    check(
      "it is cancelled, with that checkpoint",
      job(b.id).status === "cancelled" && job(b.id).exitCode === 2 &&
        job(b.id).lastCkpt?.step === 12,
    );

    console.log("cancel after the stop line: no timer, and a second press stops at once");
    const c = await runner.start("pretrain", ["--data", "a.tokens", "--out", "e.gguf"]);
    const childC = spawned[2];
    childC.print(formatStepLine(20, 3, 1, 1, 100));
    runner.cancel(c.id);
    childC.print(`${STOP_LINE}: finishing this step and saving a checkpoint.`);
    await settle(() => job(c.id).stopAcknowledged === true);
    check("the job records the acknowledgement", job(c.id).stopAcknowledged === true);
    advance(60 * 60_000);
    check(
      "an acknowledged stop is never escalated, however long the save takes",
      childC.signals.join() === "SIGINT" && job(c.id).escalated === null,
      childC.signals.join(),
    );
    runner.cancel(c.id);
    check(
      "a second press then sends SIGINT again, the CLI's exit-at-once path",
      childC.signals.join() === "SIGINT,SIGINT" && job(c.id).escalated === "SIGINT",
      childC.signals.join(),
    );
    runner.cancel(c.id);
    advance(CANCEL_GRACE_MS + KILL_GRACE_MS);
    check(
      "and nothing after that",
      childC.signals.join() === "SIGINT,SIGINT",
      childC.signals.join(),
    );
    childC.exit(2);
    await settle(() => job(c.id).status !== "running");

    const q1 = await runner.start("pretrain", ["--data", "a.tokens", "--out", "c.gguf"]);
    const q2 = await runner.start("pretrain", ["--data", "a.tokens", "--out", "d.gguf"]);
    runner.cancel(q2.id);
    check("a queued job cancels without a spawn", job(q2.id).status === "cancelled");
    spawned[3].exit(0);
    await settle(() => job(q1.id).status !== "running");
    check("and does not start later", spawned.length === 4, `${spawned.length} spawns`);
    runner.shutdown();
  }

  console.log("quitting starts nothing, and cancels what is queued");
  {
    const { runner, spawned, job } = fakeRunner("shutdown");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const b = await runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    runner.shutdown();
    check(
      "the running job gets SIGINT, the graceful save, not SIGTERM",
      spawned[0].signals.join() === "SIGINT",
      spawned[0].signals.join(),
    );
    check(
      "and is still running: it finishes its save after the app is gone",
      job(a.id).status === "running" && /quit while it ran/.test(job(a.id).note ?? ""),
      `${job(a.id).status}: ${job(a.id).note}`,
    );
    check(
      "the queued job is cancelled, with a note",
      job(b.id).status === "cancelled" && /quit before it started/.test(job(b.id).note ?? ""),
      `${job(b.id).status}: ${job(b.id).note}`,
    );
    spawned[0].exit(2);
    await settle(() => job(a.id).status !== "running");
    check(
      "the exit of the running job starts nothing",
      spawned.length === 1,
      `${spawned.length} spawns`,
    );
    check(
      "if it exits before the app does, its outcome is recorded",
      job(a.id).status === "cancelled" && job(a.id).exitCode === 2,
      `${job(a.id).status}, exit ${job(a.id).exitCode}`,
    );
    let refused = false;
    await runner.start("tokenize", ["--text", "a.txt", "--out", "a"]).catch(() => (refused = true));
    check("a new job is refused after quitting", refused);
  }

  console.log("a spawn that throws does not make the scheduler start a job twice");
  {
    const { runner, spawned, job } = fakeRunner("reentry", {
      throwFor: (argv) => argv.includes("bad"),
    });
    // Two CPU jobs queued for the same scheduling pass. start() schedules each
    // job as it is added, so the public calls do not build this queue today;
    // the guard is for the first path that does, so the test builds it.
    const r = runner as unknown as { jobs: Map<string, JobState>; schedule(): void };
    const base = { gpu: false, cwd: tmp, paths: [], command: "tokenize" };
    r.jobs.set("a", newJob({ ...base, id: "a", argv: ["--text", "bad"], queuedAt: 1 }));
    r.jobs.set("b", newJob({ ...base, id: "b", argv: ["--text", "good"], queuedAt: 2 }));
    fs.mkdirSync(path.join(tmp, "reentry", "runs", "a"), { recursive: true });
    fs.mkdirSync(path.join(tmp, "reentry", "runs", "b"), { recursive: true });
    r.schedule();
    check(
      "the failed spawn is recorded",
      job("a").status === "failed" && job("a").note === "spawn refused",
    );
    check(
      "the other job is spawned exactly once",
      spawned.length === 1,
      `${spawned.length} spawns`,
    );
    runner.shutdown();
  }

  console.log("runs persist, and reload after a restart");
  {
    const { runner, runsDir, spawned, job } = fakeRunner("persist");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    spawned[0].print(formatStepLine(0, 5, 1, 0, 10));
    spawned[0].print(ckpt(4));
    spawned[0].exit(0);
    await settle(() => job(a.id).status === "succeeded");
    const b = await runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    spawned[1].print(formatStepLine(0, 5, 1, 0, 10));
    await settle(() => job(b.id).lastStep !== null);
    // No shutdown: the app died with b running.
    const leftovers = fs.readdirSync(runsDir, { recursive: true }).map(String)
      .filter((f) => f.endsWith(".tmp"));
    check("no temp files are left in the runs folder", leftovers.length === 0, leftovers.join());
    const again = new JobRunner({
      runsDir,
      cli: "cli.ts",
      env: {},
      schema: async () => SCHEMA,
      workspace: () => tmp,
      onUpdate: () => {},
      onLines: () => {},
      spawn: () => {
        throw new Error("nothing should start on reload");
      },
      alive: () => false,
    });
    const ra = again.list().find((j) => j.id === a.id)!;
    const rb = again.list().find((j) => j.id === b.id)!;
    check("both runs reload", again.list().length === 2);
    check(
      "the finished run keeps its status and checkpoint",
      ra.status === "succeeded" && ra.lastCkpt?.step === 4 && ra.checkpoints.length === 1,
    );
    check(
      "the run that was going when the app died is failed, with a note",
      rb.status === "failed" && /app closed/.test(rb.note ?? ""),
      `${rb.status}: ${rb.note}`,
    );
    check("its log reloads", again.log(a.id, 10).total === 2, `${again.log(a.id, 10).total} lines`);
    const meta = JSON.parse(fs.readFileSync(path.join(runsDir, b.id, "meta.json"), "utf8"));
    check(
      "meta.json records the process and its group",
      meta.pid === spawned[1].pid && meta.pgid === (process.platform === "win32" ? null : meta.pid),
      `pid ${meta.pid}, pgid ${meta.pgid}`,
    );
    again.shutdown();
    runner.shutdown();
  }

  console.log("a run still alive from an earlier session is adopted");
  {
    const first = fakeRunner("adopt");
    const a = await first.runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const pid = first.spawned[0].pid;
    first.runner.shutdown(); // the app quits; the run keeps saving, detached
    let running = true;
    const next = fakeRunner("adopt", { alive: (j) => j.pid === pid && running });
    const { runner, kills, advance, job } = next;
    check(
      "it shows as still running from a previous session",
      job(a.id).status === "running" && job(a.id).adopted === true &&
        job(a.id).note === "still running from a previous session",
      `${job(a.id).status}: ${job(a.id).note}`,
    );
    const g = await runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    check("it holds the GPU: a new GPU job waits", job(g.id).status === "queued");
    check(
      "the earlier session's cancel is cleared, so Stop is offered",
      job(a.id).cancelRequested === false,
    );
    runner.cancel(a.id);
    const sent = (p: number) => kills.filter((k) => k.pid === p).map((k) => k.signal).join();
    check(
      "Stop sends SIGINT to its group",
      sent(pid) === "SIGINT" && kills[0].pgid === (process.platform === "win32" ? null : pid),
      sent(pid),
    );
    advance(60 * 60_000);
    check(
      "a training run is never escalated on a timer: its stop line cannot be read, and it always sends one",
      sent(pid) === "SIGINT",
      sent(pid),
    );
    runner.cancel(a.id);
    check(
      "a second Stop sends SIGINT again, to exit at once",
      sent(pid) === "SIGINT,SIGINT",
      sent(pid),
    );
    running = false;
    advance(ADOPTED_POLL_MS);
    check(
      "once its process is gone it is ended, outcome unknown",
      job(a.id).status === "ended" && job(a.id).note === "ended (outcome unknown, see its files)",
      `${job(a.id).status}: ${job(a.id).note}`,
    );
    check("the waiting GPU job then starts", job(g.id).status === "running", job(g.id).status);
    runner.shutdown();

    // A command with no checkpoint to save never acknowledges, so it keeps the
    // timed escalation, adopted or not.
    const cpu = fakeRunner("adopt-cpu");
    const t = await cpu.runner.start("tokenize", ["--text", "a.txt", "--out", "a"]);
    const tpid = cpu.spawned[0].pid;
    cpu.runner.shutdown();
    let tRunning = true;
    const cpuNext = fakeRunner("adopt-cpu", { alive: (j) => j.pid === tpid && tRunning });
    cpuNext.runner.cancel(t.id);
    cpuNext.advance(CANCEL_GRACE_MS);
    const tSent = cpuNext.kills.map((k) => k.signal).join();
    check(
      "an adopted non-training run gets SIGTERM after the grace period",
      tSent === "SIGINT,SIGTERM",
      tSent,
    );
    tRunning = false;
    cpuNext.advance(ADOPTED_POLL_MS);
    cpuNext.advance(KILL_GRACE_MS);
    check(
      "and no SIGKILL once it is gone",
      cpuNext.kills.map((k) => k.signal).join() === "SIGINT,SIGTERM",
    );
    cpuNext.runner.shutdown();

    const gone = fakeRunner("adopt", { alive: () => false });
    check(
      "a run whose process is gone is failed, as before",
      gone.job(g.id).status === "failed" && /app closed/.test(gone.job(g.id).note ?? ""),
      `${gone.job(g.id).status}: ${gone.job(g.id).note}`,
    );
    gone.runner.shutdown();
  }

  console.log("a real cancel reaches the job's own children (process group)");
  if (process.platform === "win32") {
    console.log("  SKIP no process groups on Windows");
  } else {
    // A stand-in for the CLI: it starts a child the way style-restyle starts
    // `pi`, prints its pid, and answers SIGINT like a training run: a short
    // wait for the checkpoint, then exit 2.
    const fakeCli = path.join(tmp, "fake-cli.ts");
    fs.writeFileSync(
      fakeCli,
      `const g = Bun.spawn([process.execPath, "-e", "setInterval(() => {}, 1000)"], { stdout: "ignore" });
console.log("grandchild " + g.pid);
process.on("SIGINT", () => setTimeout(() => process.exit(2), 100));
await g.exited;
await Bun.sleep(60_000);
`,
    );
    const runsDir = path.join(tmp, "real", "runs");
    const timers: (() => void)[] = [];
    const runner = new JobRunner({
      runsDir,
      cli: fakeCli,
      env: { PATH: "/usr/bin:/bin" },
      schema: async () => SCHEMA,
      workspace: () => path.join(tmp, "real", "workspace"),
      onUpdate: () => {},
      onLines: () => {},
      after: (_ms, fn) => void timers.push(fn),
    });
    const j = await runner.start("tokenize", ["--text", "a.txt", "--out", "a"]);
    const get = () => runner.list().find((x) => x.id === j.id)!;
    let pid = 0;
    for (let i = 0; i < 400 && !pid; i++) {
      await Bun.sleep(25);
      const line = runner.log(j.id, 10).lines.find((l) => l.text.startsWith("grandchild "));
      pid = line ? Number(line.text.split(" ")[1]) : 0;
    }
    check("the job started its own child", pid > 0, `pid ${pid}`);
    runner.cancel(j.id);
    for (let i = 0; i < 400 && get().status === "running"; i++) await Bun.sleep(25);
    await Bun.sleep(200);
    let alive = true;
    try {
      process.kill(pid, 0);
    } catch {
      alive = false;
    }
    if (alive) process.kill(pid, "SIGKILL");
    check(
      "the job exits 2 on SIGINT, cancelled",
      get().status === "cancelled" && get().exitCode === 2,
    );
    check("its child is gone too", !alive);
    runner.shutdown();
  }

  console.log("a real run the app quit on is adopted by the next session, then ends");
  if (process.platform === "win32") {
    console.log("  SKIP the command-line check uses ps");
  } else {
    // A stand-in for a training run that takes a while to save after SIGINT.
    const savingCli = path.join(tmp, "saving-cli.ts");
    fs.writeFileSync(
      savingCli,
      `console.log("ready");
process.on("SIGINT", () => setTimeout(() => process.exit(2), 1500));
setInterval(() => {}, 1000);
`,
    );
    const runsDir = path.join(tmp, "real-adopt", "runs");
    const mk = () =>
      new JobRunner({
        runsDir,
        cli: savingCli,
        env: { PATH: "/usr/bin:/bin" },
        schema: async () => SCHEMA,
        workspace: () => path.join(tmp, "real-adopt", "workspace"),
        onUpdate: () => {},
        onLines: () => {},
      });
    const first = mk();
    const j = await first.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    for (let i = 0; i < 400 && first.log(j.id, 5).total === 0; i++) await Bun.sleep(25);
    first.shutdown();
    // The same records, read by an app whose CLI is elsewhere: the pid is alive,
    // but its command line is not this app's CLI, so it must not be adopted.
    const copy = path.join(tmp, "real-adopt", "runs-copy");
    fs.cpSync(runsDir, copy, { recursive: true });
    const stranger = new JobRunner({
      runsDir: copy,
      cli: path.join(tmp, "elsewhere", "cli.ts"),
      env: {},
      schema: async () => SCHEMA,
      workspace: () => tmp,
      onUpdate: () => {},
      onLines: () => {},
    });
    const seen = stranger.list().find((x) => x.id === j.id)!;
    check(
      "a live pid whose command line is another program's is not adopted",
      seen.status === "failed" && !seen.adopted,
      `${seen.status}: ${seen.note}`,
    );
    stranger.shutdown();
    const next = mk();
    const get = () => next.list().find((x) => x.id === j.id)!;
    check(
      "the live process is recognized as this run, by its command line",
      get().status === "running" && get().adopted === true,
      `${get().status}: ${get().note}`,
    );
    for (let i = 0; i < 400 && get().status === "running"; i++) await Bun.sleep(25);
    check(
      "it ends as outcome unknown once the process exits",
      get().status === "ended",
      `${get().status}: ${get().note}`,
    );
    next.shutdown();
  }

  console.log("the login-shell PATH lookup returns on time");
  if (process.platform === "win32") {
    console.log("  SKIP no login shell on Windows");
  } else {
    const slow = path.join(tmp, "slow-shell.sh");
    // An rc file that hangs, in a shell that ignores SIGTERM as an interactive one does.
    fs.writeFileSync(slow, '#!/bin/sh\ntrap "" TERM\nsleep 20\n', { mode: 0o755 });
    const t0 = Date.now();
    const r = await loginShellPath(300, slow);
    const ms = Date.now() - t0;
    check("a hanging shell falls back to the app's PATH", r.source === "inherited");
    check("within the timeout", ms < 2000, `${ms} ms for a 300 ms timeout`);
    const sh = await loginShellPath(5000, "/bin/sh");
    check(
      "a working shell gives its PATH",
      sh.source.startsWith("login shell") && sh.path.includes("/"),
      sh.source,
    );
  }
} finally {
  fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(failures === 0 ? "\n=== app job checks passed ===" : `\n=== ${failures} FAILURES ===`);
if (failures > 0) throw new Error(`${failures} app job failures`);
