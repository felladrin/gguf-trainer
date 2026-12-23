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
  jobAlive,
  JobRunner,
  KILL_GRACE_MS,
  type Signal,
} from "../app/src/bun/jobs.ts";
import { loginShellPath } from "../app/src/bun/shell-path.ts";
import { type JobState, newJob, NOTIFY_AFTER_MS, shouldNotify } from "../app/src/shared/jobs.ts";
import {
  checkpointPrune,
  checkpointRowsStale,
  flagValue,
  resumeArgv,
} from "../app/src/shared/runs.ts";
import { parseFailureTable } from "../app/src/shared/failures.ts";
import { decideRunVerdict, type RunRecord } from "../src/train/run-record.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";
import { formatCkptLine, formatStepLine, STOP_FILE_ENV, STOP_LINE } from "../src/train/progress.ts";

let failures = 0;
function check(what: string, ok: boolean, detail = ""): void {
  if (!ok) failures++;
  console.log(`  ${ok ? "ok  " : "FAIL"} ${what}${detail ? `  ${detail}` : ""}`);
}

const SCHEMA = parseSchema(JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts"))));
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-app-jobs-"));
/** A child that writes to the files it was given, as a real one does. */
class FakeChild implements Child {
  readonly exited: Promise<unknown>;
  exitCode: number | null = null;
  signalCode: string | number | null = null;
  readonly signals: Signal[] = [];
  private resolveExit!: () => void;
  constructor(
    readonly pid: number,
    readonly argv: string[],
    private out: string,
    private err: string,
    /** Its STOP_FILE_ENV, which the runner sets for every job. */
    readonly stopFile: string,
  ) {
    this.exited = new Promise<void>((r) => (this.resolveExit = r));
  }
  print(line: string) {
    fs.appendFileSync(this.out, line + "\n");
  }
  printErr(line: string) {
    fs.appendFileSync(this.err, line + "\n");
  }
  exit(code: number | null, signal: string | null = null) {
    this.exitCode = code;
    this.signalCode = signal;
    this.resolveExit();
  }
  kill(signal: Signal) {
    this.signals.push(signal);
  }
  /** What its stop file holds: "" before any request, "stop", then "now". */
  stop(): string {
    return fs.existsSync(this.stopFile) ? fs.readFileSync(this.stopFile, "utf8") : "";
  }
}

/** A runner over a fresh runs folder, with a fake spawn, signals and clock. */
interface FakeOpts {
  throwFor?: (argv: string[]) => boolean;
  /** Which runs recorded by an earlier session are still alive. Default: none. */
  alive?: (job: JobState) => boolean;
  /** Whether a process group still has members. Default: none has. */
  groupAlive?: (pgid: number) => boolean;
  onStatus?: (before: JobState, after: JobState) => void;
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
    onStatus: o.onStatus,
    spawn: (argv, { out, err, env }) => {
      if (o.throwFor?.(argv)) throw new Error("spawn refused");
      const c = new FakeChild(spawned.length + 1, argv, out, err, env[STOP_FILE_ENV]!);
      spawned.push(c);
      return c;
    },
    kill: (pid, pgid, signal) => {
      kills.push({ pid, pgid, signal });
      spawned.find((c) => c.pid === pid)?.kill(signal);
    },
    alive: o.alive ?? (() => false),
    groupAlive: o.groupAlive ?? (() => false),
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

/** Let the file tails (read every 150 ms) and the exit handlers run. */
async function settle(until: () => boolean = () => false, ms = 1000) {
  const end = Date.now() + ms;
  while (Date.now() < end && !until()) await Bun.sleep(5);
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

  console.log("an eval run's recorded --json result is read back for the comparison");
  {
    const { runner, spawned, job } = fakeRunner("scores");
    const doc = {
      model: "m.gguf",
      step: 20,
      data: "h.tokens",
      windows: 4,
      seqLen: 32,
      holdout: 1,
      seed: 1234,
      lossChunk: 0,
      region: "file",
      regionTokens: 900,
      scoredTokens: 128,
      losses: [3, 3],
      loss: 3,
      perplexity: Math.exp(3),
    };
    const a = await runner.start("eval-loss", [
      "--model",
      "m.gguf",
      "--data",
      "h.tokens",
      "--json",
    ]);
    spawned[0].printErr("model: m.gguf (prose, on stderr under --json)");
    for (const line of JSON.stringify(doc, null, 2).split("\n")) spawned[0].print(line);
    spawned[0].exit(0);
    await settle(() => job(a.id).status === "succeeded");
    const b = await runner.start("eval-loss", ["--model", "m.gguf", "--data", "h.tokens"]);
    await settle(() => spawned.length === 2);
    spawned[1].print("mean loss 3.0000");
    spawned[1].exit(0);
    await settle(() => job(b.id).status === "succeeded");
    const scores = runner.scores();
    const read = scores.find((s) => s.ok);
    check(
      "the --json run reads, from stdout only",
      scores.length === 2 && read?.ok === true && read.score.value === 3 && read.score.step === 20,
      JSON.stringify(scores),
    );
    check(
      "the run without --json is listed with its reason",
      scores.some((s) => !s.ok && s.jobId === b.id && /--json/.test(s.reason)),
    );
    runner.shutdown();
  }

  console.log("cancel: the stop file, then SIGTERM after the grace period, then SIGKILL");
  {
    const { runner, runsDir, spawned, advance, job } = fakeRunner("cancel");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const child = spawned[0];
    child.print(formatStepLine(10, 3, 1, 1, 100));
    check(
      "every job is told where its stop file is: in its run folder",
      child.stopFile === path.join(runsDir, a.id, "stop") && child.stop() === "",
      child.stopFile,
    );
    runner.cancel(a.id);
    runner.cancel(a.id);
    check(
      "one stop request in the file and no signal, even when Cancel is pressed twice",
      child.stop() === "stop" && child.signals.length === 0,
      `file "${child.stop()}", signals ${child.signals.join() || "none"}`,
    );
    advance(CANCEL_GRACE_MS - 1);
    check("nothing more before the grace period ends", child.signals.length === 0);
    advance(1);
    check("SIGTERM when it ends", child.signals.join() === "SIGTERM");
    check("the job records the fallback", job(a.id).escalated === "SIGTERM");
    advance(KILL_GRACE_MS);
    check("SIGKILL after that", child.signals.join() === "SIGTERM,SIGKILL");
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
      "a job that saves its checkpoint and exits 2 in time gets the stop request only",
      childB.stop() === "stop" && childB.signals.length === 0 && job(b.id).escalated === null,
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
      childC.signals.length === 0 && job(c.id).escalated === null,
      childC.signals.join(),
    );
    runner.cancel(c.id);
    check(
      "a second press then writes now, the CLI's exit-at-once path",
      childC.stop() === "now" && childC.signals.length === 0 && job(c.id).escalated === "SIGINT",
      `file "${childC.stop()}", signals ${childC.signals.join() || "none"}`,
    );
    runner.cancel(c.id);
    advance(CANCEL_GRACE_MS + KILL_GRACE_MS);
    check(
      "and nothing after that",
      childC.stop() === "now" && childC.signals.length === 0,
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

    // A command with nothing to save never reads the file, so it gets SIGINT,
    // which ends it at once (on Windows the kill does).
    const t = await runner.start("tokenize", ["--text", "a.txt", "--out", "a"]);
    const childT = spawned[4];
    runner.cancel(t.id);
    check(
      "a command with nothing to save gets SIGINT, not the file",
      childT.signals.join() === "SIGINT" && childT.stop() === "",
      `signals ${childT.signals.join()}, file "${childT.stop()}"`,
    );
    childT.exit(null, "SIGINT");
    runner.shutdown();
  }

  console.log("quitting starts nothing, and cancels what is queued");
  {
    const { runner, spawned, job } = fakeRunner("shutdown");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const b = await runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    runner.shutdown();
    check(
      "the running job gets the stop request, the graceful save, and no signal",
      spawned[0].stop() === "stop" && spawned[0].signals.length === 0,
      `file "${spawned[0].stop()}", signals ${spawned[0].signals.join() || "none"}`,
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
    const stopText = () => fs.readFileSync(path.join(next.runsDir, a.id, "stop"), "utf8");
    check(
      "Stop writes its stop file, and sends no signal",
      stopText() === "stop" && sent(pid) === "",
      `file "${stopText()}", signals ${sent(pid) || "none"}`,
    );
    advance(60 * 60_000);
    check(
      "a training run is never escalated on a timer: it always acknowledges a stop",
      sent(pid) === "",
      sent(pid),
    );
    runner.cancel(a.id);
    check(
      "a second Stop writes now, to exit at once",
      stopText() === "now" && sent(pid) === "",
      `file "${stopText()}", signals ${sent(pid) || "none"}`,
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

    // A training run an older app version started has no stop file to read,
    // so Stop signals it as that version did.
    const old = fakeRunner("adopt-old");
    const o = await old.runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const opid = old.spawned[0].pid;
    old.runner.shutdown();
    const metaPath = path.join(old.runsDir, o.id, "meta.json");
    const { stopFile: _, ...legacy } = JSON.parse(fs.readFileSync(metaPath, "utf8"));
    fs.writeFileSync(metaPath, JSON.stringify(legacy));
    // That version never wrote one; this session's quit just did.
    fs.rmSync(path.join(old.runsDir, o.id, "stop"));
    const oldNext = fakeRunner("adopt-old", { alive: (j) => j.pid === opid });
    oldNext.runner.cancel(o.id);
    check(
      "a run with no stop file (an older app's) is stopped with SIGINT",
      oldNext.kills.map((k) => k.signal).join() === "SIGINT" &&
        !fs.existsSync(path.join(oldNext.runsDir, o.id, "stop")),
      oldNext.kills.map((k) => k.signal).join(),
    );
    oldNext.runner.shutdown();

    const gone = fakeRunner("adopt", { alive: () => false });
    check(
      "a run whose process is gone is failed, as before",
      gone.job(g.id).status === "failed" && /app closed/.test(gone.job(g.id).note ?? ""),
      `${gone.job(g.id).status}: ${gone.job(g.id).note}`,
    );
    gone.runner.shutdown();
  }

  console.log("a status change reaches onStatus, which decides the notification");
  {
    const seen: string[] = [];
    const notified: string[] = [];
    const onStatus = (before: JobState, after: JobState) => {
      seen.push(`${after.command} ${before.status}>${after.status}`);
      if (shouldNotify(before.status, after, false)) notified.push(after.command);
    };
    const { runner, spawned, advance, job } = fakeRunner("notify", { onStatus });
    const long = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const quick = await runner.start("eval-loss", ["--model", "a.gguf", "--data", "h.tokens"]);
    advance(NOTIFY_AFTER_MS);
    // Cancel is reported to the window at once, but the job is still running
    // until it exits: no transition. (Output lines are never reported.)
    runner.cancel(long.id);
    check("the cancel leaves it running", job(long.id).status === "running");
    spawned[0].exit(2);
    await settle(() => spawned.length === 2);
    spawned[1].exit(0);
    await settle(() => job(quick.id).status === "succeeded");
    check(
      "each transition once, in order, with the state before and after",
      seen.join(", ") ===
        "pretrain queued>running, pretrain running>cancelled, eval-loss queued>running, eval-loss running>succeeded",
      seen.join(", "),
    );
    check(
      "the run that took a minute notifies, the quick eval after it does not",
      notified.join() === "pretrain",
      notified.join(),
    );
    runner.shutdown();

    // An earlier session's runs: the one still going is adopted and notifies
    // when it ends; the one whose process is gone ended while the app was
    // closed, and is not news to report at launch.
    const first = fakeRunner("notify-adopt");
    await first.runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    await first.runner.start("tokenize", ["--text", "a.txt", "--out", "a"]);
    const pid = first.spawned[0].pid;
    first.runner.shutdown();
    seen.length = 0;
    notified.length = 0;
    let running = true;
    const next = fakeRunner("notify-adopt", { onStatus, alive: (j) => j.pid === pid && running });
    const closed = next.runner.list().find((j) => j.command === "tokenize")!;
    check(
      "nothing is reported for the run that ended while the app was closed",
      seen.length === 0 && closed.status === "failed" && /app closed/.test(closed.note ?? ""),
      `${seen.join()} / ${closed.status}: ${closed.note}`,
    );
    next.advance(NOTIFY_AFTER_MS);
    running = false;
    next.advance(ADOPTED_POLL_MS);
    check(
      "the adopted run notifies when it ends, like any other",
      seen.join() === "pretrain running>ended" && notified.join() === "pretrain",
      seen.join(),
    );
    next.runner.shutdown();

    const boom = fakeRunner("notify-throw", {
      onStatus: () => {
        throw new Error("no notifier");
      },
    });
    const a = await boom.runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const b = await boom.runner.start("pretrain", ["--data", "a.tokens", "--out", "b.gguf"]);
    boom.spawned[0].exit(0);
    await settle(() => boom.spawned.length === 2);
    check(
      "a throw in onStatus is logged, and the next queued job still starts",
      boom.job(a.id).status === "succeeded" && boom.job(b.id).status === "running",
      `${boom.job(a.id).status}, ${boom.job(b.id).status}`,
    );
    boom.runner.shutdown();
  }

  console.log("Windows never adopts: a pid there can belong to anything after a reboot");
  {
    // This process is alive, so a liveness probe alone would call it the job.
    const self: JobState = {
      ...newJob({
        id: "w",
        command: "pretrain",
        argv: [],
        gpu: true,
        cwd: tmp,
        paths: [],
        queuedAt: 1,
      }),
      status: "running",
      pid: process.pid,
      pgid: null,
    };
    check("a live pid on Windows is not adopted", jobAlive("cli.ts", self, "win32") === false);
  }

  console.log("a checkpoint read twice after a crash is listed once");
  {
    // The crash window: meta.json already lists the checkpoint, the record does not.
    const { runner, runsDir, spawned, job } = fakeRunner("crash");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    spawned[0].print(ckpt(4));
    await settle(() => job(a.id).checkpoints.length === 1);
    runner.shutdown();
    fs.writeFileSync(path.join(runsDir, a.id, "log.jsonl"), "");
    const again = fakeRunner("crash");
    const reloaded = again.job(a.id);
    check(
      "the line is read again, and the checkpoint stays one entry",
      reloaded.lastCkpt?.step === 4 && reloaded.checkpoints.length === 1,
      `${reloaded.checkpoints.length} entries`,
    );
    again.runner.shutdown();
  }

  console.log("the series carries the CLI's Run line, for the chart's units and phases");
  {
    const { runner, spawned, job } = fakeRunner("series-run-line");
    const a = await runner.start("pretrain", ["--data", "a.tokens", "--out", "m.gguf"]);
    check("no Run line yet means no run shape", runner.series(a.id).run === null);
    spawned[0].print("Run: 300 x 4 x 128 = 0M tokens (1.5 epochs of 0M), eos=2");
    spawned[0].print(ckpt(10));
    await settle(() => job(a.id).checkpoints.length === 1);
    check(
      "the Run line's steps, batch, seq-len and epochs reach the chart",
      JSON.stringify(runner.series(a.id).run) ===
        JSON.stringify({ steps: 300, batch: 4, seqLen: 128, epochs: 1.5 }),
      JSON.stringify(runner.series(a.id).run),
    );
    runner.shutdown();
  }

  console.log("a failed run shows the failure table's row for its last error");
  {
    const rows = parseFailureTable(
      fs.readFileSync(new URL("../agents.md", import.meta.url), "utf8"),
    );
    const { runner, spawned, job } = fakeRunner("failure-row");
    const a = await runner.start("pretrain", ["--data", "c.tokens", "--out", "m.gguf"]);
    spawned[0].print("=== pretrain: gemma3 -> GGUF ===");
    spawned[0].print("error: mask data/c.mask has 1200 tokens, corpus has 1300");
    await settle(() => false, 300);
    check("a running run shows no failure row", runner.failure(a.id, rows) === null);
    spawned[0].exit(1);
    await settle(() => job(a.id).status === "failed");
    const row = runner.failure(a.id, rows);
    check(
      "the failed run shows the mask row's meaning and fix, from agents.md",
      row !== null && row.message.startsWith("`mask <path> has N tokens") &&
        row.fix === "rebuild both together",
      JSON.stringify(row),
    );
    const b = await runner.start("pretrain", ["--data", "c.tokens", "--out", "m.gguf"]);
    spawned[1].print("error: something the table does not list");
    await settle(() => false, 300);
    spawned[1].exit(2);
    await settle(() => job(b.id).status === "failed");
    check("an unmatched failure shows no row", runner.failure(b.id, rows) === null);
    runner.shutdown();
  }

  console.log("checkpoint disk scans and deletion use the CLI's real file layout");
  {
    const { runner, spawned, job } = fakeRunner("disk-checkpoints");
    const workspace = path.join(tmp, "disk-checkpoints", "workspace");
    const out = path.join(workspace, "m.gguf");
    const dir = path.dirname(out);
    const step10 = path.join(dir, "m-step10.gguf");
    const step15 = path.join(dir, "m-step15.gguf");
    const step20 = path.join(dir, "m-step20.gguf");
    const a = await runner.start("pretrain", [
      "--data",
      path.join(workspace, "a.tokens"),
      "--out",
      out,
      "--keep-checkpoints",
      "--steps",
      "20",
    ]);
    const child = spawned[0];
    child.print(ckpt(10));
    child.print(ckpt(20));
    await settle(() => job(a.id).checkpoints.length === 2);
    for (const p of [out, step10, step20]) fs.writeFileSync(p, "GGUF");
    fs.writeFileSync(`${out}.optstate`, "OPTSTATE");

    const rows = runner.series(a.id).checkpoints;
    check(
      "a keep layout has unique steps and canonical out for the latest step",
      JSON.stringify(rows.map((c) => [c.step, c.path])) ===
        JSON.stringify([[10, step10], [20, out]]),
      JSON.stringify(rows),
    );
    const prune = checkpointPrune(rows, out);
    check(
      "prune selects canonical out and only the older step file",
      prune.latest?.path === out &&
        JSON.stringify(prune.doomed.map((c) => c.path)) === JSON.stringify([step10]),
      JSON.stringify(prune),
    );

    const deletedStep = runner.deleteCheckpoint(a.id, step10);
    check(
      "deleting a kept step removes its GGUF but leaves canonical out and its sidecar",
      deletedStep.deleted.includes(step10) && !fs.existsSync(step10) &&
        fs.existsSync(out) && fs.existsSync(`${out}.optstate`) && fs.existsSync(step20),
      JSON.stringify(deletedStep),
    );
    fs.writeFileSync(step10, "GGUF10");
    fs.writeFileSync(step15, "GGUF15");
    fs.writeFileSync(`${step15}.optstate`, "HAND_PLACED");
    const deletedHandPlaced = runner.deleteCheckpoint(a.id, step15);
    check(
      "a hand-placed step sidecar is deleted with its step GGUF only",
      deletedHandPlaced.deleted.includes(step15) &&
        deletedHandPlaced.deleted.includes(`${step15}.optstate`) &&
        !fs.existsSync(step15) && !fs.existsSync(`${step15}.optstate`) &&
        fs.existsSync(`${out}.optstate`),
      JSON.stringify(deletedHandPlaced),
    );

    const outside = path.join(dir, "other.gguf");
    fs.writeFileSync(outside, "OTHER");
    let outsideError = "";
    let sidecarError = "";
    try {
      runner.deleteCheckpoint(a.id, outside);
    } catch (e) {
      outsideError = String(e);
    }
    try {
      runner.deleteCheckpoint(a.id, `${out}.optstate`);
    } catch (e) {
      sidecarError = String(e);
    }
    check(
      "outside and .optstate paths are refused without deleting files",
      outsideError.includes("not a checkpoint of this run") &&
        sidecarError.includes("not a checkpoint of this run") &&
        fs.existsSync(outside) && fs.existsSync(`${out}.optstate`),
      `${outsideError} | ${sidecarError}`,
    );

    const pruneRows = runner.series(a.id).checkpoints;
    const actualPrune = checkpointPrune(pruneRows, out);
    for (const c of actualPrune.doomed) runner.deleteCheckpoint(a.id, c.path);
    const resume = resumeArgv("pretrain", job(a.id).argv, 20);
    check(
      "pruning a real keep layout preserves the resumable canonical pair",
      actualPrune.latest?.path === out && !fs.existsSync(step10) &&
        fs.existsSync(out) && fs.existsSync(`${out}.optstate`) && fs.existsSync(step20) &&
        resume.ok && resume.argv[resume.argv.indexOf("--resume") + 1] === out &&
        fs.existsSync(resume.argv[resume.argv.indexOf("--resume") + 1]),
      `${JSON.stringify(actualPrune)} | ${resume.ok ? resume.argv.join(" ") : resume.reason}`,
    );

    const deletedCanonical = runner.deleteCheckpoint(a.id, out);
    check(
      "deleting canonical out removes its GGUF and out.optstate",
      deletedCanonical.deleted.includes(out) &&
        deletedCanonical.deleted.includes(`${out}.optstate`) &&
        !fs.existsSync(out) && !fs.existsSync(`${out}.optstate`),
      JSON.stringify(deletedCanonical),
    );
    runner.shutdown();
  }

  {
    const { runner, spawned, job } = fakeRunner("disk-plain");
    const workspace = path.join(tmp, "disk-plain", "workspace");
    const out = path.join(workspace, "m.gguf");
    const dir = path.dirname(out);
    const step10 = path.join(dir, "m-step10.gguf");
    const step20 = path.join(dir, "m-step20.gguf");
    const a = await runner.start("pretrain", [
      "--data",
      path.join(workspace, "a.tokens"),
      "--out",
      out,
      "--steps",
      "20",
    ]);
    const child = spawned[0];
    child.print(ckpt(10));
    child.print(ckpt(20));
    await settle(() => job(a.id).checkpoints.length === 2);
    for (const p of [out, step10, step20]) fs.writeFileSync(p, "GGUF");
    const rows = runner.series(a.id).checkpoints;
    check(
      "a plain scan includes an older hand-copy and does not duplicate the latest step",
      JSON.stringify(rows.map((c) => [c.step, c.path, c.exists])) ===
          JSON.stringify([[10, step10, true], [20, out, true]]) &&
        new Set(rows.map((c) => c.step)).size === rows.length,
      JSON.stringify(rows),
    );
    runner.shutdown();
  }

  {
    const { runner, spawned, job } = fakeRunner("disk-dotted");
    const workspace = path.join(tmp, "disk-dotted", "workspace");
    const out = path.join(workspace, "model.gguf.bak");
    const step = path.join(path.dirname(out), "model.gguf.bak-step40.gguf");
    const a = await runner.start("pretrain", [
      "--data",
      path.join(workspace, "a.tokens"),
      "--out",
      out,
      "--keep-checkpoints",
      "--steps",
      "40",
    ]);
    spawned[0].print(ckpt(40));
    await settle(() => job(a.id).checkpoints.length === 1);
    fs.writeFileSync(out, "GGUF");
    fs.writeFileSync(`${out}.optstate`, "OPTSTATE");
    fs.writeFileSync(step, "GGUF40");
    const rows = runner.series(a.id).checkpoints;
    check(
      "a dotted non-.gguf output scans its CLI-named step file",
      rows.some((c) => c.step === 40 && c.path === out) &&
        rows.filter((c) => c.step === 40).length === 1,
      JSON.stringify(rows),
    );
    const deleted = runner.deleteCheckpoint(a.id, step);
    check(
      "delete accepts the CLI step path for model.gguf.bak",
      deleted.deleted.includes(step) && !fs.existsSync(step) && fs.existsSync(out) &&
        fs.existsSync(`${out}.optstate`),
      JSON.stringify(deleted),
    );
    runner.shutdown();
  }

  {
    const { runner, spawned, job } = fakeRunner("disk-newer-copy");
    const workspace = path.join(tmp, "disk-newer-copy", "workspace");
    const out = path.join(workspace, "m.gguf");
    const dir = path.dirname(out);
    const step10 = path.join(dir, "m-step10.gguf");
    const step30 = path.join(dir, "m-step30.gguf");
    const a = await runner.start("pretrain", [
      "--data",
      path.join(workspace, "a.tokens"),
      "--out",
      out,
      "--keep-checkpoints",
      "--steps",
      "20",
    ]);
    const child = spawned[0];
    child.print(ckpt(10));
    child.print(ckpt(20));
    await settle(() => job(a.id).checkpoints.length === 2);
    for (const p of [out, step10, step30]) fs.writeFileSync(p, "GGUF");
    fs.writeFileSync(`${out}.optstate`, "OPTSTATE");

    const prune = checkpointPrune(runner.series(a.id).checkpoints, out);
    check(
      "a newer hand-copy refuses prune instead of deleting it",
      prune.latest?.step === 30 && prune.doomed.length === 0 &&
        typeof prune.reason === "string" && prune.reason.includes("Resume"),
      JSON.stringify(prune),
    );
    for (const c of prune.doomed) runner.deleteCheckpoint(a.id, c.path);
    const resume = resumeArgv("pretrain", job(a.id).argv, 20);
    const resumePath = resume.ok ? resume.argv[resume.argv.indexOf("--resume") + 1] : "";
    check(
      "the refused prune preserves step 30 and the canonical resume pair",
      fs.existsSync(step30) && fs.existsSync(out) && fs.existsSync(`${out}.optstate`) &&
        resume.ok && resumePath === out && fs.existsSync(resumePath),
      `${JSON.stringify(prune)} | ${resume.ok ? resume.argv.join(" ") : resume.reason}`,
    );
    runner.shutdown();
  }

  console.log("every checkpoint row on disk resumes from its own file and step");
  {
    const { runner, spawned, job } = fakeRunner("disk-resume-any");
    const workspace = path.join(tmp, "disk-resume-any", "workspace");
    const out = path.join(workspace, "m.gguf");
    const data = path.join(workspace, "a.tokens");
    const step10 = path.join(workspace, "m-step10.gguf");
    const step15 = path.join(workspace, "m-step15.gguf");
    const step20 = path.join(workspace, "m-step20.gguf");
    const a = await runner.start("pretrain", [
      "--data",
      data,
      "--out",
      out,
      "--keep-checkpoints",
      "--steps",
      "30",
    ]);
    spawned[0].print(ckpt(10));
    spawned[0].print(ckpt(20));
    await settle(() => job(a.id).checkpoints.length === 2);
    spawned[0].exit(2);
    await settle(() => job(a.id).status === "failed");
    // step15 is a hand-copied file: the run never logged a checkpoint at 15.
    for (const p of [out, step10, step15, step20]) fs.writeFileSync(p, "GGUF");

    const rows = runner.series(a.id).checkpoints.filter((c) => c.exists);
    const plans = rows.map((c) => ({
      c,
      plan: resumeArgv("pretrain", job(a.id).argv, c.step, c.path),
    }));
    check(
      "the kept, hand-copied and canonical rows are all on disk",
      JSON.stringify(rows.map((c) => [c.step, c.path])) ===
        JSON.stringify([[10, step10], [15, step15], [20, out]]),
      JSON.stringify(rows.map((c) => [c.step, c.path])),
    );
    check(
      "each row's plan resumes that file at that step with the run's flags and --steps",
      plans.every(({ c, plan }) =>
        plan.ok && flagValue(plan.argv, "resume") === c.path && fs.existsSync(c.path) &&
        flagValue(plan.argv, "start-step") === String(c.step) &&
        flagValue(plan.argv, "steps") === "30" && flagValue(plan.argv, "out") === out &&
        flagValue(plan.argv, "data") === data && plan.argv.includes("--keep-checkpoints")
      ),
      JSON.stringify(plans.map(({ plan }) => plan.ok ? plan.argv.join(" ") : plan.reason)),
    );

    // The app does not re-check the file: the CLI's run-record gate does.
    const record: RunRecord = {
      mode: "pretrain",
      step: 10,
      steps: 30,
      lr: 0.01,
      auxLr: 0.003,
      batch: 8,
      seqLen: 512,
      loraRank: 0,
      data: "a.tokens",
      dataBytes: 4,
      tokenizer: "a".repeat(64),
      holdout: 0,
    };
    const verdict = (file: string, recordStep: number) => {
      const plan = plans.find(({ c }) => c.path === file)!.plan;
      const argv = plan.ok ? plan.argv : [];
      return decideRunVerdict({
        file,
        mode: "pretrain",
        record: { ...record, step: recordStep },
        startStepGiven: true,
        startStep: Number(flagValue(argv, "start-step")),
        steps: Number(flagValue(argv, "steps")),
        lr: record.lr,
        auxLr: record.auxLr,
      });
    };
    check(
      "the CLI gate continues a kept checkpoint whose record matches its step",
      verdict(step10, 10).kind === "continue",
    );
    const copied = verdict(step15, 20);
    check(
      "and refuses a copy whose record is from another step, naming --start-step",
      copied.kind === "refuse" && copied.message.includes("start-step: given 15 vs checkpoint 20"),
      JSON.stringify(copied),
    );
    runner.shutdown();
  }

  console.log("a run that succeeds with its page open refreshes its checkpoint rows");
  {
    const { runner, spawned, job } = fakeRunner("ends-open");
    const workspace = path.join(tmp, "ends-open", "workspace");
    const out = path.join(workspace, "m.gguf");
    const step10 = path.join(workspace, "m-step10.gguf");
    const step20 = path.join(workspace, "m-step20.gguf");
    const a = await runner.start("pretrain", ["--out", out, "--keep-checkpoints", "--steps", "30"]);
    spawned[0].print(ckpt(10));
    spawned[0].print(ckpt(20));
    await settle(() => job(a.id).checkpoints.length === 2);
    for (const p of [out, step10, step20]) fs.writeFileSync(p, "GGUF");
    const before = job(a.id);
    const shown = runner.series(a.id).checkpoints;
    // The final export: a Wrote line and no checkpoint line, then a clean exit.
    spawned[0].print(
      `Wrote ${out} (2 MB, 10 tensors, gemma3 ✓, ctx 8192). Next stage resumes with --resume.`,
    );
    await settle(() => false, 300);
    spawned[0].exit(0);
    await settle(() => job(a.id).status === "succeeded");
    const after = job(a.id);
    check(
      "the update that ends the run adds no checkpoint, only a status",
      after.status === "succeeded" && after.checkpoints.length === before.checkpoints.length,
      `${before.status} -> ${after.status}`,
    );
    check(
      "and the page refetches its rows on that update",
      checkpointRowsStale(shown.length, before, after),
    );
    const rows = runner.series(a.id).checkpoints;
    check(
      "the refetched rows end with the final export, which offers no Resume",
      JSON.stringify(rows.map((c) => [c.step, c.path, c.final === true])) ===
        JSON.stringify([[10, step10, false], [20, step20, false], [30, out, true]]),
      JSON.stringify(rows.map((c) => [c.step, c.path, c.final])),
    );
    check(
      "a status change to running does not refetch",
      !checkpointRowsStale(shown.length, { ...before, status: "queued" }, before),
    );
    runner.shutdown();
  }

  console.log("Stop checks an adopted run is still that run right before it signals");
  {
    const first = fakeRunner("restop");
    const a = await first.runner.start("pretrain", ["--data", "a.tokens", "--out", "a.gguf"]);
    const pid = first.spawned[0].pid;
    first.runner.shutdown();
    let running = true;
    const next = fakeRunner("restop", { alive: (j) => j.pid === pid && running });
    check("it was adopted", next.job(a.id).adopted === true);
    running = false; // gone, and its pid free for anything else, before the poll noticed
    next.runner.cancel(a.id);
    check(
      "no signal goes to a pid that is no longer the run",
      next.kills.length === 0,
      next.kills.map((k) => `${k.pid}:${k.signal}`).join(),
    );
    next.runner.shutdown();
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

  console.log("output from the job's own children after it exits is still read");
  if (process.platform === "win32") {
    console.log("  SKIP no process groups on Windows");
  } else {
    // A stand-in whose child (as `pi` is under style-restyle) shares its output
    // files and writes after the stand-in itself has exited.
    const parentCli = path.join(tmp, "parent-cli.ts");
    fs.writeFileSync(
      parentCli,
      `Bun.spawn([process.execPath, "-e", "await Bun.sleep(600); console.log('from the grandchild')"], { stdout: "inherit", stderr: "inherit" });
console.log("from the job");
process.exit(0);
`,
    );
    const runner = new JobRunner({
      runsDir: path.join(tmp, "grand", "runs"),
      cli: parentCli,
      env: { PATH: "/usr/bin:/bin" },
      schema: async () => SCHEMA,
      workspace: () => path.join(tmp, "grand", "workspace"),
      onUpdate: () => {},
      onLines: () => {},
    });
    const j = await runner.start("tokenize", ["--text", "a.txt", "--out", "a"]);
    const texts = () => runner.log(j.id, 10).lines.map((l) => l.text);
    await settle(() => texts().includes("from the grandchild"), 5000);
    check(
      "the line its child wrote after it exited is in its log",
      texts().includes("from the job") && texts().includes("from the grandchild"),
      texts().join(" | "),
    );
    check(
      "and the job itself ended with its own exit code",
      runner.list().find((x) => x.id === j.id)!.status === "succeeded",
    );
    runner.shutdown();
  }

  console.log("a real run the app quit on is adopted by the next session, then ends");
  if (process.platform === "win32") {
    console.log("  SKIP the command-line check uses ps");
  } else {
    // A stand-in for a training run that takes a while to save after a stop
    // request, which it reads from its stop file as the CLI does.
    const savingCli = path.join(tmp, "saving-cli.ts");
    fs.writeFileSync(
      savingCli,
      `import { existsSync } from "node:fs";
const stopFile = process.env.GGUF_TRAINER_STOP_FILE;
const onStop = () => {
  console.log(${JSON.stringify(`${STOP_LINE}: finishing this step and saving a checkpoint.`)});
  setTimeout(() => {
    console.log(${JSON.stringify(ckpt(42))});
    process.exit(2);
  }, 1500);
};
const poll = setInterval(() => {
  if (existsSync(stopFile)) {
    clearInterval(poll);
    onStop();
  }
}, 20);
console.log("ready");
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
    check(
      "what it wrote while adopted is read, its last checkpoint and stop line included",
      get().lastCkpt?.step === 42 && get().stopAcknowledged === true,
      `last checkpoint ${get().lastCkpt?.step}, stop acknowledged ${get().stopAcknowledged}`,
    );
    next.shutdown();
  }

  console.log("a run's last checkpoint line, written after the app quit, sets the resume step");
  {
    // A stand-in for a training run: a checkpoint at step 100 while the app
    // watches, then, after the stop request the quit writes to its stop file,
    // the stop line at once and the checkpoint at step 137 a moment later, long
    // after the runner that started it is gone. No signal is involved, so this
    // runs on Windows too.
    const lateCli = path.join(tmp, "late-cli.ts");
    fs.writeFileSync(
      lateCli,
      `import { existsSync } from "node:fs";
const stopFile = process.env.GGUF_TRAINER_STOP_FILE;
const onStop = () => {
  console.log(${JSON.stringify(`${STOP_LINE}: finishing this step and saving a checkpoint.`)});
  setTimeout(() => {
    console.log(${JSON.stringify(formatStepLine(137, 2.5, 1, 1, 100))});
    console.log(${JSON.stringify(ckpt(137))});
    console.error("a warning on stderr after the quit");
    process.exit(2);
  }, 800);
};
const poll = setInterval(() => {
  if (existsSync(stopFile)) {
    clearInterval(poll);
    onStop();
  }
}, 20);
console.log(${JSON.stringify(formatStepLine(100, 3, 1, 1, 100))});
console.log(${JSON.stringify(ckpt(100))});
setInterval(() => {}, 1000);
`,
    );
    const runsDir = path.join(tmp, "late", "runs");
    const mk = () =>
      new JobRunner({
        runsDir,
        cli: lateCli,
        env: { PATH: "/usr/bin:/bin" },
        schema: async () => SCHEMA,
        workspace: () => path.join(tmp, "late", "workspace"),
        onUpdate: () => {},
        onLines: () => {},
      });
    const argv = [
      "--data",
      "a.tokens",
      "--out",
      path.join(tmp, "late", "m.gguf"),
      "--steps",
      "1000",
    ];
    // The first session runs in a process of its own that exits right after
    // shutdown(), as the app does: in this process the runner would go on
    // reading after shutdown and hide what a quit loses. Its argv: the runner
    // module (another one can be passed to this test, to try an older runner)
    // and the CLI schema.
    const host = path.join(tmp, "late-host.ts");
    const schemaFile = path.join(tmp, "late-schema.json");
    fs.writeFileSync(schemaFile, JSON.stringify(SCHEMA));
    fs.writeFileSync(
      host,
      `const { JobRunner } = await import(Bun.argv[2]);
const schema = JSON.parse(await Bun.file(Bun.argv[3]).text());
const runner = new JobRunner({
  runsDir: ${JSON.stringify(runsDir)},
  cli: ${JSON.stringify(lateCli)},
  env: { PATH: "/usr/bin:/bin" },
  schema: async () => schema,
  workspace: () => ${JSON.stringify(path.join(tmp, "late", "workspace"))},
  onUpdate: () => {},
  onLines: () => {},
});
const j = await runner.start("pretrain", ${JSON.stringify(argv)});
const seen = () => runner.list().find((x) => x.id === j.id);
for (let i = 0; i < 400 && seen().lastCkpt?.step !== 100; i++) await Bun.sleep(25);
runner.shutdown();
console.log(JSON.stringify({ id: j.id, pid: seen().pid, step: seen().lastCkpt?.step ?? null }));
process.exit(0);
`,
    );
    const runnerModule = Bun.argv[2] ?? path.resolve(import.meta.dir, "../app/src/bun/jobs.ts");
    const hosted = Bun.spawnSync([
      process.execPath,
      "--no-install",
      host,
      runnerModule,
      schemaFile,
    ]);
    const quit = JSON.parse(hosted.stdout.toString()) as { id: string; pid: number; step: number };
    const j = { id: quit.id };
    check("the first session saw the checkpoint at step 100, then quit", quit.step === 100);
    const pid = quit.pid;
    for (let i = 0; i < 400; i++) {
      try {
        process.kill(pid, 0);
      } catch {
        break;
      }
      await Bun.sleep(25);
    }
    const next = mk();
    const r = next.list().find((x) => x.id === j.id)!;
    check(
      "the next launch reads the checkpoint the job wrote after the quit",
      r.lastCkpt?.step === 137 && r.stopAcknowledged === true,
      `last checkpoint ${r.lastCkpt?.step}, stop acknowledged ${r.stopAcknowledged}`,
    );
    const plan = resumeArgv(r.command, r.argv, r.lastCkpt?.step ?? null);
    check(
      "so Resume starts at step 137, where the files are",
      plan.ok && plan.argv.at(-1) === "137" && plan.argv.at(-2) === "--start-step",
      plan.ok ? plan.argv.slice(-4).join(" ") : plan.reason,
    );
    const lines = next.log(j.id, 100).lines;
    check(
      "and its log has every line once, each tagged with its stream",
      lines.length === 6 && lines.filter((l) => l.stream === "err").length === 1 &&
        lines.at(-1)!.text === "a warning on stderr after the quit",
      `${lines.length} lines: ${lines.map((l) => l.stream).join(",")}`,
    );
    next.shutdown();
    const third = mk();
    check(
      "a later launch reads nothing twice",
      third.log(j.id, 100).total === 6 &&
        third.list().find((x) => x.id === j.id)!.checkpoints.length === 2,
      `${third.log(j.id, 100).total} lines`,
    );
    third.shutdown();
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
