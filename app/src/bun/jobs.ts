// Running CLI jobs: spawn, stream, persist, cancel.
//
// Every job is a child process running the engine's own CLI with the app's
// bundled Bun. The app never trains in its own process: a crash, an OOM or a
// device loss in a job ends that job and nothing else, and the stdout contract
// the CLI already keeps for agents is all the app needs to follow a run.
//
// This file imports nothing from Electrobun, so tests/app-jobs.ts can drive it
// with a fake spawn and a fake clock, and the root type-check covers it.

import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { dirname, isAbsolute, join } from "node:path";
import { resolveArgvPaths } from "../shared/argv.ts";
import {
  type JobEvent,
  type JobState,
  jobsToStart,
  type LogLine,
  newJob,
  reduceJob,
  stopAcknowledged,
} from "../shared/jobs.ts";
import { checkpointsFromLog, seriesFromLines } from "../shared/runs.ts";
import type { CliSchema } from "../shared/schema.ts";

/**
 * How long a cancelled job has to acknowledge SIGINT before SIGTERM. A training
 * run acknowledges it at once with the CLI's stop line and is then left alone,
 * however long its checkpoint takes: SIGTERM during that save is what would
 * tear the checkpoint pair. Only a job that never acknowledges (a command with
 * no checkpoint to save) is escalated.
 */
export const CANCEL_GRACE_MS = 120_000;
/** How long after SIGTERM before SIGKILL. */
export const KILL_GRACE_MS = 10_000;
/** How often a run adopted from an earlier session is checked for having ended. */
export const ADOPTED_POLL_MS = 3000;
const FLUSH_MS = 150;

/** What the runner needs from a child process: the part of Bun's Subprocess it uses. */
export interface Child {
  readonly pid: number;
  readonly stdout: ReadableStream<Uint8Array>;
  readonly stderr: ReadableStream<Uint8Array>;
  readonly exited: Promise<unknown>;
  readonly exitCode: number | null;
  readonly signalCode: string | number | null;
}

export type Signal = "SIGINT" | "SIGTERM" | "SIGKILL";

interface Options {
  runsDir: string;
  cli: string;
  env: Record<string, string | undefined>;
  schema: () => Promise<CliSchema>;
  workspace: () => string;
  onUpdate: (job: JobState) => void;
  onLines: (id: string, from: number, lines: LogLine[]) => void;
  /** Start a child. Defaults to Bun.spawn, detached, so the job leads its own process group. */
  spawn?: (argv: string[], opts: { cwd: string; env: Record<string, string | undefined> }) => Child;
  /**
   * Signal a job's process and everything it started. Defaults to a kill of
   * the process group `pgid`, or of `pid` alone when there is none (Windows).
   */
  kill?: (pid: number, pgid: number | null, signal: Signal) => void;
  /**
   * Whether a run recorded as running by an earlier session is still that
   * run's process. Defaults to a check of the live process; see jobAlive.
   */
  alive?: (job: JobState) => boolean;
  now?: () => number;
  /** Run `fn` after `ms`. Defaults to setTimeout. */
  after?: (ms: number, fn: () => void) => void;
}

/** Sortable by start time, and safe as a folder name on every OS. */
function newId(): string {
  const t = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
  return `${t}-${Math.random().toString(36).slice(2, 6)}`;
}

function bunSpawn(argv: string[], opts: { cwd: string; env: Record<string, string | undefined> }) {
  return Bun.spawn(argv, {
    cwd: opts.cwd,
    env: opts.env,
    stdin: "ignore",
    stdout: "pipe",
    stderr: "pipe",
    // Its own process group, so a cancel reaches what the job started too (the
    // `pi` processes under style-restyle); a signal to the child alone does not.
    detached: true,
  });
}

function killGroup(pid: number, pgid: number | null, signal: Signal) {
  try {
    // No process groups on Windows: the process alone.
    process.kill(pgid === null ? pid : -pgid, signal);
  } catch (e) {
    // ESRCH: the group is already gone, which is what the signal was for.
    if ((e as { code?: string }).code !== "ESRCH") throw e;
  }
}

/**
 * Whether `job`'s process is still running. Its group must exist, and on POSIX
 * the process must still be this job's CLI: after a reboot a pid can belong to
 * anything, and Stop must never signal a process group this app did not start.
 */
function jobAlive(cli: string, job: JobState): boolean {
  if (!job.pid) return false;
  try {
    process.kill(job.pgid ? -job.pgid : job.pid, 0);
  } catch {
    // ESRCH: gone. EPERM: it exists but belongs to someone else, so not this job.
    return false;
  }
  if (process.platform === "win32") return true;
  const ps = Bun.spawnSync(["ps", "-o", "command=", "-p", String(job.pid)]);
  const command = ps.stdout.toString();
  return command.includes(cli) && new RegExp(`\\s${job.command}(\\s|$)`).test(command);
}

/** Write a file the app rewrites so that a crash mid-write leaves the old copy, never half of one. */
export function writeJson(path: string, value: unknown) {
  writeFileSync(`${path}.tmp`, JSON.stringify(value, null, 2));
  renameSync(`${path}.tmp`, path);
}

export class JobRunner {
  private jobs = new Map<string, JobState>();
  private procs = new Map<string, Child>();
  private pending = new Map<string, LogLine[]>();
  private lineCount = new Map<string, number>();
  private timer: ReturnType<typeof setInterval>;
  /** Set by shutdown(): from then on nothing new starts. */
  private closing = false;
  private scheduling = false;
  private rescheduled = false;
  private spawnChild: NonNullable<Options["spawn"]>;
  private killPid: NonNullable<Options["kill"]>;
  private alive: NonNullable<Options["alive"]>;
  private now: () => number;
  private after: NonNullable<Options["after"]>;

  constructor(private opts: Options) {
    this.spawnChild = opts.spawn ?? bunSpawn;
    this.killPid = opts.kill ?? killGroup;
    this.alive = opts.alive ?? ((job) => jobAlive(opts.cli, job));
    this.now = opts.now ?? Date.now;
    this.after = opts.after ?? ((ms, fn) => void setTimeout(fn, ms));
    mkdirSync(opts.runsDir, { recursive: true });
    this.load();
    this.timer = setInterval(() => this.flush(), FLUSH_MS);
  }

  list(): JobState[] {
    return [...this.jobs.values()].sort((a, b) => b.queuedAt - a.queuedAt);
  }

  private dir(id: string) {
    return join(this.opts.runsDir, id);
  }

  private save(s: JobState) {
    const { command, argv, gpu, cwd, paths, ...meta } = s;
    const dir = this.dir(s.id);
    if (!existsSync(join(dir, "argv.json"))) {
      writeJson(join(dir, "argv.json"), { command, argv, gpu, cwd, paths });
    }
    writeJson(join(dir, "meta.json"), meta);
  }

  /**
   * Runs from earlier sessions. A queued one died with the app. A running one
   * whose process is still alive (the app quit while it saved its checkpoint,
   * or crashed) is adopted: it holds the GPU, can be stopped, and is watched
   * until it ends. One whose process is gone died with the app.
   */
  private load() {
    for (const id of readdirSync(this.opts.runsDir)) {
      const dir = this.dir(id);
      try {
        const argv = JSON.parse(readFileSync(join(dir, "argv.json"), "utf8"));
        const meta = JSON.parse(readFileSync(join(dir, "meta.json"), "utf8"));
        let s: JobState = { ...meta, ...argv, id };
        if (s.status === "running" && this.alive(s)) {
          s = reduceJob(s, { type: "adopted", note: "still running from a previous session" });
          this.jobs.set(id, s);
          this.save(s);
          this.watch(id);
        } else if (s.status === "queued" || s.status === "running") {
          s = reduceJob(s, {
            type: "interrupted",
            note: "the app closed before this run finished",
            at: this.now(),
          });
          this.save(s);
        }
        this.jobs.set(id, s);
        const log = join(dir, "log.txt");
        this.lineCount.set(id, existsSync(log) ? readLog(log).length : 0);
      } catch (e) {
        console.warn(`runs: skipping ${dir}: ${(e as Error).message}`);
      }
    }
  }

  private apply(id: string, e: JobEvent, notify = true) {
    const before = this.jobs.get(id)!;
    const after = reduceJob(before, e);
    if (after === before) return;
    this.jobs.set(id, after);
    // A checkpoint is saved at once: its time is only known as the line arrives.
    if (after.status !== before.status || e.type !== "line" || after.lastCkpt !== before.lastCkpt) {
      this.save(after);
    }
    if (notify && (after.status !== before.status || e.type === "cancel-escalated")) {
      this.opts.onUpdate(after);
    }
  }

  async start(command: string, formArgv: string[]): Promise<JobState> {
    if (this.closing) throw new Error("the app is quitting: no new jobs");
    const cmd = (await this.opts.schema()).commands.find((c) => c.name === command);
    if (!cmd) throw new Error(`unknown command "${command}"`);
    const id = newId();
    const cwd = this.dir(id);
    mkdirSync(cwd, { recursive: true });
    const workspace = this.opts.workspace();
    mkdirSync(workspace, { recursive: true });
    const { argv, paths } = resolveArgvPaths(cmd, formArgv, { workspace, cwd }, {
      isAbsolute,
      join,
      exists: existsSync,
    });
    // Outputs land in folders the user named but may not have made yet.
    for (const p of paths) {
      if (p.fromDefault || !isAbsolute(p.value)) continue;
      if (p.kind === "dir-out") mkdirSync(p.value, { recursive: true });
      if (p.kind === "file-out" || p.kind === "prefix-out") {
        mkdirSync(dirname(p.value), { recursive: true });
      }
    }
    const s = newJob({ id, command, argv, gpu: cmd.gpu, cwd, paths, queuedAt: this.now() });
    this.jobs.set(id, s);
    this.lineCount.set(id, 0);
    this.save(s);
    this.opts.onUpdate(s);
    this.schedule();
    return this.jobs.get(id)!;
  }

  /**
   * Start what may start. Not reentrant: a spawn that fails calls back in here,
   * and a nested pass would read the job list the outer pass is still walking,
   * so it sets a flag and the outer pass runs once more instead.
   */
  private schedule() {
    if (this.closing) return;
    if (this.scheduling) {
      this.rescheduled = true;
      return;
    }
    this.scheduling = true;
    try {
      do {
        this.rescheduled = false;
        for (const id of jobsToStart(this.list())) this.spawn(id);
      } while (this.rescheduled && !this.closing);
    } finally {
      this.scheduling = false;
    }
  }

  private spawn(id: string) {
    const s = this.jobs.get(id)!;
    if (s.status !== "queued" || this.closing) return;
    let proc: Child;
    try {
      proc = this.spawnChild(
        [process.execPath, "--no-install", this.opts.cli, s.command, ...s.argv],
        { cwd: s.cwd, env: this.opts.env },
      );
    } catch (e) {
      this.apply(id, { type: "spawn-failed", message: (e as Error).message, at: this.now() });
      this.schedule();
      return;
    }
    this.procs.set(id, proc);
    // Detached, so on POSIX the child leads a process group of its own pid.
    const pgid = process.platform === "win32" ? null : proc.pid;
    this.apply(id, { type: "started", at: this.now(), pid: proc.pid, pgid });
    void Promise.all([
      this.pump(id, proc.stdout, "out"),
      this.pump(id, proc.stderr, "err"),
      proc.exited,
    ])
      .then(() => {
        this.procs.delete(id);
        this.flush();
        const signal = proc.signalCode === null ? null : String(proc.signalCode);
        this.apply(id, { type: "exited", code: proc.exitCode, signal, at: this.now() });
        this.schedule();
      });
  }

  private async pump(id: string, stream: ReadableStream<Uint8Array>, kind: LogLine["stream"]) {
    const decoder = new TextDecoder();
    let rest = "";
    const take = (text: string) => {
      const q = this.pending.get(id) ?? [];
      q.push({ stream: kind, text });
      this.pending.set(id, q);
      this.apply(id, { type: "line", text, at: this.now() }, false);
    };
    for await (const chunk of stream) {
      const parts = (rest + decoder.decode(chunk, { stream: true })).split(/\r?\n/);
      rest = parts.pop()!;
      for (const text of parts) take(text);
    }
    rest += decoder.decode();
    if (rest) take(rest);
  }

  /** Lines go to disk and to the window in batches, so a chatty job cannot flood either. */
  private flush() {
    for (const [id, lines] of this.pending) {
      if (lines.length === 0) continue;
      this.pending.set(id, []);
      appendFileSync(join(this.dir(id), "log.txt"), lines.map((l) => l.text + "\n").join(""));
      const from = this.lineCount.get(id) ?? 0;
      this.lineCount.set(id, from + lines.length);
      this.opts.onLines(id, from, lines);
      this.opts.onUpdate(this.jobs.get(id)!);
    }
  }

  /**
   * Cancel (and Stop, for a run adopted from an earlier session). The first
   * press sends SIGINT: a training run acknowledges it with the CLI's stop
   * line, finishes its step, writes a checkpoint and exits by itself, and is
   * then left alone however long that takes. A second press after that
   * acknowledgement sends SIGINT again, the CLI's exit-at-once path, which
   * keeps the last checkpoint that was fully written. A job that never
   * acknowledges gets SIGTERM after CANCEL_GRACE_MS and SIGKILL after
   * KILL_GRACE_MS more. Every signal goes to the job's process group.
   */
  cancel(id: string): boolean {
    const s = this.jobs.get(id);
    if (!s) return false;
    if (s.status === "queued") {
      this.apply(id, { type: "cancel-requested", at: this.now() });
      this.schedule();
      return true;
    }
    if (s.status !== "running") return true;
    if (s.cancelRequested) {
      // Before the acknowledgement a second press is most likely a double
      // click, and a second SIGINT would skip the checkpoint it asked for.
      if (stopAcknowledged(s) && !s.escalated) {
        this.apply(id, { type: "cancel-escalated", signal: "SIGINT", at: this.now() });
        this.signal(id, "SIGINT");
      }
      return true;
    }
    this.apply(id, { type: "cancel-requested", at: this.now() });
    this.signal(id, "SIGINT");
    const startedAt = s.startedAt;
    const same = () => {
      const now = this.jobs.get(id)!;
      return now.status === "running" && now.startedAt === startedAt;
    };
    this.after(CANCEL_GRACE_MS, () => {
      if (!same() || stopAcknowledged(this.jobs.get(id)!)) return;
      this.apply(id, { type: "cancel-escalated", signal: "SIGTERM", at: this.now() });
      this.signal(id, "SIGTERM");
      this.after(KILL_GRACE_MS, () => {
        if (!same()) return;
        this.apply(id, { type: "cancel-escalated", signal: "SIGKILL", at: this.now() });
        this.signal(id, "SIGKILL");
      });
    });
    return true;
  }

  private signal(id: string, signal: Signal) {
    const s = this.jobs.get(id)!;
    if (s.pid) this.killPid(s.pid, s.pgid ?? null, signal);
  }

  /**
   * Check an adopted run every ADOPTED_POLL_MS until its process is gone. The
   * app is not its parent, so its exit code cannot be known: it ends as
   * `ended`, and its files say how it went.
   */
  private watch(id: string) {
    this.after(ADOPTED_POLL_MS, () => {
      if (this.closing) return;
      const s = this.jobs.get(id)!;
      if (s.status !== "running") return;
      if (this.alive(s)) return this.watch(id);
      this.apply(id, {
        type: "vanished",
        note: "ended (outcome unknown, see its files)",
        at: this.now(),
      });
      this.schedule();
    });
  }

  /** The loss curve and the checkpoints, with each checkpoint's time from the job state. */
  series(id: string) {
    const s = this.jobs.get(id);
    if (!s) throw new Error(`no run ${id}`);
    const path = join(this.dir(id), "log.txt");
    const lines = existsSync(path) ? readLog(path).map((l) => l.text) : [];
    const times = new Map((s.checkpoints ?? []).map((c) => [c.step, c.at]));
    return {
      series: seriesFromLines(lines),
      checkpoints: checkpointsFromLog(s.argv, lines).map((c) => ({
        ...c,
        at: times.get(c.step) ?? null,
      })),
    };
  }

  log(id: string, tail: number): { lines: LogLine[]; total: number } {
    const path = join(this.dir(id), "log.txt");
    const all = existsSync(path) ? readLog(path) : [];
    return { lines: all.slice(-tail), total: all.length };
  }

  /**
   * Quitting the app stops its jobs the way Cancel does, with SIGINT, so a
   * training run saves a checkpoint instead of being cut off mid-write. The
   * runs are detached and finish that save after the app is gone; the next
   * launch adopts any that is still going (see load). Nothing starts after
   * this, including the next queued job when a running one exits, and the
   * queued ones are cancelled.
   */
  shutdown() {
    this.closing = true;
    clearInterval(this.timer);
    this.flush();
    for (const s of this.list()) {
      if (s.status !== "queued") continue;
      this.apply(s.id, { type: "cancel-requested", at: this.now() }, false);
      this.note(s.id, "the app quit before it started");
    }
    for (const id of this.procs.keys()) {
      const s = this.jobs.get(id)!;
      if (!s.cancelRequested) {
        this.apply(id, { type: "cancel-requested", at: this.now() }, false);
        this.signal(id, "SIGINT");
      }
      this.note(id, "the app quit while it ran, and asked it to save a checkpoint and stop");
    }
  }

  private note(id: string, note: string) {
    const s = { ...this.jobs.get(id)!, note };
    this.jobs.set(id, s);
    this.save(s);
  }
}

/** The log file has no stream column, so a line read back is stdout unless it is an `error:` line. */
function readLog(path: string): LogLine[] {
  const text = readFileSync(path, "utf8");
  const lines = text.endsWith("\n") ? text.slice(0, -1).split("\n") : text ? text.split("\n") : [];
  return lines.map((t) => ({ stream: t.startsWith("error:") ? "err" : "out", text: t }));
}
