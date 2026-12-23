// Running CLI jobs: spawn, stream, persist, cancel.
//
// Every job is a child process running the engine's own CLI with the app's
// bundled Bun. The app never trains in its own process: a crash, an OOM or a
// device loss in a job ends that job and nothing else, and the stdout contract
// the CLI already keeps for agents is all the app needs to follow a run.
//
// A job writes its stdout and stderr straight to log.out and log.err in its run
// folder, and the app tails those files. A pipe would die with the app, and a
// run the app quit on goes on writing (its last checkpoint line among them),
// so its output has to outlive the app for the next launch to read it.
//
// This file imports nothing from Electrobun, so tests/app-jobs.ts can drive it
// with a fake spawn and a fake clock, and the root type-check covers it.

import {
  appendFileSync,
  closeSync,
  existsSync,
  fstatSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, isAbsolute, join } from "node:path";
import { resolveArgvPaths } from "../shared/argv.ts";
import { EVAL_COMMANDS, scoreFromJob, type ScoreRead } from "../shared/compare.ts";
import {
  type ChatMessage,
  isChatSession,
  type JobArgv,
  type JobEvent,
  type JobState,
  jobsToStart,
  type LogLine,
  newJob,
  reduceJob,
  savesOnStop,
  stopAcknowledged,
} from "../shared/jobs.ts";
import { STOP_FILE_ENV } from "../../../src/train/progress.ts";
import {
  checkpointsFromFiles,
  flagValue,
  heldOutFromLines,
  optimizerSidecarPath,
  parseRunLine,
  seriesFromLines,
  stepFromCheckpointPath,
} from "../shared/runs.ts";
import type { CliSchema } from "../shared/schema.ts";
import { type FailureRow, matchFailure } from "../shared/failures.ts";

/**
 * How long a cancelled job has to acknowledge its stop request before SIGTERM.
 * A training run acknowledges it at once with the CLI's stop line and is then
 * left alone, however long its checkpoint takes: SIGTERM during that save is
 * what would tear the checkpoint pair. Only a job that never acknowledges (a
 * command with no checkpoint to save, which SIGINT usually ends first) is
 * escalated.
 */
export const CANCEL_GRACE_MS = 120_000;
/** How long after SIGTERM before SIGKILL. */
export const KILL_GRACE_MS = 10_000;
/** How often an exited job's process group is checked for children still writing. */
const GROUP_POLL_MS = 1000;
/** How often a run adopted from an earlier session is checked for having ended. */
export const ADOPTED_POLL_MS = 3000;
const FLUSH_MS = 150;
/** A job's stop file, in its run folder; its path goes to the job as STOP_FILE_ENV. */
const STOP_FILE = "stop";

/** What the runner needs from a child process: the part of Bun's Subprocess it uses. */
export interface Child {
  readonly pid: number;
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
  /**
   * A job's status changed while this session watched it, with its state
   * before and after. Not called for what load() finds of runs that ended
   * while the app was closed. What it throws is logged, not raised: it runs
   * inside the update that goes on to start the next queued job.
   */
  onStatus?: (before: JobState, after: JobState) => void;
  /**
   * Start a child writing its stdout to `out` and its stderr to `err`, files
   * that already exist and are empty. Defaults to Bun.spawn, detached, so the
   * job leads its own process group.
   */
  spawn?: (argv: string[], opts: SpawnOpts) => Child;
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
  /**
   * Whether process group `pgid` still has members. Defaults to a signal-0
   * probe. A job's own children can outlive it and still write to its files.
   */
  groupAlive?: (pgid: number) => boolean;
  now?: () => number;
  /** Run `fn` after `ms`. Defaults to setTimeout. */
  after?: (ms: number, fn: () => void) => void;
}

/** Sortable by start time, and safe as a folder name on every OS. */
function newId(): string {
  const t = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
  return `${t}-${Math.random().toString(36).slice(2, 6)}`;
}

export interface SpawnOpts {
  cwd: string;
  env: Record<string, string | undefined>;
  out: string;
  err: string;
}

function bunSpawn(argv: string[], opts: SpawnOpts) {
  return Bun.spawn(argv, {
    cwd: opts.cwd,
    env: opts.env,
    stdin: "ignore",
    stdout: Bun.file(opts.out),
    stderr: Bun.file(opts.err),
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
function groupHasMembers(pgid: number): boolean {
  try {
    process.kill(-pgid, 0);
    return true;
  } catch {
    return false;
  }
}

export function jobAlive(cli: string, job: JobState, platform = process.platform): boolean {
  // Never on Windows: it reuses pids, there is no `ps` here to check what a
  // pid runs now, and a live pid alone could be any program after a reboot,
  // which Stop would then kill and the GPU queue would wait on. Such a run
  // reloads as one the app closed on, as it did before adoption existed.
  if (platform === "win32" || !job.pid) return false;
  try {
    process.kill(job.pgid ? -job.pgid : job.pid, 0);
  } catch {
    // ESRCH: gone. EPERM: it exists but belongs to someone else, so not this job.
    return false;
  }
  const ps = Bun.spawnSync(["ps", "-o", "command=", "-p", String(job.pid)]);
  const command = ps.stdout.toString();
  return command.includes(cli) && new RegExp(`\\s${job.command}(\\s|$)`).test(command);
}

/**
 * The lines a job appends to one of its output files, read from where the
 * last read stopped. `skip` drops that many lines first: the ones an earlier
 * session already read into the run's record.
 */
class Tail {
  private pos = 0;
  private rest = "";
  private decoder = new TextDecoder();
  constructor(readonly path: string, readonly stream: LogLine["stream"], private skip = 0) {}

  /** The new complete lines; with `end` (the writer has exited), also a last one without a newline. */
  read(end = false): string[] {
    let text = this.rest;
    if (existsSync(this.path)) {
      const fd = openSync(this.path, "r");
      try {
        const size = fstatSync(fd).size;
        if (size > this.pos) {
          const buf = new Uint8Array(size - this.pos);
          const n = readSync(fd, buf, 0, buf.length, this.pos);
          this.pos += n;
          text += this.decoder.decode(buf.subarray(0, n), { stream: true });
        }
      } finally {
        closeSync(fd);
      }
    }
    const lines = text.split(/\r?\n/);
    this.rest = lines.pop()!;
    if (end) {
      this.rest += this.decoder.decode();
      if (this.rest) lines.push(this.rest);
      this.rest = "";
    }
    const skipped = Math.min(this.skip, lines.length);
    this.skip -= skipped;
    return lines.slice(skipped);
  }
}

/** Write a file the app rewrites so that a crash mid-write leaves the old copy, never half of one. */
export function writeJson(path: string, value: unknown) {
  writeFileSync(`${path}.tmp`, JSON.stringify(value, null, 2));
  renameSync(`${path}.tmp`, path);
}

export class JobRunner {
  private jobs = new Map<string, JobState>();
  private procs = new Map<string, Child>();
  /** The output files of every job still running, this session's and adopted ones. */
  private tails = new Map<string, Tail[]>();
  private pending = new Map<string, LogLine[]>();
  /** Each model's chat session, from the model path the Chat page passed to its job id. */
  private chats = new Map<string, string>();
  /** How many turn files each chat session has been given. */
  private turns = new Map<string, number>();
  private lineCount = new Map<string, number>();
  private timer: ReturnType<typeof setInterval>;
  /** Set by shutdown(): from then on nothing new starts. */
  private closing = false;
  private scheduling = false;
  private rescheduled = false;
  private spawnChild: NonNullable<Options["spawn"]>;
  private killPid: NonNullable<Options["kill"]>;
  private alive: NonNullable<Options["alive"]>;
  private groupAlive: NonNullable<Options["groupAlive"]>;
  private now: () => number;
  private after: NonNullable<Options["after"]>;

  constructor(private opts: Options) {
    this.spawnChild = opts.spawn ?? bunSpawn;
    this.killPid = opts.kill ?? killGroup;
    this.alive = opts.alive ?? ((job) => jobAlive(opts.cli, job));
    this.groupAlive = opts.groupAlive ?? groupHasMembers;
    this.now = opts.now ?? Date.now;
    this.after = opts.after ?? ((ms, fn) => void setTimeout(fn, ms));
    mkdirSync(opts.runsDir, { recursive: true });
    this.load();
    this.timer = setInterval(() => {
      for (const id of this.tails.keys()) this.drain(id, this.now());
      this.flush();
    }, FLUSH_MS);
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
        const s: JobState = { ...meta, ...argv, id };
        this.jobs.set(id, s);
        const record = readRecord(dir);
        this.lineCount.set(id, record.length);
        if (s.status === "queued") {
          this.apply(id, { type: "interrupted", note: CLOSED, at: this.now() }, false);
          continue;
        }
        if (s.status !== "running") continue;
        const alive = this.alive(s);
        // What the job wrote after the last session stopped reading: the lines
        // it printed while it saved after the app quit, its last checkpoint
        // line among them. Dated by the files' last write, the closest known time.
        const tails = this.tailsFor(id, record);
        this.tails.set(id, tails);
        const written = Math.max(
          0,
          ...tails.map((t) => existsSync(t.path) ? statSync(t.path).mtimeMs : 0),
        );
        this.drain(id, written || this.now(), !alive);
        this.flush(false);
        if (alive) {
          this.apply(id, { type: "adopted", note: "still running from a previous session" }, false);
          this.save(this.jobs.get(id)!);
          this.watch(id);
          // No page holds its conversation any more, so nothing will send it a turn.
          if (isChatSession(s)) this.endSession(id);
        } else {
          this.tails.delete(id);
          this.apply(id, { type: "interrupted", note: CLOSED, at: this.now() }, false);
        }
      } catch (e) {
        this.jobs.delete(id);
        console.warn(`runs: skipping ${dir}: ${(e as Error).message}`);
      }
    }
  }

  /** Readers for a job's output files, past the lines its record already holds. */
  private tailsFor(id: string, record: LogLine[] = []): Tail[] {
    const count = (stream: LogLine["stream"]) => record.filter((l) => l.stream === stream).length;
    return [
      new Tail(join(this.dir(id), "log.out"), "out", count("out")),
      new Tail(join(this.dir(id), "log.err"), "err", count("err")),
    ];
  }

  /** Read what the job's files gained since the last read into the pending lines. */
  private drain(id: string, at: number, end = false) {
    for (const tail of this.tails.get(id) ?? []) {
      for (const text of tail.read(end)) {
        const q = this.pending.get(id) ?? [];
        q.push({ stream: tail.stream, text });
        this.pending.set(id, q);
        this.apply(id, { type: "line", text, at }, false);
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
    if (notify && after.status !== before.status && this.opts.onStatus) {
      try {
        this.opts.onStatus(before, after);
      } catch (err) {
        console.error(`onStatus for run ${id}: ${(err as Error).message}`);
      }
    }
  }

  /**
   * Send a chat turn, with its complete conversation, to the model's session
   * (`generate --chat --session`), and start one when the model has none that
   * still takes turns. The turn is a file in the session's run folder, and its
   * reply is the job's stdout line for that turn number.
   */
  async chatTurn(
    model: string,
    messages: ChatMessage[],
    maxTokens?: number,
  ): Promise<{ id: string; turn: number }> {
    const open = this.chats.get(model);
    const s = open === undefined ? undefined : this.jobs.get(open);
    if (s && this.takesTurns(s)) {
      const turn = (this.turns.get(s.id) ?? 0) + 1;
      writeTurn(this.dir(s.id), turn, messages, maxTokens);
      this.turns.set(s.id, turn);
      return { id: s.id, turn };
    }
    const job = await this.start("generate", ({ cwd }) => {
      writeTurn(cwd, 1, messages, maxTokens);
      return ["--model", model, "--chat", "--session", cwd];
    });
    this.chats.set(model, job.id);
    this.turns.set(job.id, 1);
    return { id: job.id, turn: 1 };
  }

  /** End the model's chat session once the turns already sent are answered: the Chat page closed. */
  endChat(model: string) {
    const id = this.chats.get(model);
    if (id !== undefined) this.endSession(id);
  }

  /** A session that will still read a new turn: queued or running, and not asked to end. */
  private takesTurns(s: JobState) {
    return (s.status === "queued" || s.status === "running") && !s.cancelRequested &&
      !existsSync(this.stopPath(s.id));
  }

  /**
   * Ask a session to end through its stop file. It answers the turn files
   * already written first, so a turn sent just before is never lost, and then
   * exits 0. A session still queued answers its turns and ends when it starts.
   */
  private endSession(id: string) {
    const s = this.jobs.get(id);
    if (!s || !this.takesTurns(s)) return;
    const tmp = `${this.stopPath(id)}.tmp`;
    writeFileSync(tmp, "stop");
    renameSync(tmp, this.stopPath(id));
  }

  async start(command: string, formArgv: JobArgv): Promise<JobState> {
    if (this.closing) throw new Error("the app is quitting: no new jobs");
    const cmd = (await this.opts.schema()).commands.find((c) => c.name === command);
    if (!cmd) throw new Error(`unknown command "${command}"`);
    const id = newId();
    const cwd = this.dir(id);
    mkdirSync(cwd, { recursive: true });
    const workspace = this.opts.workspace();
    mkdirSync(workspace, { recursive: true });
    const inputArgv = typeof formArgv === "function"
      ? await formArgv({ id, cwd, workspace })
      : formArgv;
    const { argv, paths } = resolveArgvPaths(cmd, inputArgv, { workspace, cwd }, {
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
    // A chat session holds the one GPU slot while nobody types: any other GPU
    // job ends it, and starts once its last turn is answered.
    if (cmd.gpu) {
      for (const other of this.jobs.values()) if (isChatSession(other)) this.endSession(other.id);
    }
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
    const out = join(this.dir(id), "log.out");
    const err = join(this.dir(id), "log.err");
    try {
      // Empty files first: a file target is written from its start without
      // being truncated, so anything already there would show through.
      writeFileSync(out, "");
      writeFileSync(err, "");
      proc = this.spawnChild(
        [process.execPath, "--no-install", this.opts.cli, s.command, ...s.argv],
        { cwd: s.cwd, env: { ...this.opts.env, [STOP_FILE_ENV]: this.stopPath(id) }, out, err },
      );
    } catch (e) {
      this.apply(id, { type: "spawn-failed", message: (e as Error).message, at: this.now() });
      this.schedule();
      return;
    }
    this.procs.set(id, proc);
    // Detached, so on POSIX the child leads a process group of its own pid.
    const pgid = process.platform === "win32" ? null : proc.pid;
    this.apply(id, { type: "started", at: this.now(), pid: proc.pid, pgid, stopFile: true });
    this.tails.set(id, this.tailsFor(id));
    void proc.exited
      .then(() => {
        // Written to files rather than pipes, so all of the job's own lines are
        // on disk by now. Its children may still be writing: see closeTails.
        this.drain(id, this.now());
        this.procs.delete(id);
        this.flush();
        const signal = proc.signalCode === null ? null : String(proc.signalCode);
        this.apply(id, { type: "exited", code: proc.exitCode, signal, at: this.now() });
        this.schedule();
        this.closeTails(id, pgid);
      });
  }

  /**
   * Stop reading a job's files once nothing can write to them any more: when
   * its process group is empty, since a child it started with inherited stdio
   * shares the files and can outlive it. Until then the flush
   * timer keeps reading them. Without a group (Windows), at once.
   */
  private closeTails(id: string, pgid: number | null) {
    if (pgid !== null && this.groupAlive(pgid)) {
      this.after(GROUP_POLL_MS, () => this.closeTails(id, pgid));
      return;
    }
    this.drain(id, this.now(), true);
    this.tails.delete(id);
    this.flush();
  }

  /** Lines go to disk and to the window in batches, so a chatty job cannot flood either. */
  private flush(notify = true) {
    for (const [id, lines] of this.pending) {
      if (lines.length === 0) continue;
      this.pending.set(id, []);
      // The run's record: both streams, in the order they were read, so the
      // log view keeps them interleaved and tagged after a restart.
      appendFileSync(
        join(this.dir(id), RECORD),
        lines.map((l) => JSON.stringify({ s: l.stream, t: l.text }) + "\n").join(""),
      );
      const from = this.lineCount.get(id) ?? 0;
      this.lineCount.set(id, from + lines.length);
      if (!notify) continue;
      this.opts.onLines(id, from, lines);
      this.opts.onUpdate(this.jobs.get(id)!);
    }
  }

  /**
   * Cancel (and Stop, for a run adopted from an earlier session). The first
   * press asks the job to stop (see requestStop): a training run acknowledges
   * it with the CLI's stop line, finishes its step, writes a checkpoint and
   * exits by itself, and is then left alone however long that takes. A second
   * press after that acknowledgement asks again, the CLI's exit-at-once path,
   * which keeps the last checkpoint that was fully written. A job that never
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
      // click, and a second request would skip the checkpoint it asked for.
      if (stopAcknowledged(s) && !s.escalated) {
        this.apply(id, { type: "cancel-escalated", signal: "SIGINT", at: this.now() });
        this.requestStop(id, true);
      }
      return true;
    }
    this.apply(id, { type: "cancel-requested", at: this.now() });
    this.requestStop(id, false);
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

  /**
   * Ask a job to stop: to save and exit (`now` false), or to exit at once.
   *
   * A training run started with a stop file gets it written, on every OS, and
   * no signal. On Windows a signal cannot be sent at all (a kill with SIGINT
   * terminates the process, the torn checkpoint this exists to prevent), and on
   * POSIX a SIGINT beside the file would count as the second request and skip
   * the checkpoint. Every other job gets SIGINT: a command with nothing to save
   * ends on it at once (on Windows the kill ends it), where a file it never
   * reads would leave it running until the grace period. So does a training run
   * an older version of the app started, which has no stop file to read.
   */
  private requestStop(id: string, now: boolean) {
    const s = this.jobs.get(id)!;
    if (s.stopFile && savesOnStop(s.command)) {
      // Whole, never half-written: the CLI reads the file every 250 ms.
      const tmp = `${this.stopPath(id)}.tmp`;
      writeFileSync(tmp, now ? "now" : "stop");
      renameSync(tmp, this.stopPath(id));
    } else this.signal(id, "SIGINT");
  }

  private stopPath(id: string) {
    return join(this.dir(id), STOP_FILE);
  }

  private signal(id: string, signal: Signal) {
    const s = this.jobs.get(id)!;
    // An adopted run's pid was checked when it was adopted and at each poll,
    // and can have been freed and reused since: check it is still the run.
    if (s.adopted && !this.alive(s)) return;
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
      this.drain(id, this.now(), true);
      this.tails.delete(id);
      this.flush();
      this.apply(id, {
        type: "vanished",
        note: "ended (outcome unknown, see its files)",
        at: this.now(),
      });
      this.schedule();
    });
  }

  /** The loss curve and the checkpoints, with each checkpoint's time from the job state. */
  /** What every eval run recorded, or why it recorded nothing readable. Reads logs only: no eval runs again. */
  scores(): ScoreRead[] {
    return this.list().filter((s) => EVAL_COMMANDS.has(s.command)).map((s) =>
      scoreFromJob(
        s,
        readRecord(this.dir(s.id)).filter((l) => l.stream === "out").map((l) => l.text),
      )!
    );
  }

  series(id: string) {
    const s = this.jobs.get(id);
    if (!s) throw new Error(`no run ${id}`);
    const lines = readRecord(this.dir(id)).map((l) => l.text);
    const times = new Map((s.checkpoints ?? []).map((c) => [c.step, c.at]));
    const out = (flagValue(s.argv, "out") ?? "").trim();
    const files = out ? this.scanCheckpointFiles(out) : [];
    return {
      series: seriesFromLines(lines),
      heldOut: heldOutFromLines(lines),
      run: lines.map(parseRunLine).find((r) => r !== null) ?? null,
      checkpoints: checkpointsFromFiles(s.argv, lines, files).map((c) => ({
        ...c,
        at: times.get(c.step) ?? null,
      })),
    };
  }

  /** GGUF files in the output's folder that match this run's checkpoint naming. */
  private scanCheckpointFiles(
    out: string,
  ): { path: string; sizeMB: number; step: number | null }[] {
    const dir = dirname(out);
    if (!existsSync(dir)) return [];
    const outBase = basename(out);
    const files: { path: string; sizeMB: number; step: number | null }[] = [];
    for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      const isCanonical = name === outBase;
      const step = stepFromCheckpointPath(out, p) ?? stepFromCheckpointPath(outBase, name);
      if (isCanonical || step !== null) {
        try {
          const st = statSync(p);
          if (st.isFile()) files.push({ path: p, sizeMB: Math.round(st.size / 1e6), step });
        } catch {
          // raced with deletion
        }
      }
    }
    // Prefer the actual out path for the canonical file when it exists.
    if (existsSync(out)) {
      const has = files.some((f) => f.path === out);
      if (!has) {
        try {
          const st = statSync(out);
          if (st.isFile()) files.push({ path: out, sizeMB: Math.round(st.size / 1e6), step: null });
        } catch {}
      }
    }
    return files;
  }

  /**
   * Delete a checkpoint GGUF and any sidecar that belongs to it. Only the CLI's
   * canonical `--out` has an `.optstate`; kept step files have one only when a
   * person placed it there by hand.
   */
  deleteCheckpoint(id: string, checkpointPath: string): { ok: boolean; deleted: string[] } {
    const s = this.jobs.get(id);
    if (!s) throw new Error(`no run ${id}`);
    const out = (flagValue(s.argv, "out") ?? "").trim();
    if (!out) throw new Error("this run has no --out");
    const allowed = checkpointPath === out || stepFromCheckpointPath(out, checkpointPath) !== null;
    if (!allowed) throw new Error("that file is not a checkpoint of this run");
    const targets = [checkpointPath];
    if (checkpointPath === out) {
      targets.push(optimizerSidecarPath(out));
    } else {
      const handPlaced = `${checkpointPath}.optstate`;
      if (existsSync(handPlaced)) targets.push(handPlaced);
    }
    const deleted: string[] = [];
    for (const p of targets) {
      try {
        if (existsSync(p)) {
          unlinkSync(p);
          deleted.push(p);
        }
      } catch (e) {
        throw new Error(`could not delete ${p}: ${(e as Error).message}`);
      }
    }
    return { ok: true, deleted };
  }

  log(id: string, tail: number): { lines: LogLine[]; total: number } {
    const all = readRecord(this.dir(id));
    return { lines: all.slice(-tail), total: all.length };
  }

  /** The failure-table row that explains a failed run's last error, or null (also for any other status). */
  failure(id: string, rows: FailureRow[]): FailureRow | null {
    const s = this.jobs.get(id);
    if (!s) throw new Error(`no run ${id}`);
    if (s.status !== "failed") return null;
    return matchFailure(rows, this.log(id, 200).lines.map((l) => l.text));
  }

  /**
   * Quitting the app stops its jobs the way Cancel does (requestStop), so a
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
        this.requestStop(id, false);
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

const CLOSED = "the app closed before this run finished";

/** A chat session's turn file, written whole: the session reads `turn-<n>.json` only once it exists. */
function writeTurn(dir: string, n: number, messages: ChatMessage[], maxTokens?: number) {
  writeJson(
    join(dir, `turn-${n}.json`),
    maxTokens === undefined ? { messages } : { messages, maxTokens },
  );
}

/** The run's record of its output, one JSON line per output line: `{"s":"out"|"err","t":text}`. */
const RECORD = "log.jsonl";

/**
 * A run's output as the app read it. Runs from before the record existed have
 * a log.txt with no stream column, where a line is stdout unless it is an
 * `error:` line.
 */
function readRecord(dir: string): LogLine[] {
  const record = join(dir, RECORD);
  if (existsSync(record)) {
    return readFileSync(record, "utf8").split("\n").filter((l) => l !== "").map((l) => {
      const { s, t } = JSON.parse(l) as { s: LogLine["stream"]; t: string };
      return { stream: s, text: t };
    });
  }
  const legacy = join(dir, "log.txt");
  if (!existsSync(legacy)) return [];
  const text = readFileSync(legacy, "utf8");
  const lines = text.endsWith("\n") ? text.slice(0, -1).split("\n") : text ? text.split("\n") : [];
  return lines.map((t) => ({ stream: t.startsWith("error:") ? "err" : "out", text: t }));
}
