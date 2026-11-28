// Running CLI jobs: spawn, stream, persist, cancel.
//
// Every job is a child process running the engine's own CLI with the app's
// bundled Bun. The app never trains in its own process: a crash, an OOM or a
// device loss in a job ends that job and nothing else, and the stdout contract
// the CLI already keeps for agents is all the app needs to follow a run.

import {
  appendFileSync,
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { dirname, isAbsolute, join } from "node:path";
import type { Subprocess } from "bun";
import { resolveArgvPaths } from "../shared/argv.ts";
import { type JobEvent, type JobState, jobsToStart, newJob, reduceJob } from "../shared/jobs.ts";
import type { LogLine } from "../shared/rpc.ts";
import { checkpointsFromLog, seriesFromLines } from "../shared/runs.ts";
import type { CliSchema } from "../shared/schema.ts";

/** How long a cancelled job gets after SIGINT before SIGTERM. */
const CANCEL_GRACE_MS = 5000;
const FLUSH_MS = 150;

interface Options {
  runsDir: string;
  cli: string;
  env: Record<string, string | undefined>;
  schema: () => Promise<CliSchema>;
  workspace: () => string;
  onUpdate: (job: JobState) => void;
  onLines: (id: string, from: number, lines: LogLine[]) => void;
}

/** Sortable by start time, and safe as a folder name on every OS. */
function newId(): string {
  const t = new Date().toISOString().replace(/[-:]/g, "").replace("T", "-").slice(0, 15);
  return `${t}-${Math.random().toString(36).slice(2, 6)}`;
}

export class JobRunner {
  private jobs = new Map<string, JobState>();
  private procs = new Map<string, Subprocess>();
  private pending = new Map<string, LogLine[]>();
  private lineCount = new Map<string, number>();
  private timer: ReturnType<typeof setInterval>;

  constructor(private opts: Options) {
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
      writeFileSync(
        join(dir, "argv.json"),
        JSON.stringify({ command, argv, gpu, cwd, paths }, null, 2),
      );
    }
    writeFileSync(join(dir, "meta.json"), JSON.stringify(meta, null, 2));
  }

  /** Runs from earlier sessions. One still queued or running died with the app. */
  private load() {
    for (const id of readdirSync(this.opts.runsDir)) {
      const dir = this.dir(id);
      try {
        const argv = JSON.parse(readFileSync(join(dir, "argv.json"), "utf8"));
        const meta = JSON.parse(readFileSync(join(dir, "meta.json"), "utf8"));
        let s: JobState = { ...meta, ...argv, id };
        if (s.status === "queued" || s.status === "running") {
          s = reduceJob(s, {
            type: "interrupted",
            note: "the app closed before this run finished",
            at: Date.now(),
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
    if (notify && after.status !== before.status) this.opts.onUpdate(after);
  }

  async start(command: string, formArgv: string[]): Promise<JobState> {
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
    const s = newJob({ id, command, argv, gpu: cmd.gpu, cwd, paths, queuedAt: Date.now() });
    this.jobs.set(id, s);
    this.lineCount.set(id, 0);
    this.save(s);
    this.opts.onUpdate(s);
    this.schedule();
    return this.jobs.get(id)!;
  }

  private schedule() {
    for (const id of jobsToStart(this.list())) this.spawn(id);
  }

  private spawn(id: string) {
    const s = this.jobs.get(id)!;
    let proc: Subprocess<"ignore", "pipe", "pipe">;
    try {
      proc = Bun.spawn([process.execPath, "--no-install", this.opts.cli, s.command, ...s.argv], {
        cwd: s.cwd,
        env: this.opts.env,
        stdin: "ignore",
        stdout: "pipe",
        stderr: "pipe",
      });
    } catch (e) {
      this.apply(id, { type: "spawn-failed", message: (e as Error).message, at: Date.now() });
      this.schedule();
      return;
    }
    this.procs.set(id, proc);
    this.apply(id, { type: "started", at: Date.now() });
    void Promise.all([
      this.pump(id, proc.stdout, "out"),
      this.pump(id, proc.stderr, "err"),
      proc.exited,
    ])
      .then(() => {
        this.procs.delete(id);
        this.flush();
        const signal = proc.signalCode === null ? null : String(proc.signalCode);
        this.apply(id, { type: "exited", code: proc.exitCode, signal, at: Date.now() });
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
      this.apply(id, { type: "line", text, at: Date.now() }, false);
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

  /** SIGINT first, so a trainer can stop between steps; SIGTERM if it has not exited by then. */
  cancel(id: string): boolean {
    const s = this.jobs.get(id);
    if (!s) return false;
    this.apply(id, { type: "cancel-requested", at: Date.now() });
    const proc = this.procs.get(id);
    if (proc) {
      proc.kill("SIGINT");
      setTimeout(() => {
        if (this.procs.get(id) === proc) proc.kill("SIGTERM");
      }, CANCEL_GRACE_MS);
    } else {
      this.schedule();
    }
    return true;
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

  /** Quitting the app stops its jobs: a child left running would hold the GPU with no window to stop it. */
  shutdown() {
    clearInterval(this.timer);
    this.flush();
    for (const [id, proc] of this.procs) {
      proc.kill("SIGTERM");
      this.apply(id, { type: "cancel-requested", at: Date.now() }, false);
      this.apply(id, { type: "exited", code: null, signal: "SIGTERM", at: Date.now() }, false);
      const s = { ...this.jobs.get(id)!, note: "the app quit while it ran" };
      this.jobs.set(id, s);
      this.save(s);
    }
  }
}

/** The log file has no stream column, so a line read back is stdout unless it is an `error:` line. */
function readLog(path: string): LogLine[] {
  const text = readFileSync(path, "utf8");
  const lines = text.endsWith("\n") ? text.slice(0, -1).split("\n") : text ? text.split("\n") : [];
  return lines.map((t) => ({ stream: t.startsWith("error:") ? "err" : "out", text: t }));
}
