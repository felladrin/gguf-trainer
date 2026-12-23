// A job's state, as a reduction over what happened to it, and the rule for which
// queued jobs may start. Pure, so the queue's one-GPU-job rule is testable
// without spawning anything.

import {
  type CkptLine,
  isStopLine,
  parseCkptLine,
  parseStepLine,
  type StepLine,
} from "../../../src/train/progress.ts";
import type { ResolvedPath } from "./argv.ts";
import { flagValue } from "./runs.ts";

/** One line of a job's output, as the window shows it. */
export interface LogLine {
  stream: "out" | "err";
  text: string;
}

/** One turn sent by the desktop chat view; the CLI validates the full list. */
export interface ChatMessage {
  role: string;
  content: string;
}

/** Argv can be materialized after the run folder exists, for generated input files. */
export type JobArgv =
  | string[]
  | ((context: {
    id: string;
    cwd: string;
    workspace: string;
  }) => string[] | Promise<string[]>);

/**
 * `ended`: a run adopted from an earlier session (see `adopted`) whose process
 * is gone. The app was not its parent, so its exit code is unknown.
 */
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled" | "ended";

export interface JobState {
  id: string;
  command: string;
  /** The argv after the command name, with paths resolved: exactly what ran. */
  argv: string[];
  gpu: boolean;
  cwd: string;
  paths: ResolvedPath[];
  status: JobStatus;
  /** The CLI's exit code: 0 success, 1 usage error, 2 runtime failure. Null when it did not exit on its own. */
  exitCode: number | null;
  signal: string | null;
  queuedAt: number;
  startedAt: number | null;
  endedAt: number | null;
  cancelRequested: boolean;
  /**
   * What a cancel added after its first stop request, or null: "SIGINT" for the
   * CLI's exit-at-once request when the person asked to stop at once (a second
   * SIGINT, or `now` in the stop file), or SIGTERM and then SIGKILL when the
   * job never acknowledged the first. Optional, like every field below, because
   * runs saved before it existed lack it.
   */
  escalated?: "SIGINT" | "SIGTERM" | "SIGKILL" | null;
  /** The job printed the CLI's stop line: it is saving a checkpoint and will exit by itself. */
  stopAcknowledged?: boolean;
  /**
   * Started with a stop file (STOP_FILE_ENV), so a training run is stopped by
   * writing that file rather than by a signal. Absent on runs an older version
   * of the app started, which are still stopped with SIGINT.
   */
  stopFile?: boolean;
  /** The job's process, and its process group (null on Windows, which has none). */
  pid?: number | null;
  pgid?: number | null;
  /** Running when an earlier session of the app ended, and still running when this one started. */
  adopted?: boolean;
  firstStep: number | null;
  lastStep: StepLine | null;
  lastCkpt: CkptLine | null;
  /** Every `[ckpt @ N]` line, with the time it arrived: the log itself has no times. */
  checkpoints: { step: number; sizeMB: number; loss: number; at: number }[];
  /** Why a job ended the way it did, when the exit code does not say it. */
  note: string | null;
}

export type JobEvent =
  | { type: "started"; at: number; pid: number; pgid: number | null; stopFile?: boolean }
  | { type: "line"; text: string; at: number }
  | { type: "cancel-requested"; at: number }
  | { type: "cancel-escalated"; signal: "SIGINT" | "SIGTERM" | "SIGKILL"; at: number }
  | { type: "adopted"; note: string }
  | { type: "vanished"; note: string; at: number }
  | { type: "exited"; code: number | null; signal: string | null; at: number }
  | { type: "spawn-failed"; message: string; at: number }
  | { type: "interrupted"; note: string; at: number };

export function newJob(
  init: Pick<JobState, "id" | "command" | "argv" | "gpu" | "cwd" | "paths" | "queuedAt">,
): JobState {
  return {
    ...init,
    status: "queued",
    exitCode: null,
    signal: null,
    startedAt: null,
    endedAt: null,
    cancelRequested: false,
    escalated: null,
    stopAcknowledged: false,
    pid: null,
    pgid: null,
    adopted: false,
    firstStep: null,
    lastStep: null,
    lastCkpt: null,
    checkpoints: [],
    note: null,
  };
}

const ended = (s: Pick<JobState, "status">) =>
  s.status === "succeeded" || s.status === "failed" || s.status === "cancelled" ||
  s.status === "ended";

export function reduceJob(s: JobState, e: JobEvent): JobState {
  switch (e.type) {
    case "started":
      if (s.status !== "queued") return s;
      return {
        ...s,
        status: "running",
        startedAt: e.at,
        pid: e.pid,
        pgid: e.pgid,
        stopFile: e.stopFile === true,
      };
    case "line": {
      if (isStopLine(e.text)) return s.stopAcknowledged ? s : { ...s, stopAcknowledged: true };
      const step = parseStepLine(e.text);
      if (step) return { ...s, lastStep: step, firstStep: s.firstStep ?? step.step };
      const ckpt = parseCkptLine(e.text);
      if (ckpt) {
        const entry = { step: ckpt.step, sizeMB: ckpt.sizeMB, loss: ckpt.loss, at: e.at };
        const list = s.checkpoints ?? [];
        // A run writes one checkpoint line per step, so a step already listed
        // is the same line read again: a crash between saving meta.json and
        // appending to the run's record makes the next launch reread it.
        if (list.some((c) => c.step === ckpt.step)) return { ...s, lastCkpt: ckpt };
        return { ...s, lastCkpt: ckpt, checkpoints: [...list, entry] };
      }
      return s;
    }
    case "cancel-requested":
      if (ended(s)) return s;
      // A queued job never started, so there is nothing to wait for.
      if (s.status === "queued") {
        return { ...s, status: "cancelled", cancelRequested: true, endedAt: e.at };
      }
      return { ...s, cancelRequested: true };
    case "cancel-escalated":
      if (ended(s)) return s;
      return { ...s, escalated: e.signal };
    case "exited": {
      if (ended(s)) return s;
      const status = e.code === 0 ? "succeeded" : s.cancelRequested ? "cancelled" : "failed";
      return { ...s, status, exitCode: e.code, signal: e.signal, endedAt: e.at };
    }
    case "adopted":
      if (s.status !== "running") return s;
      // A cancel the earlier session started is not this session's to finish.
      return { ...s, adopted: true, note: e.note, cancelRequested: false, escalated: null };
    case "vanished":
      if (ended(s)) return s;
      return { ...s, status: "ended", endedAt: e.at, note: e.note };
    case "spawn-failed":
      if (ended(s)) return s;
      return { ...s, status: "failed", endedAt: e.at, note: e.message };
    case "interrupted":
      if (ended(s)) return s;
      return { ...s, status: "failed", endedAt: e.at, note: e.note };
  }
}

/**
 * The queued jobs that may start now, oldest first. Jobs that need no GPU start
 * at once. GPU jobs run one at a time, in the order they were queued: two
 * training runs on one adapter only slow each other down and can run it out of
 * memory.
 */
export function jobsToStart(jobs: JobState[]): string[] {
  const queued = jobs.filter((j) => j.status === "queued").sort((a, b) => a.queuedAt - b.queuedAt);
  const ids = queued.filter((j) => !j.gpu).map((j) => j.id);
  const gpuBusy = jobs.some((j) => j.gpu && j.status === "running");
  const nextGpu = queued.find((j) => j.gpu);
  if (!gpuBusy && nextGpu) ids.push(nextGpu.id);
  return ids;
}

/**
 * Whether a command answers a stop request (SIGINT, or its stop file) by saving
 * a checkpoint and printing the CLI's stop line. Every other command has
 * nothing to save and ends on SIGINT at once.
 */
export const savesOnStop = (command: string) => command === "pretrain" || command === "finetune";

/** A chat session (`generate --chat --session`): one job that answers a model's chat turns until it ends. */
export const isChatSession = (s: Pick<JobState, "command" | "argv">) =>
  s.command === "generate" && s.argv.includes("--session");

/**
 * Whether a stop request reached a job that is now saving a checkpoint and will
 * exit by itself, as its stop line in its output says. A run adopted from an
 * earlier session counts as acknowledged when it is a training run: the stop
 * line for a Stop pressed now can arrive only after the request, and until it
 * does the timed escalation must not start, because once its training loop
 * runs a training run always acknowledges a stop, and before that a stop ends
 * it at once with nothing to save.
 */
export function stopAcknowledged(s: JobState): boolean {
  return s.stopAcknowledged === true || (s.adopted === true && savesOnStop(s.command));
}

/**
 * Steps a cancel would throw away: those since the last checkpoint, or since
 * the first step this run printed when it has written none. Null before the
 * first step line, when the job has printed nothing to count.
 */
export function stepsAtRisk(s: JobState): number | null {
  if (!s.lastStep) return null;
  const base = s.lastCkpt?.step ?? s.firstStep ?? s.lastStep.step;
  return Math.max(0, s.lastStep.step - base);
}

/** How long a job must have run for its end to show a desktop notification. */
export const NOTIFY_AFTER_MS = 60_000;

/**
 * Whether a job's status change from `from` to `to.status` shows a desktop
 * notification: a running job that ends after running at least NOTIFY_AFTER_MS,
 * whatever the outcome. A queued job that is cancelled never ran, a short one
 * (a tiny eval) ends before anyone looks away, and the self-test is the app
 * driving itself.
 */
export function shouldNotify(
  from: JobStatus,
  to: Pick<JobState, "status" | "startedAt" | "endedAt" | "command" | "argv">,
  selftest: boolean,
): boolean {
  // A chat session ends on idle, on leaving the Chat page and when another GPU
  // job is queued: an end the page shows, never news.
  if (selftest || from !== "running" || !ended(to) || isChatSession(to)) return false;
  if (to.startedAt === null || to.endedAt === null) return false;
  return to.endedAt - to.startedAt >= NOTIFY_AFTER_MS;
}

/**
 * The notification for a job that ended: the outcome and the command, the file
 * name of its `--out`, and for a failure the failure-table row's meaning (the
 * row the run page shows) or else its last `error:` line. `lines` is the end of
 * its log.
 */
export function endNotice(
  s: JobState,
  meaning: string | null,
  lines: string[],
): { title: string; body: string } {
  const out = flagValue(s.argv, "out")?.split(/[\\/]/).pop();
  const lastError = lines.findLast((l) => l.startsWith("error:")) ?? null;
  const detail = s.status === "failed"
    ? meaning?.replaceAll("`", "") ?? lastError ?? s.note ??
      `It exited with code ${s.exitCode ?? "none"}.`
    : s.status === "ended"
    ? [
      "It started before the app last opened, so its outcome is unknown: see its files.",
      lastError,
    ].filter((l) => l !== null).join("\n")
    : null;
  return {
    title: `${s.command} ${s.status}`,
    body: [out, detail].filter((l) => l).join("\n"),
  };
}
