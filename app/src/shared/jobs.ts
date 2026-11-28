// A job's state, as a reduction over what happened to it, and the rule for which
// queued jobs may start. Pure, so the queue's one-GPU-job rule is testable
// without spawning anything.

import {
  type CkptLine,
  parseCkptLine,
  parseStepLine,
  type StepLine,
} from "../../../src/train/progress.ts";
import type { ResolvedPath } from "./argv.ts";

/** One line of a job's output, as the window shows it. */
export interface LogLine {
  stream: "out" | "err";
  text: string;
}

export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";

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
   * The signal a cancel had to fall back to when SIGINT did not end the job in
   * time, or null. Optional because runs saved before it existed lack it.
   */
  escalated?: "SIGTERM" | "SIGKILL" | null;
  firstStep: number | null;
  lastStep: StepLine | null;
  lastCkpt: CkptLine | null;
  /** Every `[ckpt @ N]` line, with the time it arrived: the log itself has no times. */
  checkpoints: { step: number; sizeMB: number; loss: number; at: number }[];
  /** Why a job ended the way it did, when the exit code does not say it. */
  note: string | null;
}

export type JobEvent =
  | { type: "started"; at: number }
  | { type: "line"; text: string; at: number }
  | { type: "cancel-requested"; at: number }
  | { type: "cancel-escalated"; signal: "SIGTERM" | "SIGKILL"; at: number }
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
    firstStep: null,
    lastStep: null,
    lastCkpt: null,
    checkpoints: [],
    note: null,
  };
}

const ended = (s: JobState) =>
  s.status === "succeeded" || s.status === "failed" || s.status === "cancelled";

export function reduceJob(s: JobState, e: JobEvent): JobState {
  switch (e.type) {
    case "started":
      if (s.status !== "queued") return s;
      return { ...s, status: "running", startedAt: e.at };
    case "line": {
      const step = parseStepLine(e.text);
      if (step) return { ...s, lastStep: step, firstStep: s.firstStep ?? step.step };
      const ckpt = parseCkptLine(e.text);
      if (ckpt) {
        const entry = { step: ckpt.step, sizeMB: ckpt.sizeMB, loss: ckpt.loss, at: e.at };
        return { ...s, lastCkpt: ckpt, checkpoints: [...(s.checkpoints ?? []), entry] };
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
 * Steps a cancel would throw away: those since the last checkpoint, or since
 * the first step this run printed when it has written none. Null before the
 * first step line, when the job has printed nothing to count.
 */
export function stepsAtRisk(s: JobState): number | null {
  if (!s.lastStep) return null;
  const base = s.lastCkpt?.step ?? s.firstStep ?? s.lastStep.step;
  return Math.max(0, s.lastStep.step - base);
}
