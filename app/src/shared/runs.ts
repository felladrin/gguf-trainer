// What the run view derives from a stored run: the argv that resumes it, the
// form values that rebuild it, where its checkpoints are, and the loss curve.

import type { FormValues } from "./argv.ts";
import type { CliCommand } from "./schema.ts";
import {
  type EvalLine,
  parseCkptLine,
  parseEvalLine,
  parseStepLine,
} from "../../../src/train/progress.ts";

/** The value after `--name` in an argv, or null when the flag is absent. */
export function flagValue(argv: string[], name: string): string | null {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < argv.length ? argv[i + 1] : null;
}

/** `argv` with `--name value` set: an existing occurrence is replaced in place, never repeated. */
export function setFlag(argv: string[], name: string, value: string): string[] {
  const out: string[] = [];
  let set = false;
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === `--${name}`) {
      if (!set) out.push(argv[i], value);
      set = true;
      i++;
      continue;
    }
    out.push(argv[i]);
  }
  return set ? out : [...out, `--${name}`, value];
}

export type ResumePlan = { ok: true; argv: string[] } | { ok: false; reason: string };

/**
 * The argv that continues a training run from one of its checkpoints: by
 * default the last, in the run's own `--out`, which every checkpoint
 * overwrites; or `checkpointPath`, a kept or hand-copied file at `ckptStep`.
 * `--start-step` moves to that step. `--steps` stays as it was: the LR schedule
 * is derived from it (agents.md, invariant 6), so changing it would reshape the
 * schedule mid-run. Whether the file really is that step of this run is the
 * CLI's run-record check, not the app's.
 */
export function resumeArgv(
  command: string,
  argv: string[],
  ckptStep: number | null,
  checkpointPath?: string,
): ResumePlan {
  if (command !== "pretrain" && command !== "finetune") {
    return {
      ok: false,
      reason: `${command} does not write checkpoints, so there is nothing to resume.`,
    };
  }
  const out = flagValue(argv, "out");
  if (!out) {
    return {
      ok: false,
      reason: "This run has no --out, so there is no checkpoint file to resume from.",
    };
  }
  if (ckptStep === null) {
    // A run that was itself a resume and stopped before its own first
    // checkpoint left its parent's checkpoint in place, and its argv already
    // names that file and step, so the same argv resumes it.
    if (flagValue(argv, "resume") !== null && flagValue(argv, "start-step") !== null) {
      return { ok: true, argv };
    }
    return {
      ok: false,
      reason:
        "This run stopped before its first checkpoint, so there is nothing to resume from yet.",
    };
  }
  return {
    ok: true,
    argv: setFlag(
      setFlag(argv, "resume", checkpointPath ?? out),
      "start-step",
      String(ckptStep),
    ),
  };
}

/**
 * Form values that rebuild a stored argv, for "Edit and run". The inverse of
 * buildArgv for every argv buildArgv can produce, plus the chat box's inline
 * `--prompt=<text>`. A flag the command does not have is an error, not a
 * silently dropped value.
 */
export function argvToValues(command: CliCommand, argv: string[]): FormValues {
  const byName = new Map(command.flags.map((f) => [f.name, f]));
  const values: FormValues = {};
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (!token.startsWith("--")) throw new Error(`unexpected argument "${token}" in a stored argv`);
    // `--name=value` (the chat box stores its prompt inline): the value is
    // everything after the first "=", which may itself contain "=".
    const eq = token.indexOf("=");
    const name = eq < 0 ? token.slice(2) : token.slice(2, eq);
    const inline = eq < 0 ? undefined : token.slice(eq + 1);
    const flag = byName.get(name);
    const negated = name.startsWith("no-") ? byName.get(name.slice(3)) : undefined;
    if (inline !== undefined && (flag ?? negated)?.type === "boolean") {
      throw new Error(`--${name} takes no inline value in a stored argv, got "${token}"`);
    }
    if (flag?.type === "boolean") {
      values[name] = true;
      continue;
    }
    if (negated?.type === "boolean") {
      values[negated.name] = false;
      continue;
    }
    if (!flag) throw new Error(`${command.name} has no flag --${name}`);
    if (inline !== undefined) {
      values[name] = inline;
      continue;
    }
    if (i + 1 >= argv.length) throw new Error(`--${name} has no value in the stored argv`);
    values[name] = argv[++i];
  }
  return values;
}

/** Where `pretrain --keep-checkpoints` writes step N. Mirrors stepCheckpointPath in src/commands/pretrain.ts. */
export function stepCheckpointPath(out: string, step: number): string {
  return out.replace(/(\.gguf)?$/, `-step${step}.gguf`);
}

/** The one optimizer sidecar the CLI writes, beside `--out` (agents.md, invariant 3). */
export function optimizerSidecarPath(out: string): string {
  return `${out}.optstate`;
}

export interface Checkpoint {
  step: number;
  /** The file holding this checkpoint now: its own file with --keep-checkpoints, else --out, which later checkpoints overwrite. */
  path: string;
  /** False when a later checkpoint has since overwritten the same file. */
  current: boolean;
  /**
   * The run's final export, written to --out at --steps after training: there
   * are no steps left to resume from it.
   */
  final?: boolean;
  /** The file exists on disk now. */
  exists: boolean;
  sizeMB: number;
  /** Loss from the log, or null when the file was found on disk but not in this run's log. */
  loss: number | null;
}

export interface CheckpointPrune {
  /** The highest-step existing row, or null when there is nothing to prune. */
  latest: Checkpoint | null;
  /** The rows to delete. Empty when pruning is refused. */
  doomed: Checkpoint[];
  /** Why no prune action is offered, when Resume requires canonical output. */
  reason?: string;
}

/**
 * Select the highest-step existing checkpoint for "Delete all but the latest".
 * Canonical output is preferred only when it is newest. If it is older, refuse:
 * Resume and Open the model point there, and deleting the newer copy would be unsafe.
 */
export function checkpointPrune(
  checkpoints: (Checkpoint & { at?: number | null })[],
  out: string | null,
): CheckpointPrune {
  const existing = checkpoints.filter((c) => c.exists);
  if (existing.length <= 1) return { latest: null, doomed: [] };
  const canonical = out === null ? undefined : existing.find((c) => c.path === out);
  const latest = existing.reduce((a, b) => {
    if (a.step !== b.step) return a.step > b.step ? a : b;
    if (a.path === out) return a;
    if (b.path === out) return b;
    return a;
  });
  if (canonical && canonical.step < latest.step) {
    return {
      latest,
      doomed: [],
      reason:
        `"Delete all but the latest" is not offered: ${latest.path} (step ${latest.step}) is newer than ${out} (step ${canonical.step}), which Resume and Open the model use. Delete the files you no longer need one by one.`,
    };
  }
  return {
    latest,
    doomed: existing.filter((c) => c.path !== latest.path && c.path !== out),
  };
}

/** Every checkpoint a training run's log reports, oldest first. */
export function checkpointsFromLog(argv: string[], lines: string[]): Checkpoint[] {
  const out = flagValue(argv, "out");
  if (!out) return [];
  const keep = argv.includes("--keep-checkpoints");
  const found = lines.map(parseCkptLine).filter((c) => c !== null);
  return found.map((c, i) => ({
    step: c.step,
    path: keep ? stepCheckpointPath(out, c.step) : out,
    current: keep || i === found.length - 1,
    exists: keep || i === found.length - 1,
    sizeMB: c.sizeMB,
    loss: c.loss,
  }));
}

export interface DiskCheckpointFile {
  path: string;
  sizeMB: number;
  /** Parsed from the file name, or null when the name gives no step. */
  step: number | null;
}

/** Parse the step number from a checkpoint file named like `<out>-stepN.gguf`. */
export function stepFromCheckpointPath(out: string, path: string): number | null {
  // The inverse of stepCheckpointPath: only a trailing `.gguf` is substituted,
  // so --out model.gguf.bak keeps its `.bak` in the prefix.
  const prefix = `${out.replace(/\.gguf$/, "")}-step`;
  if (!path.startsWith(prefix) || !path.endsWith(".gguf")) return null;
  const mid = path.slice(prefix.length, -".gguf".length);
  if (!/^[0-9]+$/.test(mid)) return null;
  return Number(mid);
}

/**
 * Checkpoint rows derived from files on disk, merged with loss/time metadata from the log.
 * Kept and hand-copied files appear when they follow the run's checkpoint naming. The
 * canonical `--out` file is included when it exists.
 */
export function checkpointsFromFiles(
  argv: string[],
  lines: string[],
  files: DiskCheckpointFile[],
): Checkpoint[] {
  const out = flagValue(argv, "out");
  if (!out) return [];
  const logged = lines
    .map(parseCkptLine)
    .filter((c): c is NonNullable<typeof c> => c !== null);
  const byStep = new Map<number, { loss: number; sizeMB: number }>();
  for (const c of logged) byStep.set(c.step, { loss: c.loss, sizeMB: c.sizeMB });
  const lastLogged = logged.at(-1)?.step ?? null;
  const keep = argv.includes("--keep-checkpoints");
  // After training, the CLI writes its final export to --out at --steps and
  // says so: --out then holds that step, not the last checkpoint's.
  const finalStep =
    lines.some((l) =>
        l.startsWith(`Wrote ${out} (`) && l.endsWith("Next stage resumes with --resume.")
      )
      ? runSteps(argv, lines)
      : null;
  const outStep = finalStep ?? lastLogged;

  // One row per step: a keep run writes both `<out>` and `<out>-stepN.gguf`
  // for its last save, but that is one checkpoint, not two.
  const rows = new Map<number, Checkpoint>();
  const add = (row: Checkpoint) => {
    const prev = rows.get(row.step);
    if (!prev) {
      rows.set(row.step, row);
      return;
    }
    const canonicalLatest = (c: Checkpoint) => c.path === out && c.step === outStep;
    if (canonicalLatest(row) && !canonicalLatest(prev)) {
      rows.set(row.step, row);
    } else if (!canonicalLatest(prev) && prev.loss === null && row.loss !== null) {
      rows.set(row.step, row);
    } else if (!canonicalLatest(prev) && !prev.exists && row.exists) {
      rows.set(row.step, row);
    }
  };

  for (const f of files) {
    const step = f.step ?? (f.path === out ? outStep : null);
    if (step === null) continue;
    const meta = byStep.get(step);
    add({
      step,
      path: f.path,
      current: keep ? true : step === outStep,
      ...(f.path === out && finalStep !== null ? { final: true } : {}),
      exists: true,
      sizeMB: f.sizeMB,
      loss: meta?.loss ?? null,
    });
  }

  // A log entry whose file is gone: show it only when no file exists for that
  // step (so the "overwritten by a later one" note is truthful).
  for (const c of logged) {
    const path = keep ? stepCheckpointPath(out, c.step) : out;
    if (rows.has(c.step)) continue;
    const isLatest = c.step === outStep;
    add({
      step: c.step,
      path,
      current: keep || isLatest,
      exists: false,
      sizeMB: c.sizeMB,
      loss: c.loss,
    });
  }

  return [...rows.values()].sort((a, b) => a.step - b.step);
}

/**
 * Whether the run page's checkpoint rows need a refetch after a job update: a
 * checkpoint line arrived, or the run just ended. A succeeded run's final
 * export rewrites --out with no checkpoint line, so the count alone misses it.
 */
export function checkpointRowsStale(
  rowsShown: number,
  before: { status: string },
  after: { status: string; checkpoints: unknown[] },
): boolean {
  const ended = after.status !== "queued" && after.status !== "running";
  return after.checkpoints.length !== rowsShown || (ended && before.status !== after.status);
}

/** The run's --steps: the flag, else the CLI's `Run: <steps> x ...` line, which has the default. */
function runSteps(argv: string[], lines: string[]): number | null {
  const flag = flagValue(argv, "steps");
  if (flag !== null) return Number(flag);
  for (const l of lines) {
    const m = /^Run: (\d+) x /.exec(l);
    if (m) return Number(m[1]);
  }
  return null;
}

/** The loss curve, as parallel arrays: all points, kept for the hover readout and redraws. */
export interface Series {
  steps: number[];
  losses: number[];
}

export function seriesFromLines(lines: string[], into: Series = { steps: [], losses: [] }): Series {
  for (const line of lines) {
    const s = parseStepLine(line);
    if (s && Number.isFinite(s.loss)) {
      into.steps.push(s.step);
      into.losses.push(s.loss);
    }
  }
  return into;
}

/** The held-out scores (`[eval @ N]` lines) of one eval set, by step. */
export interface HeldOutSeries extends Series {
  /** The eval set every point shares, or null before the first. */
  set: string | null;
}

/**
 * `series` with one more held-out score. Points share a line only when they
 * measure the same thing (data, holdout, windows, seqLen and seed); a score of
 * another set starts the line over, so the latest set is the one drawn.
 */
export function addHeldOut(series: HeldOutSeries, e: EvalLine): HeldOutSeries {
  const set = JSON.stringify([e.data, e.holdout, e.windows, e.seqLen, e.seed]);
  if (set !== series.set) return { set, steps: [e.step], losses: [e.loss] };
  series.steps.push(e.step);
  series.losses.push(e.loss);
  return series;
}

export function heldOutFromLines(lines: string[]): HeldOutSeries {
  let series: HeldOutSeries = { set: null, steps: [], losses: [] };
  for (const line of lines) {
    const e = parseEvalLine(line);
    if (e) series = addHeldOut(series, e);
  }
  return series;
}

/**
 * At most `buckets` points to draw, from the indices `[from, to)`: the first,
 * lowest and highest loss of each bucket, in step order. A spike or a dip
 * survives decimation, so the drawn curve never hides a divergence, and the
 * drawing cost is bounded by the canvas width, not by the run's length.
 */
export function decimate(s: Series, from: number, to: number, buckets: number): number[] {
  const n = to - from;
  if (n <= buckets * 3) return Array.from({ length: Math.max(0, n) }, (_, i) => from + i);
  const picked: number[] = [];
  for (let b = 0; b < buckets; b++) {
    const lo = from + Math.floor((b * n) / buckets);
    const hi = from + Math.floor(((b + 1) * n) / buckets);
    if (hi <= lo) continue;
    let min = lo, max = lo;
    for (let i = lo + 1; i < hi; i++) {
      if (s.losses[i] < s.losses[min]) min = i;
      if (s.losses[i] > s.losses[max]) max = i;
    }
    for (const i of [...new Set([lo, min, max])].sort((a, b) => a - b)) picked.push(i);
  }
  return picked;
}

/**
 * Exponential moving average of the loss, the smoothed line drawn over the raw
 * points. The factor follows the run's length, about a tenth of it: a fixed one
 * either barely moves on a 30-step run or barely smooths a 100k-step one.
 */
export function smooth(
  losses: number[],
  alpha = Math.min(0.3, Math.max(0.005, 10 / Math.max(1, losses.length))),
): number[] {
  const out = new Array<number>(losses.length);
  let v = losses[0] ?? 0;
  for (let i = 0; i < losses.length; i++) {
    out[i] = v = i === 0 ? losses[0] : v + alpha * (losses[i] - v);
  }
  return out;
}
