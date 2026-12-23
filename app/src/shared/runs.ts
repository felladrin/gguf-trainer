// What the run view derives from a stored run: the argv that resumes it, the
// form values that rebuild it, where its checkpoints are, and the loss curve.

import type { FormValues } from "./argv.ts";
import type { CliCommand } from "./schema.ts";
import {
  type EvalLine,
  parseCkptLine,
  parseEvalLine,
  parseStepLine,
  type StepLine,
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

/** What "Run again" re-queues: from the job's run manifest, or the app's saved argv.json. */
export type RunAgainPlan =
  | {
    ok: true;
    from: "manifest" | "argv.json";
    command: string;
    argv: string[];
    note: string | null;
  }
  | { ok: false; reason: string };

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
  newOut?: string | null,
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
    argv: newOut
      ? setFlag(
        setFlag(setFlag(argv, "resume", checkpointPath ?? out), "out", newOut),
        "start-step",
        String(ckptStep),
      )
      : setFlag(
        setFlag(argv, "resume", checkpointPath ?? out),
        "start-step",
        String(ckptStep),
      ),
  };
}

/** The branch file for a resume from `step`: the parent's stem plus `-from-<step>`, beside the parent. */
export function branchOut(out: string, step: number): string {
  return out.replace(/(\.gguf)?$/, `-from${step}.gguf`);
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
 * The run page's stats for a step line, as [label, value] pairs. The tokens/s,
 * grad norm and GPU memory fields exist only on lines pretrain wrote since
 * #147, so a run from before shows the first four alone.
 */
export function stepStats(step: StepLine, total: number | null): [string, string][] {
  const stats: [string, string][] = [
    ["step", total ? `${step.step} of ${total}` : String(step.step)],
    ["loss", step.loss.toFixed(4)],
    ["rate", `${step.rate.toFixed(3)} steps/s`],
    ["time left", step.eta],
  ];
  if (step.tokPerSec !== undefined) {
    stats.push(["tokens/s", step.tokPerSec.toLocaleString("en-US")]);
  }
  if (step.auxGradNorm !== undefined) {
    stats.push([
      "aux grad norm",
      step.auxGradNorm === null ? "not computed (clip off)" : String(step.auxGradNorm),
    ]);
  }
  if (step.memMB !== undefined) {
    stats.push(["GPU memory", `${step.memMB.toLocaleString("en-US")} MB`]);
  }
  return stats;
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
 * The default smoothing factor follows the run's length, about a tenth of it:
 * a fixed one either barely moves on a 30-step run or barely smooths a
 * 100k-step one.
 */
export function defaultSmoothing(points: number): number {
  return Math.min(0.3, Math.max(0.005, 10 / Math.max(1, points)));
}

/**
 * The chart's smoothing slider runs 0 to 100: 0 is off (the raw line only), and
 * each step up divides the factor by the same ratio, from about 1 (barely
 * smoothed) down to 0.001 (a 1000-point average), so the slider feels even.
 */
export function smoothingAlpha(position: number): number | null {
  return position <= 0 ? null : 10 ** (-3 * Math.min(100, position) / 100);
}

/** The slider position whose factor is nearest `alpha`. */
export function smoothingPosition(alpha: number): number {
  return Math.min(100, Math.max(1, Math.round((-100 * Math.log10(alpha)) / 3)));
}

/** Exponential moving average of the loss, the smoothed line drawn over the raw points. */
export function smooth(
  losses: number[],
  alpha = defaultSmoothing(losses.length),
): number[] {
  const out = new Array<number>(losses.length);
  let v = losses[0] ?? 0;
  for (let i = 0; i < losses.length; i++) {
    out[i] = v = i === 0 ? losses[0] : v + alpha * (losses[i] - v);
  }
  return out;
}

/** A loss on the chart's y axis: log10 on the log scale, where a loss at or below 0 has no place. */
export function lossAxisValue(loss: number, log: boolean): number {
  return !log ? loss : loss > 0 ? Math.log10(loss) : Number.NaN;
}

/** The least-squares line through the finite points, or null without two distinct x values. */
export function leastSquares(
  xs: number[],
  ys: number[],
): { slope: number; intercept: number } | null {
  let n = 0, sx = 0, sy = 0;
  for (let i = 0; i < xs.length; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) continue;
    n++;
    sx += xs[i];
    sy += ys[i];
  }
  if (n < 2) return null;
  // Centered sums: raw sums of squares lose every digit on token counts near 1e12.
  const mx = sx / n, my = sy / n;
  let sxx = 0, sxy = 0;
  for (let i = 0; i < xs.length; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) continue;
    sxx += (xs[i] - mx) ** 2;
    sxy += (xs[i] - mx) * (ys[i] - my);
  }
  if (sxx === 0) return null;
  const slope = sxy / sxx;
  return { slope, intercept: my - slope * mx };
}

/** What the CLI's startup `Run:` line states, with every default already resolved. */
export interface RunShape {
  steps: number;
  batch: number;
  seqLen: number;
  /** The whole run's epochs, as printed (one decimal). */
  epochs: number;
}

/** Parses `Run: <steps> x <batch> x <seq-len> = ...M tokens (<epochs> epochs of ...` (src/commands/pretrain.ts). */
export function parseRunLine(text: string): RunShape | null {
  const m = /^Run: (\d+) x (\d+) x (\d+) = \S+ tokens \(([\d.]+) epochs of /.exec(text);
  return m ? { steps: +m[1], batch: +m[2], seqLen: +m[3], epochs: +m[4] } : null;
}

/**
 * Where the WSD phases change, as pretrain builds its schedule from --steps
 * (src/commands/pretrain.ts): warmup is 10% of the steps and cooldown 20%
 * (agents.md, invariant 6), so the markers sit at 10% and 80%.
 */
export function wsdPhases(steps: number): { warmupEnd: number; cooldownStart: number } {
  const warmupEnd = Math.max(1, Math.round(steps * 0.1));
  // The stable length uses the unclamped warmup, as pretrain does: under 5
  // steps the cooldown then starts past the run's end, and none is drawn.
  const stable = Math.max(0, steps - Math.round(steps * 0.1) - Math.round(steps * 0.2));
  return { warmupEnd, cooldownStart: warmupEnd + stable };
}

export interface TimeAnchor {
  step: number;
  at: number;
}

/**
 * The step/time pairs a run's wall clock is read from: its start at
 * --start-step, each checkpoint's arrival, and its last step at the end. Step
 * lines carry no time, and a running run's last step in the job state lags the
 * log, so while it runs the clock ends at its last checkpoint.
 */
export function timeAnchors(
  job: {
    argv: string[];
    startedAt: number | null;
    endedAt: number | null;
    lastStep: { step: number } | null;
    checkpoints: { step: number; at: number }[];
  },
): TimeAnchor[] {
  const out: TimeAnchor[] = [];
  if (job.startedAt !== null) {
    out.push({ step: Number(flagValue(job.argv, "start-step") ?? 0), at: job.startedAt });
  }
  for (const c of job.checkpoints) out.push({ step: c.step, at: c.at });
  if (job.lastStep && job.endedAt !== null) out.push({ step: job.lastStep.step, at: job.endedAt });
  return out;
}

/**
 * Seconds since the first anchor at each step: linear between anchors, and at
 * the last segment's rate past the last one. Null without two anchors at
 * different steps.
 */
export function stepTimes(anchors: TimeAnchor[]): ((step: number) => number) | null {
  const a: TimeAnchor[] = [];
  for (const p of [...anchors].sort((x, y) => x.step - y.step)) {
    const prev = a.at(-1);
    if (prev && p.step === prev.step) continue;
    // A clock that went back would fold the axis over itself.
    a.push(prev && p.at < prev.at ? { step: p.step, at: prev.at } : p);
  }
  if (a.length < 2) return null;
  const t0 = a[0].at;
  return (step) => {
    let i = 1;
    while (i < a.length - 1 && a[i].step < step) i++;
    const lo = a[i - 1], hi = a[i];
    const t = step <= a[0].step
      ? a[0].at
      : lo.at + ((step - lo.step) / (hi.step - lo.step)) * (hi.at - lo.at);
    return (t - t0) / 1000;
  };
}

export type ChartX = "steps" | "tokens" | "epochs" | "time";

/** Step to the chosen x unit, or the reason the unit is not available for this run. */
export function xAxis(
  unit: ChartX,
  run: RunShape | null,
  anchors: TimeAnchor[],
): ((step: number) => number) | string {
  if (unit === "steps") return (step) => step;
  if (unit === "time") {
    return stepTimes(anchors) ??
      "Wall clock needs two known times: the start and a checkpoint or the end.";
  }
  if (!run) return "Tokens and epochs come from the run's Run line, which is not in its log yet.";
  if (unit === "tokens") return (step) => step * run.batch * run.seqLen;
  if (!(run.epochs > 0)) return "This run is under a twentieth of an epoch, too little to plot.";
  return (step) => (step * run.epochs) / run.steps;
}

/** A tick or readout label for an x value in the chosen unit. */
export function xLabel(unit: ChartX, v: number): string {
  const short = (n: number) => String(Number(n.toPrecision(3)));
  if (unit === "steps") return v >= 1e4 ? `${short(v / 1e3)}k` : String(Math.round(v));
  if (unit === "epochs") return short(v);
  if (unit === "tokens") {
    if (v >= 1e9) return `${short(v / 1e9)}B`;
    if (v >= 1e6) return `${short(v / 1e6)}M`;
    if (v >= 1e3) return `${short(v / 1e3)}K`;
    return String(Math.round(v));
  }
  const sec = Math.round(v);
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  if (h > 0) return m > 0 ? `${h}h ${m}m` : `${h}h`;
  if (m > 0) return s > 0 ? `${m}m ${s}s` : `${m}m`;
  return `${s}s`;
}

/** The parts of the run page a link can open it at, in page order. */
export type RunSection = "overview" | "loss" | "checkpoints" | "battery" | "log";

export const RUN_SECTION_LABELS: Record<RunSection, string> = {
  overview: "Overview",
  loss: "Loss",
  checkpoints: "Checkpoints",
  battery: "Side by side",
  log: "Log",
};

/**
 * The sections a run has, for the page's section bar: Loss once it printed a
 * step line, Checkpoints once it wrote one, Side by side for a battery that
 * reads as a table. Overview and Log every run has.
 */
export function runSections(has: { loss: boolean; checkpoints: boolean; battery: boolean }) {
  return (Object.keys(RUN_SECTION_LABELS) as RunSection[]).filter((s) =>
    s === "overview" || s === "log" || has[s]
  );
}

/** Where a guide's "Open the run" lands: a failed step at its log, with the failure box. */
export const guideRunSection = (status: string): RunSection | undefined =>
  status === "failed" ? "log" : undefined;
