// The two progress lines `pretrain` and `finetune` print, and their parsers.
//
// The step line and the `[ckpt @ N]` line are a contract: agents.md tells a
// caller to follow a run by parsing them rather than polling the file. Keeping
// the formatter and the parser side by side, with a round-trip test, is what
// stops the printed text drifting away from what a parser expects.

import { fmtEta } from "../eta.ts";

/** Resident GPU bytes, as `WebGPUBackend.residentBytes()` reports them. */
export interface ResidentBytes {
  pool: number;
  state: number;
  total: number;
}

/** `"<total>MB gpu (pool <pool> + state <state>)"`, in decimal megabytes. */
export function formatMem(r: ResidentBytes): string {
  return `${(r.total / 1e6).toFixed(0)}MB gpu (pool ${(r.pool / 1e6).toFixed(0)} + state ${
    (r.state / 1e6).toFixed(0)
  })`;
}

/** What pretrain adds to its step line since #147; demo's line has none of it. */
export interface StepRunFields {
  /** rate x batch x seq-len (invariant 5). */
  tokPerSec: number;
  /** The aux group's pre-clip grad norm (AdamW's clip input), or null with the clip off. */
  gradNorm: number | null;
  mem: ResidentBytes;
}

export function formatStepLine(
  step: number,
  loss: number,
  rate: number,
  elapsedSec: number,
  etaSec: number,
  run?: StepRunFields,
): string {
  const line = `  step ${String(step).padStart(7)}  loss ${loss.toFixed(4)}  (${
    rate.toFixed(3)
  } st/s, ${(elapsedSec / 60).toFixed(1)}min, eta ${fmtEta(etaSec)})`;
  if (!run) return line;
  const norm = run.gradNorm === null ? "--" : String(Number(run.gradNorm.toPrecision(4)));
  return `${line}  (${run.tokPerSec.toFixed(0)} tok/s, aux grad norm ${norm}, ${
    (run.mem.total / 1e6).toFixed(0)
  }MB gpu)`;
}

export function formatCkptLine(c: {
  step: number;
  file: string;
  bytes: number;
  /** Sidecar bytes, or why there is none: --lora-rank and --grad-rank write no sidecar. */
  optBytes: number | "lora" | "grad-rank";
  loss: number;
  rate: number;
  etaSec: number;
  mem: ResidentBytes;
}): string {
  return `  [ckpt @ ${c.step}] ${c.file} ${(c.bytes / 1e6).toFixed(0)}MB ` +
    `${
      typeof c.optBytes === "string"
        ? `(no optstate: ${c.optBytes})`
        : `+ optstate ${(c.optBytes / 1e6).toFixed(0)}MB`
    }, ` +
    `loss ${c.loss.toFixed(3)}, ${c.rate.toFixed(3)} st/s, eta ${fmtEta(c.etaSec)}, ` +
    `mem ${formatMem(c.mem)}`;
}

/** A parsed step line. Values carry the printed precision, not the original. */
export interface StepLine {
  step: number;
  loss: number;
  rate: number;
  minutes: number;
  /** `d:hh:mm:ss`, or `--:--:--:--` before the rate is known. */
  eta: string;
  /** Absent on a line without the run fields (before #147, or from demo). */
  tokPerSec?: number;
  /** Null when the line printed `--`: the clip, which computes it, was off. */
  auxGradNorm?: number | null;
  /** Resident GPU bytes in decimal megabytes, as printed. */
  memMB?: number;
}

/** A parsed `[ckpt @ N]` line. Sizes are decimal megabytes, as printed. */
export interface CkptLine {
  step: number;
  file: string;
  sizeMB: number;
  /** Null for a --lora-rank or --grad-rank run. */
  optstateMB: number | null;
  loss: number;
  rate: number;
  eta: string;
  memMB: number;
  poolMB: number;
  stateMB: number;
}

// Number fields are `\S+` rather than digit classes so a NaN loss still parses:
// a diverged run is exactly when a caller most needs to read the line.
const STEP_RE = new RegExp(
  String.raw`^ {2}step +(\d+) {2}loss (\S+) {2}\((\S+) st/s, (\S+)min, eta (\S+)\)` +
    String.raw`(?: {2}\((\d+) tok/s, aux grad norm (\S+), (\d+)MB gpu\))?$`,
);
const CKPT_RE = new RegExp(
  String.raw`^ {2}\[ckpt @ (\d+)\] (.+) (\d+)MB ` +
    String.raw`(?:\(no optstate: (?:lora|grad-rank)\)|\+ optstate (\d+)MB), ` +
    String.raw`loss (\S+), (\S+) st/s, eta (\S+), mem (\d+)MB gpu \(pool (\d+) \+ state (\d+)\)$`,
);

/**
 * One progress line as a `--json` run writes it to stdout: the parsed fields
 * with a type tag, or null for any other line. Built on the parsers, so a
 * `--json` caller and the app's parse of the text read the same values.
 */
export function progressObject(
  line: string,
):
  | ({ type: "step" } & StepLine)
  | ({ type: "ckpt" } & CkptLine)
  | ({ type: "eval" } & EvalLine)
  | null {
  const s = parseStepLine(line);
  if (s) return { type: "step", ...s };
  const c = parseCkptLine(line);
  if (c) return { type: "ckpt", ...c };
  const e = parseEvalLine(line);
  return e ? { type: "eval", ...e } : null;
}

/** The step line's fields, or null when `line` is not one. */
export function parseStepLine(line: string): StepLine | null {
  const m = STEP_RE.exec(line);
  if (!m) return null;
  return {
    step: Number(m[1]),
    loss: Number(m[2]),
    rate: Number(m[3]),
    minutes: Number(m[4]),
    eta: m[5],
    ...(m[6] === undefined ? {} : {
      tokPerSec: Number(m[6]),
      auxGradNorm: m[7] === "--" ? null : Number(m[7]),
      memMB: Number(m[8]),
    }),
  };
}

/** The checkpoint line's fields, or null when `line` is not one. */
export function parseCkptLine(line: string): CkptLine | null {
  const m = CKPT_RE.exec(line);
  if (!m) return null;
  return {
    step: Number(m[1]),
    file: m[2],
    sizeMB: Number(m[3]),
    optstateMB: m[4] === undefined ? null : Number(m[4]),
    loss: Number(m[5]),
    rate: Number(m[6]),
    eta: m[7],
    memMB: Number(m[8]),
    poolMB: Number(m[9]),
    stateMB: Number(m[10]),
  };
}

/** A held-out score at a step: what `[eval @ N]` lines carry. */
export interface EvalLine {
  step: number;
  /** The score of the checkpoint a resumed run starts from, before step 1. */
  baseline: boolean;
  loss: number;
  windows: number;
  seqLen: number;
  /** `in-distribution tail 1.0%` or `held-out file`, as eval-loss prints it. */
  kind: string;
  seed: number;
  /** The scored file, as the run was given it. */
  file: string;
  /** The token file the windows come from. */
  data: string;
  /** The scored region is the last `holdout` fraction of `data`. */
  holdout: number;
  /** Tokens in that region: eval-loss's `--json` regionTokens for the same file and holdout. */
  regionTokens: number;
}

/**
 * `val loss 3.4567  ppl 31.73  (64 x 512 tok, in-distribution tail 1.0%, seed 1234)  base.gguf`:
 * eval-loss's result line, and the body of an `[eval @ N]` line.
 */
export function formatScore(
  e: Pick<EvalLine, "loss" | "windows" | "seqLen" | "kind" | "seed" | "file">,
): string {
  return `val loss ${e.loss.toFixed(4)}  ppl ${Math.exp(e.loss).toFixed(2)}  ` +
    `(${e.windows} x ${e.seqLen} tok, ${e.kind}, seed ${e.seed})  ${e.file}`;
}

/**
 * eval-loss's result line, tagged with the step and followed by what a reader
 * needs to group it with eval-loss results on the same windows: the token
 * file, the holdout and the region's token count.
 */
export function formatEvalLine(e: EvalLine): string {
  return `  [eval @ ${e.step}${e.baseline ? ", baseline" : ""}] ${formatScore(e)}  ` +
    `data ${e.data}, holdout ${e.holdout}, region ${e.regionTokens} tok`;
}

const EVAL_RE = new RegExp(
  String.raw`^ {2}\[eval @ (\d+)(, baseline)?\] val loss (\S+) {2}ppl \S+ {2}` +
    String.raw`\((\d+) x (\d+) tok, (.+), seed (\d+)\) {2}(.+) {2}` +
    String.raw`data (.+), holdout (\S+), region (\d+) tok$`,
);

/** The `[eval @ N]` line's fields, or null when `line` is not one. */
export function parseEvalLine(line: string): EvalLine | null {
  const m = EVAL_RE.exec(line);
  if (!m) return null;
  return {
    step: Number(m[1]),
    baseline: m[2] !== undefined,
    loss: Number(m[3]),
    windows: Number(m[4]),
    seqLen: Number(m[5]),
    kind: m[6],
    seed: Number(m[7]),
    file: m[8],
    data: m[9],
    holdout: Number(m[10]),
    regionTokens: Number(m[11]),
  };
}

/** One GRPO update's measurements, in the same line-oriented contract style. */
export interface GrpoLine {
  update: number;
  rewardMean: number;
  rewardStd: number;
  equalFraction: number;
  meanCompletionLength: number;
  gradNorm: number;
  parityMean: number;
  parityP95: number;
  seconds: number;
}

export function formatGrpoLine(c: GrpoLine): string {
  return `  grpo @ ${c.update}  reward ${c.rewardMean.toFixed(4)} std ${c.rewardStd.toFixed(4)} ` +
    `equal ${c.equalFraction.toFixed(3)} len ${c.meanCompletionLength.toFixed(1)} ` +
    `grad ${c.gradNorm.toFixed(4)} parity ${c.parityMean.toFixed(4)}/${c.parityP95.toFixed(4)}  ` +
    `${c.seconds.toFixed(1)}s`;
}

const GRPO_RE =
  /^ {2}grpo @ (\d+) {2}reward (\S+) std (\S+) equal (\S+) len (\S+) grad (\S+) parity (\S+)\/(\S+) {2}(\S+)s$/;

export function parseGrpoLine(line: string): GrpoLine | null {
  const m = GRPO_RE.exec(line);
  if (!m) return null;
  return {
    update: Number(m[1]),
    rewardMean: Number(m[2]),
    rewardStd: Number(m[3]),
    equalFraction: Number(m[4]),
    meanCompletionLength: Number(m[5]),
    gradNorm: Number(m[6]),
    parityMean: Number(m[7]),
    parityP95: Number(m[8]),
    seconds: Number(m[9]),
  };
}

/**
 * The first word of the line `pretrain` and `finetune` print when SIGINT asks
 * them to stop: the run is now saving a checkpoint and will exit by itself.
 * The desktop app reads it to tell a run that is saving from one that never
 * answered, and only escalates the cancel for the second kind.
 */
export const STOP_LINE = "Stop requested";

/**
 * The environment variable naming a training run's stop file: the stop request
 * that is not a signal, so it works on every OS. The file appearing is the first
 * request (finish the step, save, exit 2); the file holding `now` is the second
 * (exit at once). See pretrain's watchStopRequests.
 */
export const STOP_FILE_ENV = "GGUF_TRAINER_STOP_FILE";

export function isStopLine(line: string): boolean {
  return line.startsWith(`${STOP_LINE}:`);
}
