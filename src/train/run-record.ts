// The schedule a training run writes into every checkpoint, and the verdict a
// later resume gets from it.
//
// Every key lives under gguf_trainer.run.*, away from the general.*,
// tokenizer.* and <arch>.* namespace that is the contract with llama.cpp.
// Checkpoints written before these keys existed (and downloaded models) carry
// no record: they resume as a new run, with one line saying the schedule cannot
// be checked.
//
// Pure apart from GGUF metadata maps and a writer handed in by the caller, so
// the whole decision table (agents.md, invariant 6) is testable without a GPU.

import type { GGUFInfo, GGUFWriter } from "../gguf/gguf.ts";

export type RunMode = "pretrain" | "finetune";

export const RUN_KEYS = {
  mode: "gguf_trainer.run.mode",
  step: "gguf_trainer.run.step",
  steps: "gguf_trainer.run.steps",
  lr: "gguf_trainer.run.lr",
  auxLr: "gguf_trainer.run.aux_lr",
  batch: "gguf_trainer.run.batch",
  seqLen: "gguf_trainer.run.seq_len",
  loraRank: "gguf_trainer.run.lora_rank",
  data: "gguf_trainer.run.data",
  dataBytes: "gguf_trainer.run.data_bytes",
  tokenizer: "gguf_trainer.run.tokenizer",
  holdout: "gguf_trainer.run.holdout",
} as const;

export interface RunRecord {
  mode: RunMode;
  /**
   * A checkpoint's own step N, the `[ckpt @ N]` it was written after (so the weights
   * hold N + 1 steps), or `steps` in a finished run's final export. See runFinished.
   */
  step: number;
  steps: number;
  lr: number;
  auxLr: number;
  batch: number;
  seqLen: number;
  loraRank: number;
  data: string;
  dataBytes: number;
  tokenizer: string;
  /**
   * Percent of the raw corpus `--holdout` kept out of training, 0 for none. The
   * held-out tail is the last P percent, so a continuation on another split
   * would hold out tokens the run already trained on, or train on ones it held
   * out; `--data` and its size cannot show that, since the raw files are the same.
   */
  holdout: number;
}

export type RunRecordRead =
  | { kind: "absent" }
  | { kind: "record"; record: RunRecord }
  | { kind: "invalid"; message: string };

function u32(value: unknown): number | undefined {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 &&
      value <= 0xffffffff
    ? value
    : undefined;
}

function f32(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function integer(value: unknown): number | undefined {
  return typeof value === "number" && Number.isInteger(value) && value >= 0 &&
      value <= Number.MAX_SAFE_INTEGER
    ? value
    : undefined;
}

/** Read the run record from parsed GGUF metadata: absent, complete, or invalid. */
export function readRunRecord(g: Pick<GGUFInfo, "metadata">): RunRecordRead {
  const m = g.metadata;
  const present = [...m.keys()].some((k) => k.startsWith("gguf_trainer.run."));
  if (!present) return { kind: "absent" };
  const bad = (key: string, why: string): RunRecordRead => ({
    kind: "invalid",
    message: `GGUF run record is invalid: ${key} ${why}`,
  });
  const mode = m.get(RUN_KEYS.mode);
  if (mode !== "pretrain" && mode !== "finetune") {
    return bad(RUN_KEYS.mode, "must be the string pretrain or finetune");
  }
  const fields: [string, string, number | undefined][] = [
    [RUN_KEYS.step, "step", u32(m.get(RUN_KEYS.step))],
    [RUN_KEYS.steps, "steps", u32(m.get(RUN_KEYS.steps))],
    [RUN_KEYS.lr, "lr", f32(m.get(RUN_KEYS.lr))],
    [RUN_KEYS.auxLr, "aux_lr", f32(m.get(RUN_KEYS.auxLr))],
    [RUN_KEYS.batch, "batch", u32(m.get(RUN_KEYS.batch))],
    [RUN_KEYS.seqLen, "seq_len", u32(m.get(RUN_KEYS.seqLen))],
    [RUN_KEYS.loraRank, "lora_rank", u32(m.get(RUN_KEYS.loraRank))],
  ];
  for (const [key, label, value] of fields) {
    if (value === undefined) {
      return bad(
        key,
        key === RUN_KEYS.lr || key === RUN_KEYS.auxLr
          ? "must be a finite f32"
          : `must be a u32 (${label})`,
      );
    }
  }
  const data = m.get(RUN_KEYS.data);
  if (typeof data !== "string") return bad(RUN_KEYS.data, "must be a string");
  const dataBytes = integer(m.get(RUN_KEYS.dataBytes));
  if (dataBytes === undefined) return bad(RUN_KEYS.dataBytes, "must be a u64");
  const tokenizer = m.get(RUN_KEYS.tokenizer);
  if (typeof tokenizer !== "string") return bad(RUN_KEYS.tokenizer, "must be a string");
  // Absent in records written before --holdout existed, which held nothing out.
  const holdout = m.has(RUN_KEYS.holdout) ? f32(m.get(RUN_KEYS.holdout)) : 0;
  if (holdout === undefined) return bad(RUN_KEYS.holdout, "must be a finite f32");
  const record: RunRecord = {
    mode,
    step: fields[0][2]!,
    steps: fields[1][2]!,
    lr: fields[2][2]!,
    auxLr: fields[3][2]!,
    batch: fields[4][2]!,
    seqLen: fields[5][2]!,
    loraRank: fields[6][2]!,
    data,
    dataBytes,
    tokenizer,
    holdout,
  };
  return { kind: "record", record };
}

/** Write every run-record key, in the table order of #132. */
export function writeRunRecord(w: GGUFWriter, r: RunRecord): void {
  w.meta_string(RUN_KEYS.mode, r.mode);
  w.meta_u32(RUN_KEYS.step, r.step);
  w.meta_u32(RUN_KEYS.steps, r.steps);
  w.meta_f32(RUN_KEYS.lr, r.lr);
  w.meta_f32(RUN_KEYS.auxLr, r.auxLr);
  w.meta_u32(RUN_KEYS.batch, r.batch);
  w.meta_u32(RUN_KEYS.seqLen, r.seqLen);
  w.meta_u32(RUN_KEYS.loraRank, r.loraRank);
  w.meta_string(RUN_KEYS.data, r.data);
  w.meta_u64(RUN_KEYS.dataBytes, r.dataBytes);
  w.meta_string(RUN_KEYS.tokenizer, r.tokenizer);
  w.meta_f32(RUN_KEYS.holdout, r.holdout);
}

/**
 * Shortest decimal that reads back to the same f32. A flag value is f64 and the
 * GGUF stores f32, so `--lr 0.01` reads back as 0.009999999776482582; printing
 * that raw would send the user back with a value nobody types.
 */
export function formatF32(v: number): string {
  if (!Number.isFinite(v)) return String(v);
  for (let p = 1; p <= 9; p++) {
    const n = Number(v.toPrecision(p));
    if (Math.fround(n) === Math.fround(v)) return String(n);
  }
  return String(v);
}

/**
 * Whether the weights hold every step of the recorded schedule: the final export
 * records `steps`, and a checkpoint written after the last step records `steps - 1`.
 * Neither leaves a step to continue, so both start a new run, as case 4 says.
 */
export function runFinished(r: RunRecord): boolean {
  return r.step + 1 >= r.steps;
}

/** The flags that continue a recorded run exactly (case 3 and inspect). */
export function continuationFlags(r: RunRecord): string {
  return [
    `--steps ${r.steps}`,
    `--start-step ${r.step}`,
    `--lr ${formatF32(r.lr)}`,
    `--aux-lr ${formatF32(r.auxLr)}`,
    `--batch ${r.batch}`,
    `--seq-len ${r.seqLen}`,
    `--lora-rank ${r.loraRank}`,
    ...(r.holdout > 0 ? [`--holdout ${formatF32(r.holdout)}`] : []),
  ].join(" ");
}

function scheduleText(r: RunRecord): string {
  return `steps ${r.steps}, lr ${formatF32(r.lr)}, aux-lr ${formatF32(r.auxLr)}, ` +
    `batch ${r.batch}, seq-len ${r.seqLen}, lora-rank ${r.loraRank}`;
}

export interface VerdictInput {
  file: string;
  mode: RunMode;
  record: RunRecord | null;
  startStepGiven: boolean;
  startStep: number;
  steps: number;
  lr: number;
  auxLr: number;
  /** The run's --holdout on raw text; undefined when the input cannot be split (.tokens, finetune). */
  holdout?: number;
}

export type RunVerdict =
  | { kind: "new"; record: RunRecord | null; lines: string[] }
  | { kind: "continue"; record: RunRecord; lines: string[] }
  | { kind: "refuse"; record: RunRecord | null; message: string };

/**
 * Cases 1 to 4 of #132, and the start of case 6 through the returned kind.
 * `refuse` is a UsageError (exit 1); `new` starts a fresh schedule on these
 * weights; `continue` resumes the recorded schedule.
 */
export function decideRunVerdict(input: VerdictInput): RunVerdict {
  const { file, record, startStepGiven, startStep, steps, lr, auxLr } = input;
  // Case 1: no keys at all (older file or downloaded model). Every quick-start
  // run on a published base prints this, so it says the case is expected and
  // what the run does instead (#249): a positive --start-step is taken as given.
  if (record === null) {
    const instead = startStepGiven && startStep > 0
      ? `continues from --start-step ${startStep} without checking the schedule`
      : "starts a new schedule";
    return {
      kind: "new",
      record: null,
      lines: [
        `Run record: ${file} has none, as expected for a downloaded model or an older file, ` +
        `so this run ${instead}`,
      ],
    };
  }
  // A mode change is only legitimate when this is explicitly a new run. An
  // unfinished checkpoint must not continue under the other mode's optimizer
  // policy, and case 4 still allows --start-step 0 or a finished run to start
  // a new mode. A mode-changing new run starts cold; same-mode runs keep their
  // existing cold/warm defaults.
  const startsNewRun = (startStepGiven && startStep === 0) ||
    (!startStepGiven && runFinished(record));
  if (record.mode !== input.mode && !startsNewRun) {
    return {
      kind: "refuse",
      record,
      message: `--resume mode mismatch (checkpoint ${record.mode} vs current ${input.mode}); ` +
        `a ${record.mode} checkpoint cannot continue as a ${input.mode} run`,
    };
  }
  // Case 2: an explicit positive --start-step is a continuation; refuse a
  // schedule that differs before any compute, and a run with no step left.
  if (startStepGiven && startStep > 0) {
    if (runFinished(record)) {
      return {
        kind: "refuse",
        record,
        message: `--resume ${file} holds all ${record.steps} steps of its schedule, so there is ` +
          `nothing to continue. Pass --start-step 0 to start a new schedule from these weights.`,
      };
    }
    const mismatches: string[] = [];
    if (startStep !== record.step) {
      mismatches.push(`start-step: given ${startStep} vs checkpoint ${record.step}`);
    }
    if (steps !== record.steps) {
      mismatches.push(`steps: given ${steps} vs checkpoint ${record.steps}`);
    }
    if (Math.fround(lr) !== Math.fround(record.lr)) {
      mismatches.push(
        `lr: given ${formatF32(Math.fround(lr))} vs checkpoint ${formatF32(record.lr)}`,
      );
    }
    if (Math.fround(auxLr) !== Math.fround(record.auxLr)) {
      mismatches.push(
        `aux-lr: given ${formatF32(Math.fround(auxLr))} vs checkpoint ${formatF32(record.auxLr)}`,
      );
    }
    const { holdout } = input;
    if (holdout !== undefined && Math.fround(holdout) !== Math.fround(record.holdout)) {
      mismatches.push(
        `holdout: given ${formatF32(Math.fround(holdout))} vs checkpoint ${
          formatF32(record.holdout)
        }`,
      );
    }
    if (mismatches.length > 0) {
      return {
        kind: "refuse",
        record,
        message: `--resume schedule mismatch (${mismatches.join("; ")})`,
      };
    }
    return {
      kind: "continue",
      record,
      lines: [
        `Run record: ${file} continues after step ${record.step} of ${record.steps} (${
          scheduleText(record)
        })`,
      ],
    };
  }
  // Case 3: no --start-step on an unfinished run: both readings are legitimate,
  // so refuse explicitly and print the command that continues it.
  if (!startStepGiven && !runFinished(record)) {
    return {
      kind: "refuse",
      record,
      message: `--resume ${file} is an unfinished run at step ${record.step} of ${record.steps}. ` +
        `Continue it with: ${continuationFlags(record)}. ` +
        `Pass --start-step 0 to start a new schedule from these weights.`,
    };
  }
  // Case 4: --start-step 0 explicitly, or a finished recorded run, starts a new
  // run on these weights and prints the recorded schedule for the log.
  if (
    (startStepGiven && startStep === 0) ||
    (!startStepGiven && runFinished(record))
  ) {
    return {
      kind: "new",
      record,
      lines: [
        `Run record: ${file} records (${
          scheduleText(record)
        }); starting a new ${input.mode} run from these weights`,
      ],
    };
  }
  // A negative --start-step is refused by pretrain's range check.
  return { kind: "new", record, lines: [] };
}

/** Case 6: the cold-optimizer default, with an explicit flag winning. */
export function useColdOptimizer(
  mode: RunMode,
  verdict: RunVerdict,
  explicit: boolean | null,
): boolean {
  // A sidecar belongs to the recorded objective. Never carry it into a new run
  // of the other mode, even when the caller explicitly asks for a warm start;
  // pretrain refuses that override before this function is called.
  if (verdict.kind === "new" && verdict.record && verdict.record.mode !== mode) return true;
  if (explicit !== null) return explicit;
  return mode === "finetune" && verdict.kind !== "continue";
}

export interface ContinuationState {
  batch: number;
  seqLen: number;
  loraRank: number;
  data: string;
  dataBytes: number;
}

/** Case 5: non-tokenizer differences on a continuation warn one line per field. The caller refuses a tokenizer fingerprint mismatch separately. */
export function continuationWarnings(record: RunRecord, current: ContinuationState): string[] {
  const out: string[] = [];
  const warn = (field: string, given: string | number, checkpoint: string | number) => {
    out.push(
      `Run record: ${field} differs (given ${given} vs checkpoint ${checkpoint}); continuing anyway`,
    );
  };
  if (current.batch !== record.batch) warn("--batch", current.batch, record.batch);
  if (current.seqLen !== record.seqLen) warn("--seq-len", current.seqLen, record.seqLen);
  if (current.loraRank !== record.loraRank) warn("--lora-rank", current.loraRank, record.loraRank);
  if (current.data !== record.data) warn("--data", current.data, record.data);
  if (current.dataBytes !== record.dataBytes) {
    warn("--data size", `${current.dataBytes} bytes`, `${record.dataBytes} bytes`);
  }
  return out;
}

export type PairVerdict =
  | { kind: "match" }
  | { kind: "unchecked"; line: string }
  | { kind: "refuse"; message: string };

/**
 * A checkpoint is two files, and a hard kill between the two renames (or a
 * sidecar moved by hand) can pair one step's weights with another step's
 * momentum. Compare the step each file records. A file from before its stamp
 * existed (a downloaded model, too) cannot be checked; say so and go on, as the
 * .tokens stamp does. Both callers load the sidecar after an `unchecked`.
 */
export function checkOptStatePair(
  file: string,
  ggufStep: number | undefined,
  sidecarStep: number | undefined,
): PairVerdict {
  const sidecar = `${file}.optstate`;
  if (sidecarStep === undefined) {
    return {
      kind: "unchecked",
      line: `Optimizer state: ${sidecar} has no step stamp, as expected for a downloaded model ` +
        `or an older file, so this run uses it without matching it to the checkpoint`,
    };
  }
  if (ggufStep === undefined) {
    return {
      kind: "unchecked",
      line: `Optimizer state: ${file} has no step stamp, as expected for a downloaded model ` +
        `or an older file, so this run uses ${sidecar} without matching the two`,
    };
  }
  if (ggufStep === sidecarStep) return { kind: "match" };
  return {
    kind: "refuse",
    message: `${sidecar} is from step ${sidecarStep} and ${file} is from step ${ggufStep}: ` +
      `restore the matching pair, or pass --cold-optimizer to continue with fresh momentum`,
  };
}
