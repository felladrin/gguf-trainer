// `pretrain --dry-run` / `finetune --dry-run`: the checks that would otherwise fail a run
// hours in, as one line each, before the model is built or any step runs.
//
// Every line reads `preflight <check>: <PASS|WARN|FAIL|INFO> <detail>`, and a FAIL adds
// `; fix: <what to change>`. Any FAIL makes the pass exit non-zero; a WARN does not.

import type { Budget } from "./memory-budget.ts";

export type CheckStatus = "PASS" | "WARN" | "FAIL" | "INFO";

export interface Check {
  name: string;
  status: CheckStatus;
  detail: string;
  fix?: string;
}

export function formatCheck(c: Check): string {
  return `preflight ${c.name}: ${c.status} ${c.detail}${c.fix ? `; fix: ${c.fix}` : ""}`;
}

export const preflightFailed = (checks: Check[]) => checks.some((c) => c.status === "FAIL");

const gib = (n: number) => `${(n / 2 ** 30).toFixed(1)} GiB`;

/** The buffer and pool checks, from the shared budget the hardware report uses. */
export function memoryChecks(
  b: Budget,
  o: { measured: boolean; lossChunk: number; recompute: boolean },
): Check[] {
  const source = o.measured ? "from the bench report's measured numbers" : "estimate";
  const out: Check[] = [];
  const over = b.binding && b.binding.limitName !== "memory" ? b.binding : null;
  if (over) {
    const fix = over.name.startsWith("logits [")
      ? "pass --loss-chunk 8192, or lower --seq-len"
      : over.name.startsWith("readout")
      ? "a smaller --hidden or vocab: --loss-chunk does not shrink the readout weight"
      : over.name.startsWith("attention")
      ? "lower --seq-len"
      : "lower --seq-len";
    out.push({
      name: "buffers",
      status: "FAIL",
      detail: `${over.name} needs ${gib(over.bytes)}, over this adapter's ${over.limitName} of ${
        gib(over.limit)
      }`,
      fix,
    });
  } else {
    const largest = b.buffers[0];
    out.push({
      name: "buffers",
      status: "PASS",
      detail: `largest single buffer ${largest.name}, ${gib(largest.bytes)}` +
        (o.lossChunk > 0 ? ` (--loss-chunk ${o.lossChunk})` : ""),
    });
  }
  const pool = b.binding?.limitName === "memory" ? b.binding : null;
  // --recompute is not in the budget: it lowers activations (agents.md OOM row), so
  // with it on the estimate is high, and saying so is better than guessing a factor.
  const note = o.recompute ? "; --recompute is not counted, so this is high" : "";
  const peak = `estimated peak ${gib(b.totalBytes)} (${source}: state ${gib(b.stateBytes)}, ` +
    `activations ${gib(b.activationBytes)})${note}`;
  if (pool && b.verdict === "does not fit") {
    out.push({
      name: "memory",
      status: "FAIL",
      detail: `${peak}, over ${gib(pool.limit)} of memory`,
      fix: "add --recompute, then --reclaim, then lower --batch or --seq-len",
    });
  } else if (pool) {
    out.push({ name: "memory", status: "WARN", detail: `${peak}, tight in ${gib(pool.limit)}` });
  } else if (!over) {
    out.push({ name: "memory", status: "PASS", detail: peak });
  }
  return out;
}

/**
 * Disk a checkpoint pair takes, at most: the GGUF at its precision, and the optimizer
 * sidecar, which holds one f32 moment per Muon parameter and two per AdamW parameter
 * (MuonGpu.exportState), so never more than 8 bytes per parameter. A LoRA run writes no
 * sidecar (agents.md, invariant 2b).
 */
export function checkpointPairBytes(
  params: number,
  precision: "f32" | "f16",
  lora: boolean,
): number {
  return params * (precision === "f16" ? 2 : 4) + (lora ? 0 : params * 8);
}

/**
 * Each checkpoint writes the new pair to temp files beside the old pair before the
 * renames (agents.md, Contract), so two pairs exist at that moment.
 */
export function diskCheck(o: {
  dir: string;
  freeBytes: number;
  pairBytes: number;
  keepCheckpoints: boolean;
}): Check {
  const need = 2 * o.pairBytes;
  const kept = o.keepCheckpoints ? "; --keep-checkpoints adds one pair per checkpoint" : "";
  if (o.freeBytes < need) {
    return {
      name: "disk",
      status: "FAIL",
      detail: `${gib(o.freeBytes)} free in ${o.dir}, a checkpoint needs up to ${gib(need)}${kept}`,
      fix: "free space there, or point --out at another disk",
    };
  }
  return {
    name: "disk",
    status: o.keepCheckpoints ? "WARN" : "PASS",
    detail: `${gib(o.freeBytes)} free in ${o.dir}, a checkpoint needs up to ${gib(need)}${kept}`,
  };
}

/** The run plan: tokens, epochs, and an ETA only when a measured rate exists. */
export function planCheck(o: {
  stepsLeft: number;
  batch: number;
  seqLen: number;
  corpusTokens: number;
  tokPerSec: number | null;
}): Check {
  const tokens = o.stepsLeft * o.batch * o.seqLen;
  const eta = o.tokPerSec
    ? `ETA ${formatDuration(tokens / o.tokPerSec)} (estimate, at the bench report's ${
      o.tokPerSec.toFixed(0)
    } tok/s)`
    : "no ETA: no measured rate for this shape (pass --bench-report from bench --suite shapes)";
  return {
    name: "plan",
    status: "INFO",
    detail: `${o.stepsLeft} steps x ${o.batch} x ${o.seqLen} = ${tokens} tokens, ` +
      `${(tokens / o.corpusTokens).toFixed(2)} epochs of ${o.corpusTokens}; ${eta}`,
  };
}

export function formatDuration(seconds: number): string {
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.round((seconds % 3600) / 60);
  return d > 0 ? `${d}d ${h}h` : h > 0 ? `${h}h ${m}m` : `${Math.max(1, m)}m`;
}

/** The fields of a `bench --suite shapes --json` row this pass reads. */
export interface BenchRow {
  id: string;
  hidden: number;
  layers: number;
  headDim: number;
  vocab: number;
  seqLen: number;
  params: number;
  measured: { tokPerSec: number; stateBytes: number; activationBytesPerToken: number } | null;
}

/**
 * The report row measured for exactly this shape. The parameter count stands in for the
 * fields bench does not vary (heads, KV heads, FFN width), so a run that changes one of
 * them does not borrow another shape's numbers.
 */
export function findBenchRow(
  report: unknown,
  shape: Pick<BenchRow, "hidden" | "layers" | "headDim" | "vocab" | "seqLen" | "params">,
): BenchRow | null {
  const rows = (report as { rows?: unknown })?.rows;
  if (!Array.isArray(rows)) throw new Error("--bench-report has no rows: is it bench --suite shapes --json output?");
  for (const r of rows as BenchRow[]) {
    if (
      r.measured && r.hidden === shape.hidden && r.layers === shape.layers &&
      r.headDim === shape.headDim && r.vocab === shape.vocab && r.seqLen === shape.seqLen &&
      r.params === shape.params
    ) return r;
  }
  return null;
}
