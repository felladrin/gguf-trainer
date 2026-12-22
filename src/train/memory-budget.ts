// What one training shape needs from the GPU, before any compute: the resident total
// against the machine's memory, and every buffer that grows with context or vocab
// against the adapter's single-binding limit. `bench --suite shapes` reports it per
// shape; a preflight check can call it for the one shape it is about to run.
//
// Every number here is an estimate unless the caller passes a measured one. The
// constants below say where each comes from.

/**
 * Resident training state per parameter: weight, grad and optimizer moments, f32
 * (docs/design.md, "WebGPU memory budget", "Training-state footprint").
 */
export const STATE_BYTES_PER_PARAM = 20;

/**
 * The activation pool per token in flight at the 95M shape (hidden 640, 12 layers):
 * agents.md, "When something fails", the "OOM at long context" row. It agrees with the
 * 39.3 GB peak in agents.md, "Hardware reality", at batch 8 x seq 2048: (39.3e9 - 20 x
 * 94,732,416 bytes of state) / 16,384 tokens = 2.28 MB per token.
 */
export const ACTIVATION_BYTES_PER_TOKEN_95M = 2.3e6;
const REF_HIDDEN = 640;
const REF_LAYERS = 12;

/**
 * Attention allocates its [heads, T, T] score buffer only below this T; at and
 * above it the flash path keeps a per-row logsumexp instead (agents.md, "Invariants", item 7).
 */
export const FLASH_ATTENTION_MIN_T = 2048;

/**
 * Above this share of the memory pool the verdict is "tight". A chosen margin, not a
 * measured one: the activation estimate is linear and shapes far from 95M can miss it.
 */
export const TIGHT_SHARE = 0.8;

export interface BudgetShape {
  params: number;
  vocab: number;
  hidden: number;
  layers: number;
  heads: number;
  seqLen: number;
  /** Micro-batches per step; without `reclaim` all of them hold activations until the step ends. */
  batch: number;
  /** `--loss-chunk`: 0 or absent keeps the dense [seq-len, vocab] logits. */
  lossChunk?: number;
  /** `--reclaim`: activations are freed at each micro-batch boundary (src/backend/train-gpu.ts, reclaimTransients). */
  reclaim?: boolean;
}

export interface BudgetLimits {
  maxStorageBufferBindingSize: number;
  maxBufferSize: number;
  /** The pool the resident total must fit: system memory on a unified-memory machine. */
  memoryBytes: number;
}

/** Measured numbers from a `bench --suite shapes` pass, which replace the estimates. */
export interface BudgetMeasured {
  stateBytes?: number;
  activationBytesPerToken?: number;
}

export interface BufferNeed {
  name: string;
  bytes: number;
}

export type Verdict = "fits" | "tight" | "does not fit";

export interface Budget {
  stateBytes: number;
  activationBytes: number;
  totalBytes: number;
  /** The buffers that grow with context or vocab, largest first. */
  buffers: BufferNeed[];
  verdict: Verdict;
  /** What decides the verdict when it is not "fits": the buffer or total, and the limit it meets. */
  binding: { name: string; bytes: number; limit: number; limitName: string } | null;
}

/** The activation pool per token in flight, scaled from the 95M figure by width x depth (docs/design.md, "Training-state footprint"). */
export function activationBytesPerToken(hidden: number, layers: number): number {
  return ACTIVATION_BYTES_PER_TOKEN_95M * (hidden * layers) / (REF_HIDDEN * REF_LAYERS);
}

/** The single buffers invariant 7 names, for one micro-batch (agents.md, "Invariants", item 7). */
export function largestBuffers(s: BudgetShape): BufferNeed[] {
  const f32 = 4;
  const chunk = s.lossChunk && s.lossChunk > 0 ? Math.min(s.lossChunk, s.vocab) : 0;
  const out: BufferNeed[] = [
    chunk
      ? { name: `logits chunk [${s.seqLen}, ${chunk}]`, bytes: s.seqLen * chunk * f32 }
      : { name: `logits [${s.seqLen}, ${s.vocab}]`, bytes: s.seqLen * s.vocab * f32 },
    { name: `readout weight [${s.vocab}, ${s.hidden}]`, bytes: s.vocab * s.hidden * f32 },
  ];
  if (s.seqLen < FLASH_ATTENTION_MIN_T) {
    out.push({
      name: `attention scores [${s.heads}, ${s.seqLen}, ${s.seqLen}]`,
      bytes: s.heads * s.seqLen * s.seqLen * f32,
    });
  }
  return out.sort((a, b) => b.bytes - a.bytes);
}

export function memoryBudget(
  s: BudgetShape,
  limits: BudgetLimits,
  measured: BudgetMeasured = {},
): Budget {
  const stateBytes = measured.stateBytes ?? s.params * STATE_BYTES_PER_PARAM;
  const measuredAct = measured.activationBytesPerToken;
  const actPerTok = measuredAct ?? activationBytesPerToken(s.hidden, s.layers);
  const inFlight = s.seqLen * (s.reclaim ? 1 : s.batch);
  const activationBytes = actPerTok * inFlight;
  const totalBytes = stateBytes + activationBytes;
  const buffers = largestBuffers(s);

  // Every buffer is bound as storage, so the tighter of the two limits applies.
  const bindLimit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  const bindName = limits.maxStorageBufferBindingSize <= limits.maxBufferSize
    ? "maxStorageBufferBindingSize"
    : "maxBufferSize";
  const over = buffers.find((b) => b.bytes > bindLimit);
  const base = { stateBytes, activationBytes, totalBytes, buffers };
  if (over) {
    return {
      ...base,
      verdict: "does not fit",
      binding: { name: over.name, bytes: over.bytes, limit: bindLimit, limitName: bindName },
    };
  }
  const pool = { name: "resident total", bytes: totalBytes, limitName: "memory" };
  if (totalBytes > limits.memoryBytes) {
    return { ...base, verdict: "does not fit", binding: { ...pool, limit: limits.memoryBytes } };
  }
  if (totalBytes > TIGHT_SHARE * limits.memoryBytes) {
    return { ...base, verdict: "tight", binding: { ...pool, limit: limits.memoryBytes } };
  }
  return { ...base, verdict: "fits", binding: null };
}
