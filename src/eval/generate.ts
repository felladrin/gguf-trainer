// Autoregressive completion using the model's OWN forward, with greedy or
// host-side sampling, optionally with llama.cpp's repetition penalty.
//
// There is deliberately NO KV cache: each step re-forwards the trailing
// maxSeq-token window, so a run of N new tokens costs O(N^2) forwards. That is
// fine for the short completions this project needs in-process (a training
// "Sample:" line, the generative eval), and it keeps a single portable forward
// path. Real generation is done by exporting to GGUF and running llama.cpp.
//
// The backend must already be installed (gpu.install) with params uploaded
// (gpu.uploadParams) before calling. `gpu` is nullable for the reference path
// the test suite scores against, where no backend is registered at all.

import type { LanguageModel } from "../model/arch.ts";
import type { WebGPUBackend } from "../backend/webgpu.ts";
import { mulberry32 } from "../model/autograd.ts";

/** Index of the largest value in a logits row. */
export function argmax(row: Float32Array): number {
  let best = 0;
  for (let i = 1; i < row.length; i++) if (row[i] > row[best]) best = i;
  return best;
}

/**
 * The preset `scripts/eval-completions.sh` documents and every checkpoint of
 * this project is judged with. A base model collapses into repetition loops
 * under bare greedy decoding, which reads far worse than the model is; a gentle
 * penalty kills the loops without the topic drift a heavy one causes, and temp 0
 * keeps it reproducible.
 */
export const SAMPLE_PRESET = { repeatPenalty: 1.15, repeatLastN: 128 } as const;

export type SampleOpts = {
  repeatPenalty?: number;
  repeatLastN?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
};

/**
 * argmax after llama.cpp's repetition penalty: a token seen in `recent` has its
 * logit divided by `penalty` when positive and multiplied when negative, so the
 * nudge is downward on either side of zero. `penalty` of 1 is plain argmax.
 */
export function penalizedArgmax(
  row: Float32Array,
  recent: Iterable<number>,
  penalty: number,
): number {
  if (penalty === 1) return argmax(row);
  const seen = new Set(recent);
  let best = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < row.length; i++) {
    const v = !seen.has(i) ? row[i] : row[i] > 0 ? row[i] / penalty : row[i] * penalty;
    if (v > bestVal) {
      bestVal = v;
      best = i;
    }
  }
  return best;
}

/**
 * Select one token from a logits row. Temperature zero uses the existing
 * penalized argmax; a positive temperature applies the same repetition penalty,
 * then top-k/top-p truncation and a seeded categorical draw on the host.
 *
 * `rng` is supplied by the completion loop so one seeded stream is shared by
 * all tokens. Direct callers can omit it and get a stream from `opts.seed`.
 */
export function sampleToken(
  row: Float32Array,
  recent: Iterable<number> = [],
  opts: SampleOpts = {},
  rng: () => number = mulberry32(opts.seed ?? 0),
): number {
  const repeatPenalty = opts.repeatPenalty ?? 1;
  const temperature = opts.temperature ?? 0;
  const topP = opts.topP ?? 1;
  const topK = opts.topK ?? 0;
  if (!Number.isFinite(repeatPenalty) || repeatPenalty <= 0) {
    throw new RangeError("repeat penalty must be finite and greater than zero");
  }
  if (!Number.isFinite(temperature) || temperature < 0) {
    throw new RangeError("temperature must be finite and non-negative");
  }
  if (!Number.isFinite(topP) || topP <= 0 || topP > 1) {
    throw new RangeError("top-p must be in (0, 1]");
  }
  if (!Number.isFinite(topK) || topK < 0 || !Number.isInteger(topK)) {
    throw new RangeError("top-k must be a non-negative integer");
  }
  if (row.length === 0) throw new RangeError("cannot sample from an empty logits row");

  // Keep the original greedy path (and its tie-breaking) byte-for-byte.
  if (temperature === 0) return penalizedArgmax(row, recent, repeatPenalty);

  const seen = new Set(recent);
  const adjusted: number[] = new Array(row.length);
  for (let i = 0; i < row.length; i++) {
    const value = row[i];
    adjusted[i] = repeatPenalty !== 1 && seen.has(i)
      ? value > 0 ? value / repeatPenalty : value * repeatPenalty
      : value;
  }

  // Sort by adjusted logit, with token id as a deterministic tie-breaker.
  let candidates = Array.from({ length: row.length }, (_, i) => i);
  candidates.sort((a, b) => {
    if (adjusted[a] === adjusted[b]) return a - b;
    return adjusted[a] > adjusted[b] ? -1 : 1;
  });
  if (topK > 0 && topK < candidates.length) candidates = candidates.slice(0, topK);

  // Softmax in a stable form. Top-p is computed after top-k and temperature,
  // then the retained mass is renormalized by the categorical draw below.
  let max = -Infinity;
  for (const i of candidates) max = Math.max(max, adjusted[i] / temperature);
  if (!Number.isFinite(max)) throw new RangeError("logits row has no finite maximum");
  const weights = candidates.map((i) => Math.exp(adjusted[i] / temperature - max));
  const total = weights.reduce((sum, weight) => sum + weight, 0);

  let nucleusSize = candidates.length;
  if (topP < 1) {
    let cumulative = 0;
    for (let i = 0; i < weights.length; i++) {
      cumulative += weights[i];
      if (cumulative / total >= topP) {
        nucleusSize = i + 1;
        break;
      }
    }
  }
  const nucleus = candidates.slice(0, nucleusSize);
  const nucleusWeights = weights.slice(0, nucleusSize);
  const nucleusTotal = nucleusWeights.reduce((sum, weight) => sum + weight, 0);
  const draw = rng() * nucleusTotal;
  let cumulative = 0;
  for (let i = 0; i < nucleus.length; i++) {
    cumulative += nucleusWeights[i];
    if (draw < cumulative) return nucleus[i];
  }
  // The fallback is only for a rng returning exactly 1 or floating-point
  // roundoff at the upper endpoint; never select a zero-weight tail token.
  for (let i = nucleus.length - 1; i >= 0; i--) {
    if (nucleusWeights[i] > 0) return nucleus[i];
  }
  throw new RangeError("logits row has no positive sampling mass");
}

/**
 * Decode up to `maxNew` tokens after `promptIds`, stopping early when a
 * token in `stop` is produced. Returns the FULL id sequence (prompt +
 * generated); slice off `promptIds.length` for just the completion.
 *
 * Defaults to bare greedy, which is what a reproducible smoke test wants. Pass
 * SAMPLE_PRESET for a quality read of a mid-training checkpoint, or set a
 * positive temperature and optional top-p/top-k/seed for host-side sampling.
 */
export async function greedyComplete(
  model: LanguageModel,
  gpu: WebGPUBackend | null,
  promptIds: number[],
  maxNew: number,
  stop: Iterable<number> = [],
  {
    repeatPenalty = 1,
    repeatLastN = 128,
    temperature = 0,
    topP = 1,
    topK = 0,
    seed = 0,
  }: SampleOpts = {},
): Promise<number[]> {
  const ids = promptIds.slice();
  const stopSet = new Set(stop);
  const rng = mulberry32(seed);
  const sampleOpts: SampleOpts = { repeatPenalty, temperature, topP, topK };
  const V = model.cfg.vocabSize;
  for (let i = 0; i < maxNew; i++) {
    const ctx = ids.slice(-model.cfg.maxSeq);
    const logits = model.forward(ctx);
    if (gpu) await gpu.sync([logits]);
    const base = (ctx.length - 1) * V;
    // The penalty window spans the prompt too, as it does in llama.cpp.
    const next = sampleToken(
      logits.data.subarray(base, base + V),
      ids.slice(-repeatLastN),
      sampleOpts,
      rng,
    );
    ids.push(next);
    if (stopSet.has(next)) break;
  }
  return ids;
}
