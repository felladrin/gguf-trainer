// The held-out score `eval-loss` prints, as one path every command that scores
// shares: a fixed, seeded set of windows from the tail of a token stream,
// scored with the training loss. A score taken through it during or before a
// training run and a later `eval-loss` on the same file are the same
// measurement, window for window.

import { mulberry32 } from "../model/autograd.ts";
import type { LanguageModel } from "../model/arch.ts";
import type { TokenSource } from "../data/tokens.ts";
import { sequenceLoss } from "../train/loss.ts";
import type { WebGPUBackend } from "../backend/webgpu.ts";

/** `eval-loss`'s defaults, which make two scores comparable when both keep them. */
export const HELD_OUT_DEFAULTS = { windows: 64, seqLen: 512, holdout: 0.01, seed: 1234 };

export interface HeldOutWindows {
  windows: number;
  seqLen: number;
  /** The scored region is the last `holdout` fraction of the stream. */
  holdout: number;
  seed: number;
}

/**
 * The window starts to score: `windows` draws from mulberry32(seed) over the
 * last `holdout` of the stream, room left for the +1-shifted target. The same
 * arguments give the same windows on every call, which is what makes scores
 * comparable across checkpoints. A string when the region holds no window.
 */
/** The first token of the scored region: the last `holdout` fraction of the stream. */
export function heldOutFrom(length: number, holdout: number): number {
  return Math.floor(length * (1 - holdout));
}

export function heldOutStarts(length: number, w: HeldOutWindows): number[] | string {
  const lo = heldOutFrom(length, w.holdout);
  const hi = length - w.seqLen - 1; // last valid window start
  if (hi <= lo) {
    return `holdout region too small: need > ${w.seqLen + 1} tokens, have ${length - lo}`;
  }
  const rng = mulberry32(w.seed);
  return Array.from({ length: w.windows }, () => lo + Math.floor(rng() * (hi - lo)));
}

/** `in-distribution tail 1.0%`, or `held-out file` when the whole stream is scored. */
export function holdoutKind(holdout: number): string {
  return holdout >= 1 ? "held-out file" : `in-distribution tail ${(holdout * 100).toFixed(1)}%`;
}

/**
 * Each window's loss, one sync each, in `starts` order. Forward only. The
 * caller installs the backend and decides whether parameters are frozen: a
 * training run scores its live model with the backend it trains on still
 * installed, and has already kept its gradients on the device
 * (probeGpuLosses), so nothing is staged back; `eval-loss` freezes its own.
 */
export async function scoreWindows(
  gpu: WebGPUBackend,
  model: LanguageModel,
  src: TokenSource,
  starts: number[],
  seqLen: number,
  lossChunk: number,
): Promise<number[]> {
  const losses: number[] = [];
  for (const start of starts) {
    const loss = sequenceLoss(
      model,
      src.window(start, seqLen),
      src.window(start + 1, seqLen),
      lossChunk,
    );
    await gpu.sync([loss]); // recycles this window's transients too
    losses.push(loss.data[0]);
  }
  return losses;
}

/** Summed in order, as eval-loss has always summed, so the mean matches it bit for bit. */
export function mean(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}
