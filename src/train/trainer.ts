// Language-model training loop: sample fixed-length windows from a token
// stream, compute next-token cross-entropy, backprop, optimizer step.
// Optimizer-agnostic: pass an AdamW or Muon instance.

import { backward } from "../model/autograd.ts";
import { sequenceLoss } from "./loss.ts";
import type { LanguageModel } from "../model/arch.ts";
import type { Optimizer } from "./optimizer.ts";
import { applyQKClip } from "./qk-clip.ts";
import { toTokenSource } from "../data/tokens.ts";
import type { TokenSource } from "../data/tokens.ts";

export interface TrainOpts {
  tokens: number[] | TokenSource; // full training token stream (in-memory or disk-backed)
  seqLen: number;
  steps: number;
  batchPerStep: number; // sequences accumulated per optimizer step
  optimizer: Optimizer;
  logEvery?: number;
  rng?: () => number;
  onLog?: (step: number, loss: number) => void;
  /** WSD (or any) lr-multiplier by step; applied before each optimizer step. */
  schedule?: (step: number) => number;
  /** MuonClip/QK-logit clip threshold; when set, clip qNorm/kNorm after each step. */
  qkClipTau?: number;
  /**
   * Optional supervision mask aligned to `tokens` (1 = train on this position,
   * 0 = ignore). When present, target positions with mask 0 become -1
   * (crossEntropy's ignore-index): this is assistant-only loss for chat models.
   */
  supervised?: TokenSource;
  /**
   * Vocab chunk width for the fused readout+cross-entropy path. 0 (the default)
   * keeps the dense path: `forward` materializes [seqLen, vocab] logits, whose
   * data, gradient and softmax scratch are three buffers of that size. A
   * positive value streams the vocab in chunks of that width instead, so the
   * widest live buffer is [seqLen, chunk] and backward recomputes the readout
   * matmul. Numerically equivalent, and the only way past the storage-buffer
   * binding limit at a large vocab (see agents.md invariant 7).
   */
  lossChunk?: number;
}

/** In place: set target to -1 (ignore-index) where the supervision mask is 0. */
export function maskWindow(targetIds: number[], supervised: TokenSource, start: number): number[] {
  const m = supervised.window(start, targetIds.length);
  for (let k = 0; k < targetIds.length; k++) if (!m[k]) targetIds[k] = -1;
  return targetIds;
}

/**
 * Last valid start of a training window in a stream of `length` tokens: a
 * window reads inputs `start .. start+seqLen-1` and targets `start+1 ..
 * start+seqLen`, so the valid starts are `0 .. length-seqLen-1`, inclusive.
 * Negative means the stream holds no window at all.
 */
export function windowMaxStart(length: number, seqLen: number): number {
  return length - seqLen - 1;
}

/** Draw a window start uniformly from `0 .. windowMaxStart(length, seqLen)`. */
export function sampleWindowStart(length: number, seqLen: number, rng: () => number): number {
  const maxStart = windowMaxStart(length, seqLen);
  if (maxStart < 0) throw new Error("Not enough tokens for one training window");
  return Math.floor(rng() * (maxStart + 1));
}

export function trainLM(model: LanguageModel, opts: TrainOpts): { step: number; loss: number }[] {
  const opt = opts.optimizer;
  const rng = opts.rng ?? Math.random;
  const logEvery = opts.logEvery ?? 20;
  const tokens = toTokenSource(opts.tokens);
  if (windowMaxStart(tokens.length, opts.seqLen) < 0) {
    throw new Error("Not enough tokens for one training window");
  }

  const history: { step: number; loss: number }[] = [];

  for (let step = 0; step < opts.steps; step++) {
    if (opts.schedule) opt.setLrScale?.(opts.schedule(step));
    opt.zeroGrad();
    let lossSum = 0;

    for (let b = 0; b < opts.batchPerStep; b++) {
      const start = sampleWindowStart(tokens.length, opts.seqLen, rng);
      const inputIds = tokens.window(start, opts.seqLen);
      const targetIds = tokens.window(start + 1, opts.seqLen);
      if (opts.supervised) maskWindow(targetIds, opts.supervised, start + 1);

      const loss = sequenceLoss(model, inputIds, targetIds, opts.lossChunk);
      backward(loss, 1 / opts.batchPerStep); // average grads over the batch
      lossSum += loss.data[0];
    }

    opt.step();
    if (opts.qkClipTau) applyQKClip(model, opts.qkClipTau);
    const avg = lossSum / opts.batchPerStep;
    if (step % logEvery === 0 || step === opts.steps - 1) {
      history.push({ step, loss: avg });
      opts.onLog?.(step, avg);
    }
  }

  return history;
}
