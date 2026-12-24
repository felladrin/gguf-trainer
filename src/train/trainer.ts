// Language-model training loop: sample fixed-length windows from a token
// stream, compute next-token cross-entropy, backprop, optimizer step.
// Optimizer-agnostic: pass an AdamW or Muon instance.

import { backward, mulberry32 } from "../model/autograd.ts";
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
  /** Window seed: each step's windows come from stepWindows(seed, startStep + step). */
  seed: number;
  /** The global step this call's step 0 is: a resumed run passes the step it resumes at. */
  startStep?: number;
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

/**
 * Why `length` tokens hold no training window, and the fix, or null when they hold one.
 * The dry run's data check and the run's refusal print the same words. `source` names
 * the file the fix asks to enlarge: --data's corpus, or pretrain's --inject file.
 */
export function windowShortfall(
  length: number,
  seqLen: number,
  source = "corpus",
): { detail: string; fix: string } | null {
  if (windowMaxStart(length, seqLen) >= 0) return null;
  return {
    detail: `${length} tokens, fewer than the ${
      seqLen + 1
    } one training window needs at --seq-len ${seqLen}`,
    fix: length > 1
      ? `pass --seq-len ${length - 1} or less, or a larger ${source}`
      : `a larger ${source}`,
  };
}

/** Draw a window start uniformly from `0 .. windowMaxStart(length, seqLen)`. */
export function sampleWindowStart(length: number, seqLen: number, rng: () => number): number {
  const maxStart = windowMaxStart(length, seqLen);
  if (maxStart < 0) throw new Error("Not enough tokens for one training window");
  return Math.floor(rng() * (maxStart + 1));
}

/**
 * One 32-bit seed from a seed and a step: two rounds of the murmur3/splitmix32
 * finalizer. Neighboring steps must not get correlated generators, which
 * `seed + step` into mulberry32 would give.
 */
export function hash32(seed: number, step: number): number {
  const fmix = (h: number) => {
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
    return (h ^ (h >>> 16)) >>> 0;
  };
  return fmix(fmix((seed + 0x9e3779b9) | 0) ^ step);
}

export interface StepWindowOpts {
  seed: number;
  /** The global step: the same windows whether or not the run was resumed before it. */
  step: number;
  batch: number;
  seqLen: number;
  /** Length of the main token stream. */
  length: number;
  /** Decay-phase injection: from global step `fromStep`, each window comes from the inject stream with probability `frac`. */
  inject?: { length: number; frac: number; fromStep: number };
}

/**
 * The windows of one step, one per micro-batch: a pure function of the seed and
 * the global step, so a run resumed at step K draws for every later step the
 * windows the uninterrupted run would have. Both training paths call it, which
 * keeps them on the same batches.
 */
export function stepWindows(o: StepWindowOpts): { start: number; inject: boolean }[] {
  const rng = mulberry32(hash32(o.seed, o.step));
  const inj = o.inject;
  // pretrain refuses such a stream before the GPU (windowShortfall). Skipping it here
  // instead would train a run without its injection, and say nothing.
  if (inj !== undefined && windowMaxStart(inj.length, o.seqLen) < 0) {
    throw new Error(
      `the inject stream's ${inj.length} tokens hold no window at seq-len ${o.seqLen}`,
    );
  }
  const injectOn = inj !== undefined && o.step >= inj.fromStep && inj.frac > 0;
  return Array.from({ length: o.batch }, () => {
    // The decision is drawn only while injection is on, so turning it on for
    // later steps does not move the windows of earlier ones.
    const inject = injectOn && rng() < inj!.frac;
    return { start: sampleWindowStart(inject ? inj!.length : o.length, o.seqLen, rng), inject };
  });
}

export function trainLM(model: LanguageModel, opts: TrainOpts): { step: number; loss: number }[] {
  const opt = opts.optimizer;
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

    const draws = stepWindows({
      seed: opts.seed,
      step: (opts.startStep ?? 0) + step,
      batch: opts.batchPerStep,
      seqLen: opts.seqLen,
      length: tokens.length,
    });
    for (const { start } of draws) {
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
