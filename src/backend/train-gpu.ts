// GPU training loop: the async twin of ../train/trainer.ts.
//
// The loop body is identical to trainLM: the same stepWindows draws (so a given
// seed produces the same batch sequence on both backends), the same loss
// averaging. The one difference is structural: WebGPU readback is
// async-only, so reading the loss values and parameter gradients requires an
// `await gpu.sync()` between the backward passes and the optimizer step. That
// is why this lives in backend/ instead of complicating the reference trainer.
//
// Parameters stay authoritative on the host: the optimizer steps host arrays,
// and uploadParams() pushes them to the GPU at the top of each step.

import { backward } from "../model/autograd.ts";
import { sequenceLoss } from "../train/loss.ts";
import type { Tensor } from "../model/autograd.ts";
import type { LanguageModel } from "../model/arch.ts";
import {
  maskWindow,
  type StepWindowOpts,
  stepWindows,
  type TrainOpts,
  windowMaxStart,
} from "../train/trainer.ts";
import { applyQKClip } from "../train/qk-clip.ts";
import { toTokenSource } from "../data/tokens.ts";
import type { TokenSource } from "../data/tokens.ts";
import type { WebGPUBackend } from "./webgpu.ts";

/** The device-resident optimizer contract used by the resident training loop. */
export interface ResidentOptimizer {
  zeroGrad(): void;
  setLrScale(scale: number): void;
  recordStep(): void | Promise<void>;
  syncWeightsToHost(): Promise<void>;
  /** Optional refit/calibration hook, run after the first window is drawn. */
  beforeStep?(step: number, firstInputIds: number[]): void | Promise<void>;
  /** Optional micro-batch marker for optimizers with a first-batch diagnostic. */
  setMicroBatch?(microBatch: number): void;
  /** The step line's grad norm: the AdamW clip's input, or null with the clip off. */
  auxGradNorm(): Promise<number | null>;
}

export async function trainLMGpu(
  model: LanguageModel,
  gpu: WebGPUBackend,
  opts: TrainOpts,
): Promise<{ step: number; loss: number }[]> {
  const opt = opts.optimizer;
  const logEvery = opts.logEvery ?? 20;
  const params = model.params();
  const tokens = toTokenSource(opts.tokens);
  if (windowMaxStart(tokens.length, opts.seqLen) < 0) {
    throw new Error("Not enough tokens for one training window");
  }

  const history: { step: number; loss: number }[] = [];

  gpu.install();
  try {
    for (let step = 0; step < opts.steps; step++) {
      if (opts.schedule) opt.setLrScale?.(opts.schedule(step));
      opt.zeroGrad();
      gpu.uploadParams(params); // host params changed in the previous opt.step()

      const losses: Tensor[] = [];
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
        losses.push(loss);
      }

      // One readback per step: loss scalars plus accumulated parameter grads.
      await gpu.sync(losses);
      opt.step();
      if (opts.qkClipTau) applyQKClip(model, opts.qkClipTau);

      let lossSum = 0;
      for (const l of losses) lossSum += l.data[0];
      const avg = lossSum / opts.batchPerStep;
      if (step % logEvery === 0 || step === opts.steps - 1) {
        history.push({ step, loss: avg });
        opts.onLog?.(step, avg);
      }
    }
  } finally {
    gpu.uninstall();
  }

  return history;
}

export interface TrainGpuResidentOpts {
  tokens: number[] | TokenSource;
  seqLen: number;
  steps: number;
  batchPerStep: number;
  optimizer: ResidentOptimizer;
  logEvery?: number;
  /** Window seed: each step's windows come from stepWindows(seed, startStep + step). */
  seed: number;
  /** The global step this call's step 0 is: a resumed run passes the step it resumes at. */
  startStep?: number;
  /** `run` carries the aux group's pre-clip grad norm, read only on these steps. */
  onLog?: (step: number, loss: number, run: { auxGradNorm: number | null }) => void;
  /** WSD (or any) lr-multiplier by step; applied before each optimizer step. */
  schedule?: (step: number) => number;
  /** MuonClip/QK-logit clip threshold; when set, clip qNorm/kNorm after each step. */
  qkClipTau?: number;
  /** Per-step wall-time split and sync readback volume, for profiling. */
  /** `readbackBytes` is the forward+backward sync alone, taken before the
   * optimizer flush, so it is the number that should stay at the loss scalars. */
  onStepTime?: (fwdBwdSyncMs: number, optimizerMs: number, readbackBytes: number) => void;
  /**
   * Optional supervision mask aligned to `tokens` (1 = train, 0 = ignore).
   * Masked target positions become -1 (crossEntropy ignore-index): this is
   * assistant-only loss for chat models. Same semantics as TrainOpts.supervised.
   */
  supervised?: TokenSource;
  /**
   * Mid-run checkpoint: on every global step (startStep + step) that is a multiple
   * of `checkpointEvery`, so a resumed run keeps the uninterrupted run's, sync the
   * device-resident weights back to the host and call `onCheckpoint` (e.g. to export
   * a GGUF), so a long run survives interruption. Skipped when either is unset.
   *
   * `checkpointEveryMs` is the wall-clock companion; either trigger fires one.
   * A step count only stands in for time, and stops standing in for it the
   * moment step time changes (faster kernels, a different sequence length, a
   * busier box), while what a long run wants to bound is how much work an
   * interruption costs in minutes.
   */
  checkpointEvery?: number;
  checkpointEveryMs?: number;
  /**
   * `stopping`: this checkpoint is the one a stop request asked for (see
   * shouldStop), and the loop returns right after it. A scheduled checkpoint
   * that a stop request happens to arrive during is not one: that request is
   * acted on at the next step's check, and not at all when no step is left.
   */
  onCheckpoint?: (step: number, stopping: boolean) => void | Promise<void>;
  /**
   * Held-out scoring: on every global step that is a multiple of `evalEvery`, and
   * on the last step, `onEval` scores the weights as that step's optimizer update
   * left them, on the device, before the checkpoint of the same step. Forward
   * only, so the weights, optimizer state and rng stream are as they were. Not on
   * a stop request's step, which saves and returns as quickly as it can.
   */
  evalEvery?: number;
  onEval?: (step: number) => Promise<void>;
  /**
   * Polled once per step, after the optimizer step is flushed. When it returns
   * true the loop logs that step, writes a checkpoint through `onCheckpoint`
   * (whether or not one was due) and returns, leaving the remaining steps
   * undone. This is how a stop request (SIGINT) ends a run on a resumable pair.
   * Not acted on at the last step, where nothing is left undone: the loop ends
   * as it would have, and what follows a run's end (the final export) still runs.
   * Nor at global step 0, whose checkpoint `--start-step 0` could not continue (it
   * starts a new schedule): the request is acted on at step 1.
   */
  shouldStop?: () => boolean;
  /**
   * WSD decay-phase data injection (MiniCPM / Xmodel-2 trick): from `injectFromStep`
   * on, each micro-batch draws from `injectSource` instead of the main tokens with
   * probability `injectFrac`. Used to fold a little instruct/ChatML data into the
   * cooldown so the base emerges more instructable. The decision is drawn only
   * while injection is active, so with it off the windows are the ones trainLM
   * draws for the same seed and step, and kernel parity is unaffected.
   */
  injectSource?: TokenSource;
  injectFrac?: number; // 0..1 probability per micro-batch during the window
  injectFromStep?: number; // first local step injection is eligible (e.g. cooldown start)
  /**
   * Recycle each micro-batch's transient GPU buffers at the micro-batch boundary
   * instead of holding all `batchPerStep` micro-batches' activations until the
   * end-of-step sync. Cuts peak VRAM to ~one micro-batch, which is what lets
   * batch>=2 fit at long context (e.g. seqLen 8192, where the crossEntropy
   * probs buffer alone is seqLen*vocab*4 ~= 1GB per micro-batch). Costs one GPU
   * fence per micro-batch (loses some CPU/GPU overlap), so it is OFF by default
   * and worth enabling only when memory-bound. Numerically identical to off:
   * only buffer-recycling timing changes (gated by tests/gpu-parity.ts).
   */
  reclaimTransients?: boolean;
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

/**
 * The stepWindows arguments for local step `step` of a trainLMGpuResident call:
 * the global step, and the inject start moved from local to global. Separate so
 * a CPU test can check the resume arithmetic of the only trainer pretrain runs.
 */
export function residentWindowOpts(
  opts: Pick<
    TrainGpuResidentOpts,
    | "seed"
    | "startStep"
    | "batchPerStep"
    | "seqLen"
    | "injectSource"
    | "injectFrac"
    | "injectFromStep"
  >,
  length: number,
  step: number,
): StepWindowOpts {
  const startStep = opts.startStep ?? 0;
  // WSD decay-phase injection (all optional; off -> no change to the windows).
  const inject = opts.injectSource;
  return {
    seed: opts.seed,
    step: startStep + step,
    batch: opts.batchPerStep,
    seqLen: opts.seqLen,
    length,
    inject: inject
      ? {
        length: inject.length,
        frac: opts.injectFrac ?? 0,
        fromStep: startStep + (opts.injectFromStep ?? 0),
      }
      : undefined,
  };
}

/**
 * The device-resident twin of trainLMGpu for the GPU optimizer (muon-gpu.ts +
 * adamw-gpu.ts): BOTH param groups, Muon on the hidden matmuls, AdamW on the
 * aux group: keep their weights, moments, and grads on the GPU, so after
 * warm-up only the loss scalars are read back (no per-step aux upload or grad
 * readback). Windows come from stepWindows, as in trainLM/trainLMGpu: a given
 * seed produces the same batch sequence on every path.
 *
 * Two syncs per step, on purpose: the first flushes forward+backward and reads
 * the loss scalars; the optimizer dispatches are recorded after it, while grads
 * are still intact (their deferred clears only run when the NEXT backward
 * begins), and flushed by the second sync. That also makes the fwd/opt
 * wall-time split honest.
 */
export async function trainLMGpuResident(
  model: LanguageModel,
  gpu: WebGPUBackend,
  opts: TrainGpuResidentOpts,
): Promise<{ step: number; loss: number }[]> {
  const opt = opts.optimizer;
  const logEvery = opts.logEvery ?? 20;
  const tokens = toTokenSource(opts.tokens);
  if (windowMaxStart(tokens.length, opts.seqLen) < 0) {
    throw new Error("Not enough tokens for one training window");
  }
  const inject = opts.injectSource;
  const history: { step: number; loss: number }[] = [];
  let lastCheckpointAt = performance.now();

  // MuonClip reads/rewrites qNorm/kNorm on the host, but they are device-resident
  // now (AdamWGpu), so when clipping is on we read just those tiny norm tensors
  // back in the optimizer-flush sync, clip on the host, and re-upload, no extra
  // sync, and the round-trip is a few KB regardless of model size.
  const normTensors: Tensor[] = [];
  if (opts.qkClipTau) {
    for (const L of model.qkNorms?.().pairs ?? []) normTensors.push(L.qNorm, L.kNorm);
  }

  gpu.install();
  try {
    for (let step = 0; step < opts.steps; step++) {
      const t0 = performance.now();
      if (opts.schedule) opt.setLrScale(opts.schedule(step));
      opt.zeroGrad(); // both groups device-resident: no per-step upload

      // A grad-rank refit (beforeStep) calibrates on the step's first window, so
      // the windows are read up front. They come from the seed and the step
      // alone (stepWindows), so reading them early changes no batch.
      const batches = stepWindows(residentWindowOpts(opts, tokens.length, step)).map(
        ({ start, inject: useInject }) => {
          const src = useInject ? inject! : tokens;
          const inputIds = src.window(start, opts.seqLen);
          const targetIds = src.window(start + 1, opts.seqLen);
          if (opts.supervised && !useInject) maskWindow(targetIds, opts.supervised, start + 1);
          return { inputIds, targetIds };
        },
      );
      await opt.beforeStep?.(step, batches[0].inputIds);

      const losses: Tensor[] = [];
      for (let b = 0; b < batches.length; b++) {
        opt.setMicroBatch?.(b);
        const loss = sequenceLoss(model, batches[b].inputIds, batches[b].targetIds, opts.lossChunk);
        backward(loss, 1 / opts.batchPerStep); // average grads over the batch
        losses.push(loss);
        // Free this micro-batch's activations before the next one so peak VRAM
        // stays at ~one micro-batch. Skipped on the last (the end-of-step sync
        // reclaims it anyway). `losses` are kept: their data is read below.
        if (opts.reclaimTransients && b < opts.batchPerStep - 1) {
          await gpu.reclaimStepTransients(losses);
        }
      }

      await gpu.sync(losses); // loss scalars only; both groups' grads stay on device
      const readback = gpu.lastSyncReadbackBytes;
      const t1 = performance.now();

      await opt.recordStep();
      await gpu.sync(normTensors); // flush the optimizer; read norms iff clipping
      if (opts.qkClipTau) {
        applyQKClip(model, opts.qkClipTau);
        gpu.uploadParams(normTensors); // capped norms land before the next forward
      }
      opts.onStepTime?.(t1 - t0, performance.now() - t1, readback);

      // The cadences below count the run's global step, so a resumed run logs, scores and
      // checkpoints at the steps the uninterrupted run does. Its first step is logged too.
      const global = (opts.startStep ?? 0) + step;
      // Never at global step 0: a checkpoint after it could not be continued, since
      // --start-step 0 starts a new schedule. A request there is acted on at step 1.
      const stop = step < opts.steps - 1 && global > 0 && (opts.shouldStop?.() ?? false);
      let lossSum = 0;
      for (const l of losses) lossSum += l.data[0];
      const avg = lossSum / opts.batchPerStep;
      if (global % logEvery === 0 || step === 0 || step === opts.steps - 1 || stop) {
        history.push({ step, loss: avg });
        if (opts.onLog) opts.onLog(step, avg, { auxGradNorm: await opt.auxGradNorm() });
      }

      if (
        opts.onEval && opts.evalEvery && !stop &&
        ((global > 0 && global % opts.evalEvery === 0) || step === opts.steps - 1)
      ) {
        await opts.onEval(step);
      }

      const dueByStep = !!opts.checkpointEvery && global % opts.checkpointEvery === 0;
      const dueByTime = !!opts.checkpointEveryMs &&
        performance.now() - lastCheckpointAt >= opts.checkpointEveryMs;
      if (opts.onCheckpoint && (stop || (global > 0 && (dueByStep || dueByTime)))) {
        await opt.syncWeightsToHost(); // pull device-resident weights before export
        await opts.onCheckpoint(step, stop);
        lastCheckpointAt = performance.now();
      }
      if (stop) break;
    }
  } finally {
    gpu.uninstall();
  }

  // One readback at the end so host arrays are again authoritative for
  // sampling and GGUF export.
  await opt.syncWeightsToHost();
  return history;
}
