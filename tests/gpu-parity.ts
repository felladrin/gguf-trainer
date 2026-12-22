// Kernel parity: the validation gate for the WebGPU backend.
//
// For every op: run the reference forward + backward from src/model/autograd.ts,
// then the identical call routed through the WebGPU backend, and compare outputs
// and input gradients element-wise. The reference is already
// finite-difference-validated by tests/gradcheck.ts, so agreement here transfers
// that trust to the kernels. Additionally: a
// finite-difference check run directly against the GPU matmul (the harness
// composes on-device), a two-micro-batch gradient accumulation check, and a
// whole-model forward/backward parity check.
//
// Run:  bun tests/gpu-parity.ts     (prints SKIP where there is no adapter)
//
// A WebGPU runtime that fails to load (dawn.node missing or broken) is a FAIL,
// never a SKIP: it is a broken install, not a machine without a GPU. Set
// GGUF_TRAINER_REQUIRE_GPU=1 to turn the no-adapter SKIP into a FAIL as well,
// on a machine that is supposed to have one.

import process from "node:process";
// Also installs the lazy navigator.gpu that loads dawn.node on first use.
import { gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import {
  add,
  attention,
  backward,
  crossEntropy,
  embedding,
  fusedCrossEntropy,
  fusedTokenLogProbs,
  gelu,
  linear,
  mul,
  mulberry32,
  randn,
  rmsNorm,
  rmsNormHeads,
  rope,
  scale,
  setCheckpointing,
  silu,
  softCrossEntropy,
  Tensor,
  tokenLogProbs,
} from "../src/model/autograd.ts";
import { gemma3Config, Gemma3Model } from "../src/arch/gemma3.ts";
import { getArch } from "../src/model/registry.ts";
import { applyLora, clearLora } from "../src/train/lora.ts";
import { freezeForScoring, sequenceLoss } from "../src/train/loss.ts";
import { greedyComplete } from "../src/eval/generate.ts";
import type { Gemma3Config } from "../src/arch/gemma3.ts";
import { Muon, newtonSchulz } from "../src/train/muon.ts";
import { trainLM } from "../src/train/trainer.ts";
import { wsdSchedule } from "../src/train/schedule.ts";
import { qkLogitScale } from "../src/train/qk-clip.ts";
import { AdamW } from "../src/train/adam.ts";
import {
  initWebGPU,
  UnparsedBindingError,
  WebGPUBackend,
  WritableBindingAliasError,
} from "../src/backend/webgpu.ts";
import { bindF32, grid2D, MAX_WG, srcElementwise } from "../src/backend/wgsl.ts";
import {
  projectedGradientGpu,
  sketchAccumulateGpu,
  srcRowAdamState,
} from "../src/backend/gradrank-gpu.ts";
import {
  fitBasisHost,
  liftUpdateHost,
  projectGradHost,
  rowAdamStateHost,
  sketchAccumulateHost,
} from "../src/train/gradrank.ts";
import { MuonGpu, newtonSchulzGpu } from "../src/backend/muon-gpu.ts";
import { AdamWGpu } from "../src/backend/adamw-gpu.ts";
import { trainLMGpuResident } from "../src/backend/train-gpu.ts";
import { probeGpuLosses } from "../src/commands/pretrain.ts";

// Same math, different summation order: f32 accumulation differences grow with
// reduction depth, so backward (which chains more reductions) gets more slack.
const FWD = { atol: 2e-4, rtol: 2e-3 };
const BWD = { atol: 1e-3, rtol: 1e-2 };

let failures = 0;

function randTensor(shape: number[], rng: () => number, scale = 0.8): Tensor {
  const t = Tensor.zeros(shape, true);
  for (let i = 0; i < t.data.length; i++) t.data[i] = randn(rng) * scale;
  return t;
}

function compare(
  label: string,
  got: Float32Array,
  want: Float32Array,
  tol: { atol: number; rtol: number },
): boolean {
  let maxAbs = 0;
  let worst = -1;
  for (let i = 0; i < want.length; i++) {
    const abs = Math.abs(got[i] - want[i]);
    if (abs > maxAbs) {
      maxAbs = abs;
      worst = i;
    }
    if (abs > tol.atol + tol.rtol * Math.max(Math.abs(got[i]), Math.abs(want[i]))) {
      console.log(`    MISMATCH ${label}[${i}]: gpu=${got[i]} ref=${want[i]}`);
      return false;
    }
  }
  void worst;
  return true;
}

/** Forward-only parity for ops such as tokenLogProbs, which have no backward. */
async function forwardCase(
  gpu: WebGPUBackend,
  name: string,
  fwd: () => Tensor,
  tol: typeof FWD = FWD,
) {
  const refOut = fwd();
  const refData = refOut.data.slice();
  gpu.install();
  let ok = true;
  try {
    const gpuOut = fwd();
    await gpu.sync([gpuOut]);
    ok = compare(`${name}.out`, gpuOut.data, refData, tol) && ok;
  } finally {
    gpu.uninstall();
  }
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} ${name}`);
}

/** Reference pass, then the same call on the GPU, then element compare. */
async function opCase(
  gpu: WebGPUBackend,
  name: string,
  inputs: Tensor[],
  fwd: () => Tensor,
  tol: { fwd: typeof FWD; bwd: typeof BWD } = { fwd: FWD, bwd: BWD },
) {
  // Reference.
  for (const t of inputs) t.zeroGrad();
  const refOut = fwd();
  const rngR = mulberry32(0xbeef);
  const r = new Float32Array(refOut.data.length);
  for (let i = 0; i < r.length; i++) r[i] = refOut.data.length === 1 ? 1 : rngR() * 2 - 1;
  refOut.grad.set(r);
  refOut._backward();
  const refData = refOut.data.slice();
  const refGrads = inputs.map((t) => t.grad.slice());

  // GPU, identical call routed through the backend.
  for (const t of inputs) t.zeroGrad();
  gpu.install();
  let ok = true;
  try {
    const gpuOut = fwd();
    gpuOut.grad.set(r);
    gpu.seedGradFromHost(gpuOut);
    gpuOut._backward();
    await gpu.sync([gpuOut]);
    ok = compare(`${name}.out`, gpuOut.data, refData, tol.fwd) && ok;
    for (let k = 0; k < inputs.length; k++) {
      ok = compare(`${name}.dInput${k}`, inputs[k].grad, refGrads[k], tol.bwd) && ok;
    }
  } finally {
    gpu.uninstall();
  }
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} ${name}`);
}

/**
 * timestamp-query profiler smoke check: a profiled forward must attribute time
 * to the right op labels, with sane counts and no slot overflow. Numerics are
 * covered by every other case (profiling is a no-op on results); this only
 * guards the profiling plumbing. Skips cleanly when the device lacks the feature.
 */
async function profilerSmoke(gpu: WebGPUBackend) {
  if (!gpu.timestampSupported) {
    console.log("  skip timestamp-query profiler (feature unavailable)");
    return;
  }
  const x = randTensor([40, 48], mulberry32(5));
  const w = randTensor([40, 48], mulberry32(6));
  gpu.install();
  let ok = true;
  try {
    gpu.startProfile(); // no argument on purpose: the default must be a legal query-set size
    const y = silu(linear(x, w));
    await gpu.sync([y]);
    const { kernels, overflow } = gpu.stopProfile();
    const labels = new Set(kernels.map((k) => k.label));
    ok = kernels.length > 0 && labels.has("linear") && labels.has("silu") && !overflow &&
      kernels.every((k) => k.ms >= 0 && k.count > 0);
  } finally {
    gpu.uninstall();
  }
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} timestamp-query profiler (labels + times)`);
}

/**
 * Fused readout + chunked cross-entropy, against the dense path it replaces
 * (`crossEntropy(linear(...))`) rather than against its own reference twin: the whole
 * point of the op is that the two agree, and the dense side is already
 * finite-difference-validated. Widths cover a ragged final chunk, an exact
 * split and a single chunk wider than the vocab; the offset GEMM variants are
 * only exercised when there is more than one chunk. Row 1 is ignore-index.
 */
async function fusedCeParity(gpu: WebGPUBackend, weighted = false) {
  // The last shape is the one that exercises the offset GEMM the way a real run
  // does. Below it every span sits inside a single 64x64 block with a K loop of
  // one BK=16 step, so `blockRow`, `blockCol` and the K stride are all pinned at
  // their first value and a wrong offset cannot show. At T=130, V=200, chunk=70
  // there are three spans, NT spans 2 column blocks over 3 K-steps, NN runs 5
  // K-steps so `(gk + off)` crosses BK boundaries, and TN reaches `blockRow=64`
  // with a nonzero offset: the exact term whose parenthesization broke once.
  for (
    const [T, H, V, chunk] of [[4, 3, 9, 4], [8, 16, 40, 10], [6, 12, 32, 64], [130, 40, 200, 70]]
  ) {
    const targets = Array.from({ length: T }, (_, i) => (i === 1 ? -1 : (i * 7 + 3) % V));
    const mk = () => {
      const r = mulberry32(0xf00d);
      return { h: randTensor([T, H], r), w: randTensor([V, H], r) };
    };
    const c = mk();
    const weights = weighted
      ? Array.from({ length: T }, (_, i) => (i === 1 ? 0 : i % 2 === 0 ? 0.75 : -1.5))
      : undefined;
    const refLoss = crossEntropy(linear(c.h, c.w), targets, weights);
    backward(refLoss, 1);

    const g = mk();
    gpu.install();
    let ok = true;
    try {
      const loss = fusedCrossEntropy(g.h, g.w, targets, chunk, weights);
      backward(loss, 1);
      await gpu.sync([loss]);
      const dl = Math.abs(loss.data[0] - refLoss.data[0]);
      if (dl > 1e-3 + 1e-3 * Math.abs(refLoss.data[0])) {
        console.log(`    MISMATCH fusedCE loss: gpu=${loss.data[0]} ref=${refLoss.data[0]}`);
        ok = false;
      }
      ok = compare(`fusedCE.dHidden(chunk=${chunk})`, g.h.grad, c.h.grad, BWD) && ok;
      ok = compare(`fusedCE.dReadout(chunk=${chunk})`, g.w.grad, c.w.grad, BWD) && ok;
    } finally {
      gpu.uninstall();
    }
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} fused chunked CE vs dense${weighted ? " weighted" : ""} ` +
        `(T=${T} V=${V} chunk=${chunk})`,
    );
  }
}

/**
 * Force the 2-D workgroup-grid fold (flat per-element path): a dispatch with
 * more than MAX_WG workgroups in x overflows WebGPU's per-dimension cap, so the
 * backend splits it across (x, y) and each kernel rebuilds its flat index. Sized
 * just past the cap so the tail spills into a second grid row; every element
 * must be summed exactly once (no skipped tail, no double-count).
 */
async function flatOverflowGate(gpu: WebGPUBackend) {
  const n = MAX_WG * 256 + 777; // 65535*256 + 777 -> ceilDiv(n,256) = 65538 > cap
  const a = Tensor.zeros([n]);
  const b = Tensor.zeros([n]);
  for (let i = 0; i < n; i++) {
    a.data[i] = 1;
    b.data[i] = 2;
  }
  gpu.install();
  let ok = true;
  try {
    const y = add(a, b);
    await gpu.sync([y]);
    let bad = 0;
    for (let i = 0; i < n; i++) if (y.data[i] !== 3) bad++;
    ok = bad === 0;
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} dispatch 2-D fold, flat (add n=${n}, ${bad} wrong)`);
  } finally {
    gpu.uninstall();
  }
}

/** Finite differences straight against GPU forwards (samples a few elements). */
async function gpuMatmulFdCheck(gpu: WebGPUBackend) {
  const rng = mulberry32(31337);
  const x = randTensor([5, 7], rng);
  const w = randTensor([6, 7], rng);

  gpu.install();
  let bad = 0;
  try {
    const fwd = () => linear(x, w);
    const out0 = fwd();
    const rngR = mulberry32(0xbeef);
    const r = new Float32Array(out0.data.length);
    for (let i = 0; i < r.length; i++) r[i] = rngR() * 2 - 1;
    x.zeroGrad();
    w.zeroGrad();
    out0.grad.set(r);
    gpu.seedGradFromHost(out0);
    out0._backward();
    await gpu.sync([out0]);
    const analytic = [x.grad.slice(), w.grad.slice()];

    const evalLoss = async (): Promise<number> => {
      const out = fwd();
      await gpu.sync([out]);
      let s = 0;
      for (let i = 0; i < out.data.length; i++) s += out.data[i] * r[i];
      return s;
    };

    const eps = 1e-2;
    const tensors = [x, w];
    const pick = mulberry32(0xcafe);
    for (let k = 0; k < tensors.length; k++) {
      const t = tensors[k];
      for (let n = 0; n < 6; n++) {
        const i = Math.floor(pick() * t.data.length);
        const orig = t.data[i];
        const xp = Math.fround(orig + eps);
        const xm = Math.fround(orig - eps);
        t.data[i] = xp;
        gpu.uploadParams([t]);
        const lp = await evalLoss();
        t.data[i] = xm;
        gpu.uploadParams([t]);
        const lm = await evalLoss();
        t.data[i] = orig;
        gpu.uploadParams([t]);
        const fd = (lp - lm) / (xp - xm);
        const g = analytic[k][i];
        if (Math.abs(fd - g) > 2e-3 + 1.5e-2 * Math.max(Math.abs(fd), Math.abs(g))) {
          bad++;
          console.log(`    FD MISMATCH tensor#${k}[${i}]: analytic=${g} fd=${fd}`);
        }
      }
    }
  } finally {
    gpu.uninstall();
  }
  if (bad > 0) failures++;
  console.log(`  ${bad === 0 ? "ok " : "FAIL"} matmul finite-difference on GPU (12 sampled elems)`);
}

// A tiny mixed SWA/global config for the optimizer/schedule/clip parity tests.
// swaPattern 2 -> layer 0 sliding-window (local RoPE), layer 1 global (global
// RoPE), so both paths are exercised; slidingWindow == maxSeq so it never
// restricts here (gemma3ModelParity covers a genuinely-restricting window).
function microConfig(): Gemma3Config {
  return {
    arch: "gemma3",
    vocabSize: 50,
    hiddenSize: 32,
    nLayers: 2,
    nHeads: 4,
    nKVHeads: 2,
    headDim: 8,
    ffnDim: 64,
    ropeBase: 1_000_000,
    ropeBaseLocal: 10_000,
    rmsEps: 1e-6,
    maxSeq: 32,
    tieEmbeddings: true,
    slidingWindow: 32,
    swaPattern: 2,
  };
}

/**
 * Gemma3 whole-model parity: exercises the arch's distinctive path (sqrt(hidden)
 * embed scale, sandwich norms, GeGLU, per-layer SWA + local/global RoPE). The
 * config mixes SWA layers (0,1,3) with a global layer (2) and T > slidingWindow
 * so the window genuinely restricts, matching the windowed reference.
 */
async function gemma3ModelParity(gpu: WebGPUBackend) {
  const cfg: Gemma3Config = {
    arch: "gemma3",
    vocabSize: 50,
    hiddenSize: 32,
    nLayers: 4,
    nHeads: 4,
    nKVHeads: 2,
    headDim: 8,
    ffnDim: 64,
    ropeBase: 1_000_000,
    ropeBaseLocal: 10_000,
    rmsEps: 1e-6,
    maxSeq: 32,
    tieEmbeddings: true,
    slidingWindow: 5,
    swaPattern: 3,
  };
  const model = new Gemma3Model(cfg, mulberry32(5));
  const rng = mulberry32(11);
  const T = 14;
  const ids = Array.from({ length: T }, () => Math.floor(rng() * cfg.vocabSize));
  const targets = Array.from({ length: T }, () => Math.floor(rng() * cfg.vocabSize));
  const params = model.params();

  for (const p of params) p.zeroGrad();
  const refLogits = model.forward(ids);
  const refLoss = crossEntropy(refLogits, targets);
  backward(refLoss, 1);
  const refLogitsData = refLogits.data.slice();
  const refLossVal = refLoss.data[0];
  const refGrads = params.map((p) => p.grad.slice());

  for (const p of params) p.zeroGrad();
  gpu.install();
  let ok = true;
  try {
    const logits = model.forward(ids);
    const loss = crossEntropy(logits, targets);
    backward(loss, 1);
    await gpu.sync([logits, loss]);
    ok = compare("gemma3.logits", logits.data, refLogitsData, { atol: 5e-4, rtol: 1e-2 }) && ok;
    const lossAbs = Math.abs(loss.data[0] - refLossVal);
    if (lossAbs > 1e-3 + 1e-3 * Math.abs(refLossVal)) {
      console.log(`    MISMATCH loss: gpu=${loss.data[0]} ref=${refLossVal}`);
      ok = false;
    }
    for (let i = 0; i < params.length; i++) {
      ok = compare(`gemma3.dParam${i}`, params[i].grad, refGrads[i], BWD) && ok;
    }
  } finally {
    gpu.uninstall();
  }
  if (!ok) failures++;
  console.log(
    `  ${
      ok ? "ok " : "FAIL"
    } gemma3 model forward + full backward (${params.length} param tensors)`,
  );
}

/** Two micro-batches accumulated before one sync must match reference accumulation. */
async function accumulationParity(gpu: WebGPUBackend) {
  const cfg = microConfig();
  const model = new Gemma3Model(cfg, mulberry32(5));
  const rng = mulberry32(23);
  const T = 9;
  const batch = () => ({
    ids: Array.from({ length: T }, () => Math.floor(rng() * cfg.vocabSize)),
    targets: Array.from({ length: T }, () => Math.floor(rng() * cfg.vocabSize)),
  });
  const b0 = batch();
  const b1 = batch();
  const params = model.params();

  for (const p of params) p.zeroGrad();
  backward(crossEntropy(model.forward(b0.ids), b0.targets), 0.5);
  backward(crossEntropy(model.forward(b1.ids), b1.targets), 0.5);
  const refGrads = params.map((p) => p.grad.slice());

  for (const p of params) p.zeroGrad();
  gpu.install();
  let ok = true;
  try {
    backward(crossEntropy(model.forward(b0.ids), b0.targets), 0.5);
    backward(crossEntropy(model.forward(b1.ids), b1.targets), 0.5);
    await gpu.sync();
    for (let i = 0; i < params.length; i++) {
      ok = compare(`accum.dParam${i}`, params[i].grad, refGrads[i], BWD) && ok;
    }
  } finally {
    gpu.uninstall();
  }
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} gradient accumulation across 2 micro-batches`);
}

/**
 * reclaimTransients must not change the math. Freeing each micro-batch's
 * transient buffers mid-step (to cut peak VRAM so batch>=2 fits at long ctx)
 * only recycles pool buffers earlier, so an identical run with it off must
 * produce the same loss trajectory and the same final weights. batchPerStep 3
 * gives two reclaim boundaries per step. A grad-accumulation regression (freeing
 * a live param grad) or a dropped loss buffer would diverge here.
 */
async function reclaimTransientsParity(gpu: WebGPUBackend) {
  const cfg = microConfig();
  const steps = 4, seqLen = 8, batchPerStep = 3;
  const rngTok = mulberry32(0x5ec1);
  const tokens = Array.from({ length: 160 }, () => Math.floor(rngTok() * cfg.vocabSize));
  const hyper = { lr: 0.02, momentum: 0.95, aux: { lr: 3e-3, weightDecay: 0.0, clip: 1.0 } };

  const run = async (reclaimTransients: boolean, lossChunk = 0, recompute = false) => {
    setCheckpointing(recompute);
    const model = new Gemma3Model(cfg, mulberry32(5));
    const g = model.paramGroups();
    const hist = await trainLMGpuResident(model, gpu, {
      tokens,
      seqLen,
      steps,
      batchPerStep,
      optimizer: new MuonGpu(gpu, g.muon, g.aux, hyper),
      logEvery: 1,
      seed: 7,
      reclaimTransients,
      lossChunk,
    });
    setCheckpointing(false);
    return { hist, params: model.params() };
  };

  const off = await run(false);
  const on = await run(true);

  let ok = true;
  for (let i = 0; i < off.hist.length; i++) {
    const dl = Math.abs(on.hist[i].loss - off.hist[i].loss);
    if (dl > 1e-4 + 1e-4 * Math.abs(off.hist[i].loss)) {
      console.log(
        `    MISMATCH loss@step${off.hist[i].step}: on=${on.hist[i].loss} off=${off.hist[i].loss}`,
      );
      ok = false;
    }
  }
  for (let i = 0; i < off.params.length; i++) {
    ok = compare(`reclaim.param${i}`, on.params[i].data, off.params[i].data, BWD) && ok;
  }
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} reclaimTransients matches off ` +
      `(${steps} steps x ${batchPerStep} micro-batches)`,
  );
  // The fused loss holds its softmax statistics and chunk scratch as transients
  // from forward until backward reads them, and `--reclaim` returns transients
  // to the pool at every micro-batch boundary. That contract is a loop-level
  // property the op-level parity case above cannot reach, so drive it through
  // the same three-micro-batch loop: vocab 50 at chunk 16 gives four spans with
  // nonzero offsets and a ragged tail, and Gemma3's tied readout makes the
  // offset TN gemm accumulate into the same `tokenEmbd.grad` that `embedding`'s
  // backward writes.
  const chunkOff = await run(false, 16);
  const chunkOn = await run(true, 16);
  let cok = true;
  for (let i = 0; i < off.hist.length; i++) {
    for (const [tag, arm] of [["reclaim-off", chunkOff], ["reclaim-on", chunkOn]] as const) {
      const dl = Math.abs(arm.hist[i].loss - off.hist[i].loss);
      if (dl > 1e-3 + 1e-3 * Math.abs(off.hist[i].loss)) {
        console.log(
          `    MISMATCH chunked ${tag} loss@step${off.hist[i].step}: ` +
            `${arm.hist[i].loss} vs dense ${off.hist[i].loss}`,
        );
        cok = false;
      }
    }
  }
  // The pair that actually isolates reclaim: same kernels, same span order, same
  // dispatch order, only pool-recycling timing differs, so nothing reorders the
  // f32 reduction and this must hold as tightly as the dense pair above. The
  // comparisons against the dense baseline are the looser, separate claim that
  // chunking preserves the math at loop scale.
  for (let i = 0; i < chunkOff.hist.length; i++) {
    const dl = Math.abs(chunkOn.hist[i].loss - chunkOff.hist[i].loss);
    if (dl > 1e-4 + 1e-4 * Math.abs(chunkOff.hist[i].loss)) {
      console.log(
        `    MISMATCH chunked reclaim on/off loss@step${chunkOff.hist[i].step}: ` +
          `on=${chunkOn.hist[i].loss} off=${chunkOff.hist[i].loss}`,
      );
      cok = false;
    }
  }
  for (let i = 0; i < off.params.length; i++) {
    cok =
      compare(`chunkedReclaim.param${i}`, chunkOn.params[i].data, chunkOff.params[i].data, BWD) &&
      cok;
    cok = compare(`chunkedVsDense.param${i}`, chunkOff.params[i].data, off.params[i].data, BWD) &&
      cok;
  }
  if (!cok) failures++;
  console.log(
    `  ${cok ? "ok " : "FAIL"} chunked loss across reclaim boundaries ` +
      `(${steps} steps x ${batchPerStep} micro-batches, chunk 16 over vocab ${cfg.vocabSize})`,
  );

  // Recompute across the same boundaries. The loss must be BIT-identical, not
  // merely close: recompute is a deterministic replay of the same ops on the
  // same inputs, so unlike chunking it reorders nothing, and any drift at all
  // means a buffer moved under the replay. The memory side of the region
  // free-list is a separate claim and cannot be seen from here, since a
  // stranded buffer still produces correct numbers: recomputeMemoryGate.
  const rcOff = await run(false, 0, true);
  const rcOn = await run(true, 0, true);
  let rok = true;
  for (let i = 0; i < off.hist.length; i++) {
    for (const [tag, arm] of [["reclaim-off", rcOff], ["reclaim-on", rcOn]] as const) {
      if (arm.hist[i].loss !== off.hist[i].loss) {
        console.log(
          `    MISMATCH recompute ${tag} loss@step${off.hist[i].step}: ` +
            `${arm.hist[i].loss} vs dense ${off.hist[i].loss}`,
        );
        rok = false;
      }
    }
  }
  for (let i = 0; i < off.params.length; i++) {
    rok = compare(`recomputeReclaim.param${i}`, rcOn.params[i].data, off.params[i].data, BWD) &&
      rok;
  }
  if (!rok) failures++;
  console.log(
    `  ${rok ? "ok " : "FAIL"} recompute across reclaim boundaries ` +
      `(${steps} steps x ${batchPerStep} micro-batches, bit-identical loss)`,
  );
}

/**
 * The flash kernels on a device that grants only the WebGPU spec defaults, which
 * is what a browser or a plain `requestDevice()` hands out. `initWebGPU` asks for
 * the adapter's maxima, so every other check in this file runs on a device that
 * may be far more generous, and the limit that bites at long context is
 * invisible there: at T=3584 the pre-flash kernels needed a ~205 MB [Hq,T,T]
 * probs binding, over the default 128 MiB maxStorageBufferBindingSize, and
 * failed bind-group validation. Deno's wgpu DOES validate that one, so this is
 * a real gate for it. It is not a gate for workgroup storage, which wgpu does
 * not validate: tests/kernel-limits.ts covers that from the source instead.
 *
 * A reference comparison is far too slow at these shapes, so assert completion with no
 * device/validation error and finite, non-zero outputs and input gradients.
 */
async function specDefaultLimitsCheck(T: number, hd: number, why: string) {
  // oxlint-disable-next-line typescript/no-explicit-any
  const nav: any = (globalThis as any).navigator;
  const adapter = await nav?.gpu?.requestAdapter?.();
  if (!adapter) {
    console.log(`  SKIP spec-default-limits check (${why}): no WebGPU adapter`);
    return;
  }
  const device = await adapter.requestDevice(); // no requiredLimits: spec defaults
  const gpu2 = new WebGPUBackend(device, "spec-default-limits");
  gpu2.attnFlashMinT = 1; // force the flash path even at the small shape
  const Hq = 4, Hkv = 2;
  const rng = mulberry32(0xf1a5);
  const q = randTensor([T, Hq * hd], rng, 0.5);
  const k = randTensor([T, Hkv * hd], rng, 0.5);
  const v = randTensor([T, Hkv * hd], rng, 0.5);
  let ok = true;
  gpu2.install();
  try {
    device.pushErrorScope?.("validation");
    const out = attention(q, k, v, T, Hq, Hkv, hd);
    const rngR = mulberry32(0xbeef);
    for (let i = 0; i < out.grad.length; i++) out.grad[i] = rngR() * 2 - 1;
    gpu2.seedGradFromHost(out);
    out._backward();
    await gpu2.sync([out]);
    const err = await device.popErrorScope?.();
    if (err) {
      console.log(`    validation error: ${err.message}`);
      ok = false;
    }
    const arrays: [string, Float32Array][] = [
      ["out", out.data],
      ["dQ", q.grad],
      ["dK", k.grad],
      ["dV", v.grad],
    ];
    for (const [label, arr] of arrays) {
      let maxAbs = 0;
      let finite = true;
      for (let i = 0; i < arr.length; i++) {
        if (!Number.isFinite(arr[i])) {
          finite = false;
          break;
        }
        const a = Math.abs(arr[i]);
        if (a > maxAbs) maxAbs = a;
      }
      if (!finite || maxAbs === 0) {
        console.log(`    ${label}: finite=${finite} maxAbs=${maxAbs}`);
        ok = false;
      }
    }
  } finally {
    gpu2.destroy(); // uninstalls and frees its pooled buffers
  }
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} flash attention fwd+bwd @ T=${T}, hd=${hd} ` +
      `under spec-default limits (${why})`,
  );
}

async function main() {
  const gpu = await initWebGPU();
  const loadError = gpuRuntimeLoadError();
  if (loadError) {
    console.log(`FAIL: the WebGPU runtime did not load: ${loadError.message}`);
    process.exit(1);
  }
  if (!gpu) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      console.log("FAIL: no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP.");
      process.exit(1);
    }
    console.log("SKIP: no GPU adapter found, so there is nothing to compare against.");
    return;
  }
  console.log(`=== Kernel parity checks (adapter: ${gpu.adapterName}) ===\n`);
  const rng = mulberry32(1234);

  // 1. matmul / linear: including a multi-tile case with non-multiple-of-16 dims.
  {
    const x = randTensor([5, 7], rng);
    const w = randTensor([6, 7], rng);
    await opCase(gpu, "linear (5x7 · 6x7ᵀ)", [x, w], () => linear(x, w));
  }
  {
    const x = randTensor([33, 48], rng);
    const w = randTensor([37, 48], rng);
    await opCase(gpu, "linear (33x48 · 37x48ᵀ, tiled)", [x, w], () => linear(x, w));
  }
  {
    // Straddles the register-tiled block dims (BM=BN=64, BK=16) in all three
    // axes with remainders: 2 row-blocks + tail, 2 col-blocks + tail, and a K
    // that is 5 full BK steps plus a 3-deep tail, so the ragged K arrives after
    // several steps have already accumulated into the register tile.
    const x = randTensor([70, 83], rng);
    const w = randTensor([75, 83], rng);
    await opCase(gpu, "linear (70x83 · 75x83ᵀ, multi-block, ragged K)", [x, w], () => linear(x, w));
  }
  await gpuMatmulFdCheck(gpu);
  await profilerSmoke(gpu);
  writableAliasGate(gpu);
  await aliasedBinaryOpParity(gpu);
  await targetRangeGate(gpu);
  await allIgnoredGate(gpu);
  await fusedCeParity(gpu);
  await fusedCeParity(gpu, true);
  await recomputeModelParity(gpu);
  await loraModelParity(gpu);
  await recomputeMemoryGate();
  await evalFreezeGate();
  await generateFreezeGate();
  await residentReadbackGate();
  await probeReadbackGate();
  await frozenClearGate();
  await forwardOnlyClearGate();
  await clearRearmPredicateGate();
  await flatOverflowGate(gpu);
  {
    // Row-per-workgroup 2-D fold: rmsNormHeads with rows = T*H past the cap.
    const T = 8200, H = 8, hd = 4; // rows = 65600 > MAX_WG (65535)
    const x = randTensor([T, H * hd], rng);
    const w = Tensor.zeros([hd], true);
    for (let i = 0; i < hd; i++) w.data[i] = 1 + 0.3 * randn(rng);
    await opCase(
      gpu,
      "dispatch 2-D fold, rows (rmsNormHeads rows=65600)",
      [x, w],
      () => rmsNormHeads(x, w, T, H, hd, 1e-6),
    );
  }

  // 2. elementwise
  {
    const a = randTensor([4, 6], rng);
    const b = randTensor([4, 6], rng);
    await opCase(gpu, "add", [a, b], () => add(a, b));
  }
  {
    const a = randTensor([4, 6], rng);
    const b = randTensor([4, 6], rng);
    await opCase(gpu, "mul", [a, b], () => mul(a, b));
  }
  {
    const x = randTensor([5, 7], rng, 1.5);
    await opCase(gpu, "silu", [x], () => silu(x));
  }
  {
    const x = randTensor([5, 7], rng, 1.5);
    await opCase(gpu, "gelu", [x], () => gelu(x));
  }
  {
    // WGSL leaves tanh's accuracy to the implementation, and Windows CI's
    // D3D12 adapter (WARP, software) returned tanh(4.99) = 1.0048: gelu(3.80)
    // came out larger than 3.80. The random case above caught it only by luck
    // of an input near 3.8, inside its loose tolerance by 20%. At x = -3.8 the
    // old kernel also failed here on Metal, whose tanh is fine: 1 + tanh(u) is
    // 9.3e-5 there, a difference of two numbers near 1 (TANH_PARTS in wgsl.ts).
    // The inputs cover 0, tiny |u|, that bend, and |u| large enough that exp(2u)
    // overflows f32 (x = ±50 gives |u| ~ 4500).
    const v = [0, 1e-4, -1e-4, 3.8, -3.8, 10, -10, 50, -50, 100, -100];
    const x = Tensor.zeros([v.length], true);
    x.data.set(v);
    const tight = { atol: 1e-7, rtol: 1e-5 };
    await opCase(gpu, "gelu at tiny and large |x|", [x], () => gelu(x), {
      fwd: tight,
      bwd: tight,
    });
  }
  {
    const x = randTensor([4, 6], rng);
    await opCase(gpu, "scale", [x], () => scale(x, 2.5));
  }

  // 3. reductions
  {
    const x = randTensor([4, 40], rng);
    const w = Tensor.zeros([40], true);
    for (let i = 0; i < 40; i++) w.data[i] = 1 + 0.3 * randn(rng);
    await opCase(gpu, "rmsNorm", [x, w], () => rmsNorm(x, w, 1e-6));
  }
  {
    const T = 3, H = 2, hd = 8;
    const x = randTensor([T, H * hd], rng);
    const w = Tensor.zeros([hd], true);
    for (let i = 0; i < hd; i++) w.data[i] = 1 + 0.3 * randn(rng);
    await opCase(gpu, "rmsNormHeads", [x, w], () => rmsNormHeads(x, w, T, H, hd, 1e-6));
  }

  // 4. embedding, rope, attention, crossEntropy
  {
    const w = randTensor([7, 4], rng);
    const ids = [0, 3, 3, 6, 1, 3];
    await opCase(gpu, "embedding", [w], () => embedding(w, ids));
  }
  {
    const T = 4, H = 2, hd = 6;
    const x = randTensor([T, H * hd], rng);
    await opCase(gpu, "rope", [x], () => rope(x, T, H, hd, 10000));
    await opCase(gpu, "rope(posOffset=5)", [x], () => rope(x, T, H, hd, 10000, 5));
  }
  {
    const T = 6, Hq = 4, Hkv = 2, hd = 8;
    const q = randTensor([T, Hq * hd], rng);
    const k = randTensor([T, Hkv * hd], rng);
    const v = randTensor([T, Hkv * hd], rng);
    await opCase(gpu, "attention(GQA)", [q, k, v], () => attention(q, k, v, T, Hq, Hkv, hd));
  }
  {
    const T = 5, V = 17;
    const logits = randTensor([T, V], rng);
    const targets = [2, 7, 2, 0, 16];
    await opCase(gpu, "crossEntropy", [logits], () => crossEntropy(logits, targets));
  }
  {
    // A target ~90 logits behind the maximum, the shape the suite was blind to: the reference used to clamp such a row at -log(1e-12) = 27.63
    // while the GPU computed it exactly, and every existing case produces losses
    // of 2 to 10, nowhere near the clamp. Both sides now agree at the true value.
    // This pins MAGNITUDE, not precision: `compare`'s budget at a loss of 76.5 is
    // 0.153, while the clamp it guards sits 48.87 away. Its gradient half is
    // degenerate too: the target probabilities are 4.1e-41 and 8.8e-27, so dInput
    // is +-0.5 and zeros on both sides. Do not count this as gradient coverage.
    const V = 4;
    const logits = new Tensor(Float32Array.from([90, 0, 0, -3, 60, 1, 0, 0]), [2, V], true);
    const targets = [3, 2];
    await opCase(
      gpu,
      "crossEntropy (target far behind)",
      [logits],
      () => crossEntropy(logits, targets),
    );
  }
  {
    // A KEPT row that pads. Every other zero-weight teacher entry in this suite
    // sits in an IGNORED row, where both implementations return before the loop,
    // so the zero-weight skip on either side was never executed by anything.
    // Finite rather than -Infinity on purpose: this kernel seeds its running
    // maximum with -3.0e38 rather than -inf precisely to avoid depending on
    // infinity semantics on the device. The limit that follows is worth stating:
    // for a finite pad the skip is behaviour-preserving, so removing it does NOT
    // fail this case. What this pins is that the two implementations agree on a
    // padded row at all; the skip's actual purpose is pinned on the reference side, in
    // `softCE skips a zero pad` in tests/gradcheck.ts.
    const V = 5, K = 3;
    const logits = randTensor([2, V], mulberry32(77));
    const ids = [3, 0, 2, 1, 4, 0];
    const probs = [0.7, 0.3, 0.0, 0.5, 0.5, 0.0];
    await opCase(
      gpu,
      "softCrossEntropy (zero-weight pad)",
      [logits],
      () => softCrossEntropy(logits, ids, probs, K),
    );
  }
  {
    // Ignore-index (-1) = assistant-only loss masking: masked rows contribute
    // no loss and no gradient; the mean is over kept rows. GPU must match it.
    const T = 8, V = 17;
    const logits = randTensor([T, V], rng);
    const targets = [-1, 3, -1, 11, 0, -1, 16, 5];
    await opCase(gpu, "crossEntropy (ignore-index)", [logits], () => crossEntropy(logits, targets));
  }
  {
    // V wider than the cross-entropy workgroup (256): every lane strides its row
    // several times, which is the loop the one-thread-per-row kernel never had.
    // The V=17 cases above enter it exactly once, so they cannot see a stride bug.
    const T = 3, V = 1000;
    const logits = randTensor([T, V], rng);
    const targets = [617, 0, 999];
    await opCase(
      gpu,
      "crossEntropy (V > workgroup)",
      [logits],
      () => crossEntropy(logits, targets),
    );
  }
  {
    const T = 5, V = 17;
    const logits = randTensor([T, V], rng);
    const targets = [2, -1, 7, 0, 16];
    const weights = [0.5, 99, -2, 0, 3];
    await opCase(
      gpu,
      "crossEntropy (weights + ignore-index)",
      [logits],
      () => crossEntropy(logits, targets, weights),
    );
  }
  {
    // The wide row exercises the strided weighted backward as well as the
    // workgroup reduction, not just the small single-pass case above.
    const T = 3, V = 1000;
    const logits = randTensor([T, V], rng);
    const targets = [617, -1, 999];
    const weights = [1, 50, -0.5];
    await opCase(
      gpu,
      "crossEntropy (weights, V > workgroup)",
      [logits],
      () => crossEntropy(logits, targets, weights),
    );
  }
  {
    const T = 5, V = 17;
    const logits = randTensor([T, V], rng);
    const targets = [2, -1, 7, 0, 16];
    await forwardCase(gpu, "tokenLogProbs", () => tokenLogProbs(logits, targets));
  }
  {
    const T = 3, V = 1000;
    const logits = randTensor([T, V], rng);
    const targets = [617, -1, 999];
    await forwardCase(gpu, "tokenLogProbs (V > workgroup)", () => tokenLogProbs(logits, targets));
  }
  {
    const T = 4, H = 3, V = 9;
    const targets = [2, -1, 5, 0];
    for (const chunk of [4, 3, 20]) {
      const hidden = randTensor([T, H], rng);
      const w = randTensor([V, H], rng);
      await forwardCase(
        gpu,
        `fusedTokenLogProbs(chunk=${chunk})`,
        () => fusedTokenLogProbs(hidden, w, targets, chunk),
      );
    }
  }
  {
    // Soft-target CE (Phase B KL anchor): normalized row, truncated top-k row
    // (mass < 1), ignored row, and a row with a duplicate teacher id: the case
    // that would race if the sparse backward ran one thread per teacher entry.
    const T = 4, V = 17, K = 3;
    const logits = randTensor([T, V], rng);
    const ids = [3, 9, 16, 0, 5, 11, -1, 0, 0, 7, 7, 2];
    const q = [0.5, 0.3, 0.2, 0.4, 0.2, 0.1, 0.0, 0.0, 0.0, 0.25, 0.25, 0.5];
    await opCase(gpu, "softCrossEntropy", [logits], () => softCrossEntropy(logits, ids, q, K));
  }
  {
    // The same wide-row case for the soft-target path, which has its own strided
    // loops and its own mass·log(Σ) loss form.
    const T = 3, V = 1000, K = 2;
    const logits = randTensor([T, V], rng);
    const ids = [617, 0, 999, 12, -1, 0];
    const q = [0.6, 0.4, 0.3, 0.2, 0.0, 0.0];
    await opCase(
      gpu,
      "softCrossEntropy (V > workgroup)",
      [logits],
      () => softCrossEntropy(logits, ids, q, K),
    );
  }

  // 5. graph-level
  await gemma3ModelParity(gpu);
  await accumulationParity(gpu);
  await reclaimTransientsParity(gpu);
  await checkpointCadence(gpu);

  // 6. Attention kernels (appended by the tiling task):
  //    (a) Materialized path at small T (T < attnFlashMinT): non-multiples of
  //        tile size, both head dims, both GQA group sizes.
  //    (b) Flash path forced at the same T by temporarily lowering attnFlashMinT
  //        to 1: proves the flash kernels correct at small T without changing
  //        the production threshold.
  //    (c) Backward-heavy case that exercises srcAttnBwdDkv's GQA head-group loop.
  //    (d) Large-T functional check under spec-default device limits.
  // Head dims cover all three lanes of the flash kernels' vec4 codegen: hd=6/12
  // are not multiples of 4 or leave an odd vec4 count (scalar fallback and the
  // single-chain dQ/dV loop), hd=64 is the shape every published checkpoint uses.
  const flashCases: [number, number, number, number, string][] = [
    [67, 4, 2, 6, "T=67, hd=6, group=2"],
    [67, 2, 2, 32, "T=67, hd=32, group=1"],
    [130, 4, 2, 32, "T=130, hd=32, group=2"],
    [130, 3, 3, 6, "T=130, hd=6, group=1"],
    [193, 4, 1, 24, "T=193, hd=24, group=4"],
    [130, 4, 2, 12, "T=130, hd=12, group=2"],
    [130, 4, 2, 64, "T=130, hd=64, group=2"],
  ];
  for (const [T, Hq, Hkv, hd, label] of flashCases) {
    const q = randTensor([T, Hq * hd], rng);
    const k = randTensor([T, Hkv * hd], rng);
    const v = randTensor([T, Hkv * hd], rng);
    // Materialized path (default threshold keeps T < 2048 on the old kernels).
    await opCase(
      gpu,
      `attention(${label}) mat`,
      [q, k, v],
      () => attention(q, k, v, T, Hq, Hkv, hd),
    );
    // Flash path forced: same inputs, just the kernel path changes.
    gpu.attnFlashMinT = 1;
    await opCase(
      gpu,
      `attention(${label}) flash`,
      [q, k, v],
      () => attention(q, k, v, T, Hq, Hkv, hd),
    );
    gpu.attnFlashMinT = 2048;
  }

  //    (e) Sliding-window attention (Gemma3 SWA layers): each query t attends
  //        keys [t-W+1, t]. Window chosen < T (and not tile-aligned) so it
  //        genuinely restricts. Both paths must match the windowed ref.
  const windowCases: [number, number, number, number, number, string][] = [
    [193, 4, 2, 24, 48, "T=193, hd=24, group=2, W=48"],
    [130, 3, 3, 6, 40, "T=130, hd=6, group=1, W=40"],
    [67, 4, 2, 32, 20, "T=67, hd=32, group=2, W=20"],
    [193, 4, 2, 64, 48, "T=193, hd=64, group=2, W=48"],
  ];
  for (const [T, Hq, Hkv, hd, W, label] of windowCases) {
    const q = randTensor([T, Hq * hd], rng);
    const k = randTensor([T, Hkv * hd], rng);
    const v = randTensor([T, Hkv * hd], rng);
    await opCase(
      gpu,
      `attention(${label}) mat`,
      [q, k, v],
      () => attention(q, k, v, T, Hq, Hkv, hd, W),
    );
    gpu.attnFlashMinT = 1;
    await opCase(
      gpu,
      `attention(${label}) flash`,
      [q, k, v],
      () => attention(q, k, v, T, Hq, Hkv, hd, W),
    );
    gpu.attnFlashMinT = 2048;
  }

  //    (f) k and v as ONE tensor. The flash dK/dV kernel cannot bind that one
  //        gradient as both DK and DV (WebGPU section 14.1, see
  //        aliasedBinaryOpParity), so it takes the kvShared variant; the
  //        materialized path writes dK and dV in separate dispatches.
  const sharedKvCases: [number, number, number, number, string][] = [
    [67, 4, 2, 6, "T=67, hd=6, group=2"],
    [130, 4, 2, 64, "T=130, hd=64, group=2"],
  ];
  for (const [T, Hq, Hkv, hd, label] of sharedKvCases) {
    const q = randTensor([T, Hq * hd], rng);
    const k = randTensor([T, Hkv * hd], rng);
    await opCase(
      gpu,
      `attention(q, k, k; ${label}) mat`,
      [q, k],
      () => attention(q, k, k, T, Hq, Hkv, hd),
    );
    gpu.attnFlashMinT = 1;
    await opCase(
      gpu,
      `attention(q, k, k; ${label}) flash`,
      [q, k],
      () => attention(q, k, k, T, Hq, Hkv, hd),
    );
    gpu.attnFlashMinT = 2048;
  }

  // hd=64 is the head size every published checkpoint trains at and had no
  // coverage at all. Note this pair checks that the kernels RUN at these shapes,
  // not that they respect the limits: Deno's wgpu does not enforce
  // maxComputeWorkgroupStorageSize at pipeline creation (probed: it accepted a
  // 16640-byte shader on a device granting 16384). tests/kernel-limits.ts is
  // what actually gates the footprint, by reading the emitted WGSL.
  await specDefaultLimitsCheck(3584, 32, "long-context storage binding");
  await specDefaultLimitsCheck(130, 64, "the published head size");

  // 7. GPU-resident Muon optimizer (src/backend/muon-gpu.ts): Newton–Schulz
  //    kernel parity, momentum-buffer persistence across steps, and the
  //    whole-trajectory parity against the reference Muon.
  await newtonSchulzParity(gpu);
  await muonMomentumPersistence(gpu);
  await adamwGpuParity(gpu);
  await gradRankSketchProjectedLiftParity(gpu);
  await gradRankRowAdamParity(gpu);
  await muonTrajectoryParity(gpu);
  await wsdScheduleParity(gpu);
  await qkClipTrajectoryParity(gpu);

  // 8. A sync() that stages nothing recycles every transient with no fence.
  await recycleReuseGate(gpu);

  console.log(
    failures === 0 ? "\n=== all parity checks passed ===" : `\n=== ${failures} FAILURES ===`,
  );
  if (failures > 0) process.exit(1);
}

main().catch((e) => {
  console.error("PARITY FAILED:", e);
  process.exit(1);
});

// --- GPU-resident Muon cases (called at the end of main; declarations hoist) -----

/**
 * GPU vs reference newtonSchulz() on random matrices covering m<n, m>n (transpose
 * path), m=n, and non-multiple-of-16 dims (GEMM edge tiles). Tolerance: BWD.
 * Five quintic iterations chain ~15 order-dependent f32 reductions: deeper
 * than any single backward kernel, but NS is contractive toward the
 * orthogonal manifold, so divergence stays small (measured max |Δ| ≈ 7e-7
 * on these cases); BWD holds with >1000x margin.
 */
async function newtonSchulzParity(gpu: WebGPUBackend) {
  const rng = mulberry32(0x5eed);
  const cases: [number, number][] = [[5, 9], [24, 17], [33, 33], [16, 64]];
  let ok = true;
  for (const [m, n] of cases) {
    const g = new Float32Array(m * n);
    for (let i = 0; i < g.length; i++) g[i] = randn(rng) * 0.8;
    const want = newtonSchulz(g, m, n, 5);
    const got = await newtonSchulzGpu(gpu, g, m, n, 5);
    ok = compare(`ns(${m}x${n})`, got, want, BWD) && ok;
  }
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} newtonSchulz GPU parity (m<n, m>n, m=n, odd dims)`);
}

/**
 * Two consecutive optimizer steps with different grads must match the reference
 * two-step result: catches momentum buffers that are zeroed, recycled, or
 * left dirty between steps (a fresh buf in step 2 shifts the result far
 * beyond tolerance). BWD tolerance for the same reasons as newtonSchulzParity
 * (measured max |Δ| ≈ 6e-8: the lr·ortho update is small next to the weights).
 */
async function muonMomentumPersistence(gpu: WebGPUBackend) {
  const rng = mulberry32(0xabcd);
  const shape = [24, 17]; // flip path + non-multiple-of-16 dims
  const size = 24 * 17;
  const base = new Float32Array(size);
  const g1 = new Float32Array(size);
  const g2 = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    base[i] = randn(rng) * 0.5;
    g1[i] = randn(rng) * 0.1;
    g2[i] = randn(rng) * 0.1;
  }
  const hyper = { lr: 0.02, momentum: 0.95, aux: { lr: 1e-3 } };

  const pc = new Tensor(base.slice(), shape, true);
  const refOpt = new Muon([pc], [], hyper);
  pc.grad.set(g1);
  refOpt.step();
  pc.grad.set(g2);
  refOpt.step();

  const pg = new Tensor(base.slice(), shape, true);
  const gpuOpt = new MuonGpu(gpu, [pg], [], hyper);
  for (const g of [g1, g2]) {
    // seedGradFromHost stands in for a backward pass: it flushes the pending
    // grad clears first, so the write lands after them in queue order.
    pg.grad.set(g);
    gpu.seedGradFromHost(pg);
    gpuOpt.recordStep();
    await gpu.sync();
  }
  await gpuOpt.syncWeightsToHost();

  const ok = compare("muon2step.w", pg.data, pc.data, BWD);
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} Muon momentum persistence across 2 optimizer steps`);
}

/**
 * GPU AdamW (adamw-gpu.ts) vs the reference AdamW over 3 steps on a 2-D param and a 1-D
 * param, with grads sized so the global grad-norm clip TRIGGERS on step 1
 * (norm > clip, scale < 1) and relaxes below clip by step 3: exercising both
 * branches of the on-device reduction plus moment persistence and bias
 * correction. Moments live in device state buffers; grads are seeded per step
 * (seedGradFromHost stands in for a backward, overwriting the device grad).
 * BWD tolerance: the clip reduction sums in tree order vs the reference's sequential
 * order, and 3 Adam steps compound that, but it stays well under 1e-3.
 */
async function adamwGpuParity(gpu: WebGPUBackend) {
  const rng = mulberry32(0x4d4d);
  const shapes = [[12, 8], [5]];
  const opts = { lr: 5e-3, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0.01, clip: 1.0 };
  // Grad magnitudes: step 0 large (norm >> clip), then shrinking past the clip.
  const gradScale = [0.5, 0.05, 0.01];

  const bases = shapes.map((s) => {
    const n = s.reduce((a, b) => a * b, 1);
    const b = new Float32Array(n);
    for (let i = 0; i < n; i++) b[i] = randn(rng) * 0.3;
    return b;
  });
  const grads = gradScale.map((gs) =>
    shapes.map((s) => {
      const n = s.reduce((a, b) => a * b, 1);
      const g = new Float32Array(n);
      for (let i = 0; i < n; i++) g[i] = randn(rng) * gs;
      return g;
    })
  );

  // Reference.
  const refParams = shapes.map((s, i) => new Tensor(bases[i].slice(), s, true));
  const refOpt = new AdamW(refParams, opts);
  for (let step = 0; step < gradScale.length; step++) {
    for (let i = 0; i < refParams.length; i++) refParams[i].grad.set(grads[step][i]);
    refOpt.step();
  }

  // GPU.
  const gpuParams = shapes.map((s, i) => new Tensor(bases[i].slice(), s, true));
  const gpuOpt = new AdamWGpu(gpu, gpuParams, opts);
  // The pre-clip global norm the step line prints (#147): read after the step,
  // it must be the norm of the grads that step clipped, on both clip branches.
  const norms: [number | null, number][] = [];
  for (let step = 0; step < gradScale.length; step++) {
    for (let i = 0; i < gpuParams.length; i++) {
      gpuParams[i].grad.set(grads[step][i]);
      gpu.seedGradFromHost(gpuParams[i]);
    }
    gpuOpt.recordStep();
    await gpu.sync();
    let ssq = 0;
    for (const g of grads[step]) for (const x of g) ssq += x * x;
    norms.push([await gpuOpt.gradNorm?.() ?? null, Math.sqrt(ssq)]);
  }
  await gpuOpt.syncWeightsToHost();

  const normsOk = norms.every(([got, want]) => got !== null && Math.abs(got - want) <= 1e-5 * want);
  if (!normsOk) failures++;
  console.log(
    `  ${normsOk ? "ok " : "FAIL"} GPU AdamW grad norm after each step is the norm it clipped  ` +
      norms.map(([g, w]) => `${g}/${w.toPrecision(6)}`).join(" "),
  );

  let ok = true;
  for (let i = 0; i < refParams.length; i++) {
    ok = compare(`adamwGpu.p${i}`, gpuParams[i].data, refParams[i].data, BWD) && ok;
  }
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} GPU AdamW vs reference (3 steps, grad-norm clip triggers)`);
}

/** Sketch, projected-gradient, and lift parity for the --grad-rank path. */
async function gradRankSketchProjectedLiftParity(gpu: WebGPUBackend) {
  const rng = mulberry32(0x58ae);
  const mk = (a: Float32Array) => {
    const b = gpu.createStateBuffer(Math.max(1, a.length) * 4);
    gpu.writeStateBuffer(b, a);
    return b;
  };
  let ok = true;

  {
    const tokens = 5, inDim = 7, rank = 3;
    const omega = randTensor([rank, tokens], rng).data;
    const x = randTensor([tokens, inDim], rng).data;
    const initial = randTensor([rank, inDim], rng, 0.1).data;
    const want = initial.slice();
    sketchAccumulateHost(omega, x, want, rank, inDim, tokens);
    const sBuf = mk(initial);
    sketchAccumulateGpu(gpu, mk(omega), mk(x), sBuf, rank, inDim, tokens);
    ok = compare("gradRankSketch", await gpu.readStateBuffer(sBuf, initial.length), want, FWD) &&
      ok;
  }

  {
    const tokens = 5, outDim = 4, inDim = 7, rank = 3;
    const x = randTensor([tokens, inDim], rng).data;
    const dy = randTensor([tokens, outDim], rng).data;
    const S = randTensor([rank, inDim], rng).data;
    const Q = fitBasisHost(S, rank, inDim, mulberry32(0x59));
    const dense = new Float32Array(outDim * inDim);
    for (let o = 0; o < outDim; o++) {
      for (let i = 0; i < inDim; i++) {
        let acc = 0;
        for (let t = 0; t < tokens; t++) acc += dy[t * outDim + o] * x[t * inDim + i];
        dense[o * inDim + i] = acc;
      }
    }
    const projected = projectGradHost(dense, outDim, inDim, Q, rank);
    const initial = randTensor([outDim, rank], rng, 0.1).data;
    const want = initial.slice();
    for (let i = 0; i < want.length; i++) want[i] += 2 * projected[i];
    const gBuf = mk(initial), xqBuf = mk(new Float32Array(tokens * rank));
    const xBuf = mk(x), dyBuf = mk(dy), qBuf = mk(Q);
    projectedGradientGpu(gpu, xBuf, dyBuf, qBuf, gBuf, xqBuf, outDim, inDim, rank, tokens);
    projectedGradientGpu(gpu, xBuf, dyBuf, qBuf, gBuf, xqBuf, outDim, inDim, rank, tokens);
    ok = compare(
      "gradRankProjectedGradient",
      await gpu.readStateBuffer(gBuf, initial.length),
      want,
      BWD,
    ) && ok;
  }

  {
    const outDim = 3, inDim = 5, rank = 2;
    const W = randTensor([outDim, inDim], rng).data;
    const U = randTensor([outDim, rank], rng).data;
    const Q = randTensor([rank, inDim], rng).data;
    const want = W.slice();
    liftUpdateHost(want, U, Q, outDim, inDim, rank);
    const wBuf = mk(W);
    gpu.prepareGemm("NN", true, outDim, inDim, rank, mk(U), mk(Q), wBuf)();
    ok = compare("gradRankLift", await gpu.readStateBuffer(wBuf, W.length), want, FWD) && ok;
  }

  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} grad-rank sketch, projected gradient, and lift GPU parity`);
}

/** The one new WGSL kernel in --grad-rank: row-wise Adam in the projected basis. */
async function gradRankRowAdamParity(gpu: WebGPUBackend) {
  const rng = mulberry32(0x57ad);
  const outDim = 2, rank = 3, inDim = 5, t = 3;
  const beta1 = 0.9, beta2 = 0.95, eps = 1e-8, lr = 0.01, clipScale = 0.7;
  const G = randTensor([outDim, rank], rng).data;
  const M = randTensor([outDim, rank], rng, 0.1).data;
  const v = randTensor([outDim], rng, 0.1).data;
  const U = new Float32Array(outDim * rank);
  const hyp = Float32Array.of(lr, 1 - Math.pow(beta1, t), 1 - Math.pow(beta2, t));
  const scale = Float32Array.of(clipScale);
  const mk = (a: Float32Array) => {
    const b = gpu.createStateBuffer(a.length * 4);
    gpu.writeStateBuffer(b, a);
    return b;
  };
  const gBuf = mk(G), mBuf = mk(M), vBuf = mk(v), uBuf = mk(U);
  const hypBuf = mk(hyp), scaleBuf = mk(scale);
  const grid = grid2D(outDim);
  const dispatch = gpu.prepareDispatch(
    srcRowAdamState(outDim, rank, inDim, beta1, beta2, eps),
    [gBuf, mBuf, vBuf, uBuf, hypBuf, scaleBuf],
    grid.x,
    grid.y,
    "gradrank-row-adam",
  );
  dispatch();
  await gpu.sync();
  const want = rowAdamStateHost(G, M, v, {
    outDim,
    inDim,
    rank,
    t,
    lr,
    clipScale,
    beta1,
    beta2,
    eps,
  });
  const ok = compare("gradRankRowAdam.M", await gpu.readStateBuffer(mBuf, M.length), want.M, BWD) &&
    compare("gradRankRowAdam.v", await gpu.readStateBuffer(vBuf, v.length), want.v, BWD) &&
    compare("gradRankRowAdam.U", await gpu.readStateBuffer(uBuf, U.length), want.U, BWD);
  if (!ok) failures++;
  console.log(`  ${ok ? "ok " : "FAIL"} grad-rank row-wise Adam GPU parity`);
}

/**
 * The trajectory gate: same seeds, same batches (trainLM and trainLMGpuResident
 * make identical rng calls), 4 full optimizer steps: reference Muon trajectory vs
 * the GPU-resident optimizer. Losses per step and every final weight tensor
 * must agree. Tolerances: each step feeds fwd/bwd f32 divergence (~BWD-sized)
 * through Newton–Schulz into the weights, compounding per step; measured over
 * 4 steps: max loss |Δ| ≈ 4e-7, max weight |Δ| ≈ 4e-7, so the BWD-scale
 * bounds hold with orders of magnitude to spare.
 */
async function muonTrajectoryParity(gpu: WebGPUBackend) {
  const cfg = microConfig();
  const steps = 4, seqLen = 8, batchPerStep = 2;
  const rngTok = mulberry32(0x70cc);
  const tokens = Array.from({ length: 160 }, () => Math.floor(rngTok() * cfg.vocabSize));
  const hyper = { lr: 0.02, momentum: 0.95, aux: { lr: 3e-3, weightDecay: 0.0, clip: 1.0 } };

  const refModel = new Gemma3Model(cfg, mulberry32(5));
  const cg = refModel.paramGroups();
  const refHist = trainLM(refModel, {
    tokens,
    seqLen,
    steps,
    batchPerStep,
    optimizer: new Muon(cg.muon, cg.aux, hyper),
    logEvery: 1,
    seed: 7,
  });

  const gpuModel = new Gemma3Model(cfg, mulberry32(5));
  const gg = gpuModel.paramGroups();
  const logged: unknown[] = [];
  const gpuHist = await trainLMGpuResident(gpuModel, gpu, {
    tokens,
    seqLen,
    steps,
    batchPerStep,
    optimizer: new MuonGpu(gpu, gg.muon, gg.aux, hyper),
    logEvery: 1,
    seed: 7,
    onLog: (_step, _loss, run) => logged.push(run?.auxGradNorm),
  });

  let ok = true;
  // The aux group's grad norm reaches every printed step (clip is on here).
  if (logged.length !== steps || !logged.every((g) => typeof g === "number" && g > 0)) {
    console.log(`    aux grad norms passed to onLog: ${JSON.stringify(logged)}`);
    ok = false;
  }
  if (gpuHist.length !== refHist.length) {
    console.log(`    history length ${gpuHist.length} != ${refHist.length}`);
    ok = false;
  }
  for (let i = 0; i < Math.min(refHist.length, gpuHist.length); i++) {
    const dl = Math.abs(gpuHist[i].loss - refHist[i].loss);
    if (dl > 1e-3 + 1e-3 * Math.abs(refHist[i].loss)) {
      console.log(
        `    MISMATCH loss@step${refHist[i].step}: gpu=${gpuHist[i].loss} ref=${refHist[i].loss}`,
      );
      ok = false;
    }
  }
  const refParams = refModel.params();
  const gpuParams = gpuModel.params();
  for (let i = 0; i < refParams.length; i++) {
    ok = compare(`muonTraj.param${i}`, gpuParams[i].data, refParams[i].data, BWD) && ok;
  }
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} Muon GPU training trajectory (${steps} steps, ` +
      `${refParams.length} weight tensors)`,
  );
}

/**
 * Same as muonTrajectoryParity but with a WSD schedule driving a DISTINCT lr
 * every step (warmup 2 → cooldown 2, floor 0.1: multipliers 0.5, 1, 0.55, 0.1).
 * This is the gate for the dynamic-lr path: MuonGpu now reads lr from a device
 * buffer that setLrScale() rewrites each step, and the reference Muon scales its base
 * lr in host arrays: the two must still track to BWD tolerance. A regression
 * where the GPU lr write is mis-ordered relative to the apply dispatch, or the
 * buffer isn't actually read, shows up here as trajectory divergence.
 */
async function wsdScheduleParity(gpu: WebGPUBackend) {
  const cfg = microConfig();
  const steps = 4, seqLen = 8, batchPerStep = 2;
  const rngTok = mulberry32(0x70cc);
  const tokens = Array.from({ length: 160 }, () => Math.floor(rngTok() * cfg.vocabSize));
  const hyper = { lr: 0.02, momentum: 0.95, aux: { lr: 3e-3, weightDecay: 0.0, clip: 1.0 } };
  const schedule = wsdSchedule({ warmupSteps: 2, stableSteps: 0, cooldownSteps: 2, minScale: 0.1 });

  const refModel = new Gemma3Model(cfg, mulberry32(5));
  const cg = refModel.paramGroups();
  const refHist = trainLM(refModel, {
    tokens,
    seqLen,
    steps,
    batchPerStep,
    optimizer: new Muon(cg.muon, cg.aux, hyper),
    schedule,
    logEvery: 1,
    seed: 7,
  });

  const gpuModel = new Gemma3Model(cfg, mulberry32(5));
  const gg = gpuModel.paramGroups();
  const gpuHist = await trainLMGpuResident(gpuModel, gpu, {
    tokens,
    seqLen,
    steps,
    batchPerStep,
    optimizer: new MuonGpu(gpu, gg.muon, gg.aux, hyper),
    schedule,
    logEvery: 1,
    seed: 7,
  });

  let ok = true;
  for (let i = 0; i < Math.min(refHist.length, gpuHist.length); i++) {
    const dl = Math.abs(gpuHist[i].loss - refHist[i].loss);
    if (dl > 1e-3 + 1e-3 * Math.abs(refHist[i].loss)) {
      console.log(
        `    MISMATCH loss@step${refHist[i].step}: gpu=${gpuHist[i].loss} ref=${refHist[i].loss}`,
      );
      ok = false;
    }
  }
  const refParams = refModel.params();
  const gpuParams = gpuModel.params();
  for (let i = 0; i < refParams.length; i++) {
    ok = compare(`wsd.param${i}`, gpuParams[i].data, refParams[i].data, BWD) && ok;
  }
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} WSD-scheduled Muon trajectory (GPU lr buffer vs reference)`,
  );
}

/**
 * MuonClip / QK-logit clip active during training: the clip is host-side weight
 * math on the aux qNorm/kNorm, so the reference trainLM and GPU trainLMGpuResident must
 * apply it identically and stay on the same trajectory. tau=0.5 triggers from
 * init (qNorm=kNorm=ones gives proxy 1.0), so every step clips on both paths;
 * a path that skipped or misordered the clip would diverge. Also asserts the
 * clip actually held every layer's proxy at/under tau on the GPU-trained model.
 */
async function qkClipTrajectoryParity(gpu: WebGPUBackend) {
  const cfg = microConfig();
  const steps = 4, seqLen = 8, batchPerStep = 2, tau = 0.5;
  const rngTok = mulberry32(0x70cc);
  const tokens = Array.from({ length: 160 }, () => Math.floor(rngTok() * cfg.vocabSize));
  const hyper = { lr: 0.02, momentum: 0.95, aux: { lr: 3e-3, weightDecay: 0.0, clip: 1.0 } };

  const refModel = new Gemma3Model(cfg, mulberry32(5));
  const cg = refModel.paramGroups();
  const refHist = trainLM(refModel, {
    tokens,
    seqLen,
    steps,
    batchPerStep,
    optimizer: new Muon(cg.muon, cg.aux, hyper),
    qkClipTau: tau,
    logEvery: 1,
    seed: 7,
  });

  const gpuModel = new Gemma3Model(cfg, mulberry32(5));
  const gg = gpuModel.paramGroups();
  const gpuHist = await trainLMGpuResident(gpuModel, gpu, {
    tokens,
    seqLen,
    steps,
    batchPerStep,
    optimizer: new MuonGpu(gpu, gg.muon, gg.aux, hyper),
    qkClipTau: tau,
    logEvery: 1,
    seed: 7,
  });

  let ok = true;
  for (let i = 0; i < Math.min(refHist.length, gpuHist.length); i++) {
    const dl = Math.abs(gpuHist[i].loss - refHist[i].loss);
    if (dl > 1e-3 + 1e-3 * Math.abs(refHist[i].loss)) {
      console.log(
        `    MISMATCH loss@step${refHist[i].step}: gpu=${gpuHist[i].loss} ref=${refHist[i].loss}`,
      );
      ok = false;
    }
  }
  const refParams = refModel.params();
  const gpuParams = gpuModel.params();
  for (let i = 0; i < refParams.length; i++) {
    ok = compare(`qkClip.param${i}`, gpuParams[i].data, refParams[i].data, BWD) && ok;
  }
  // The clip must actually have bounded the logit scale on the trained model.
  for (const L of gpuModel.layers) {
    if (qkLogitScale(L.qNorm.data, L.kNorm.data, cfg.headDim) > tau + 1e-4) ok = false;
  }
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} MuonClip trajectory parity + logit-scale bounded (GPU vs reference)`,
  );
}

/**
 * Activation recomputation on the device, over a whole model, against the same
 * model WITHOUT it. Two things this reaches that the gradcheck cannot:
 * the region free-list actually handing a released buffer to a later makeOut,
 * and the device-side gradient seed that carries the accumulated gradient into
 * the replayed subgraph. Run for all three architectures, since each wraps its
 * own layer body.
 */
async function recomputeModelParity(gpu: WebGPUBackend) {
  for (const name of ["gemma3", "llama", "qwen3"]) {
    const arch = getArch(name)!;
    // oxlint-disable-next-line typescript/no-explicit-any
    const cfg = arch.tinyConfig(23) as any;
    const ids = [3, 9, 1, 14, 7, 2], targets = [9, 1, 14, 7, 2, 5];

    const ref = arch.build(cfg, mulberry32(5));
    const refLoss = crossEntropy(ref.forward(ids), targets);
    backward(refLoss, 1);
    const refGrads = ref.params().map((p) => p.grad.slice());

    const model = arch.build(cfg, mulberry32(5));
    gpu.install();
    setCheckpointing(true);
    let ok = true;
    try {
      const loss = crossEntropy(model.forward(ids), targets);
      backward(loss, 1);
      await gpu.sync([loss]);
      const dl = Math.abs(loss.data[0] - refLoss.data[0]);
      if (dl > 1e-3 + 1e-3 * Math.abs(refLoss.data[0])) {
        console.log(`    MISMATCH ${name} recompute loss: ${loss.data[0]} vs ${refLoss.data[0]}`);
        ok = false;
      }
      const ps = model.params();
      for (let i = 0; i < ps.length; i++) {
        ok = compare(`recompute.${name}.dParam${i}`, ps[i].grad, refGrads[i], BWD) && ok;
      }
    } finally {
      setCheckpointing(false);
      gpu.uninstall();
    }
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${name} recompute vs dense reference ` +
        `(${model.params().length} param tensors)`,
    );
  }
}

/**
 * The memory claims, which no correctness test can make: a region buffer that
 * never returns to the pool leaves every number correct and quietly allocates
 * around it. That is not hypothetical, it was the first version of this change.
 *
 * Two of the three assertions are constant-free, because each compares the same
 * quantity under two configs rather than against a fitted threshold:
 *
 *   sync() drain    - with reclaim OFF it is the only drain, so if it is gone
 *                     nothing ever returns and the pool grows with step count.
 *                     Healthy, it plateaus after the first step.
 *   reclaim drain   - with reclaim ON, region buffers must not accumulate per
 *                     micro-batch, which is reclaim's own documented contract.
 *                     If that drain is gone the pool grows with batchPerStep.
 *
 * The third is the headline claim (recompute shrinks the pool at all) and is
 * kept deliberately loose, since the exact ratio is a property of this tiny
 * shape: most of its pool is parameters, which recompute does not touch.
 *
 * `residentBytes().pool` only grows, so it is a high-water mark. Staging buffers
 * are created outside the pool and optimizer state is counted separately, so
 * nothing else moves these numbers.
 */
async function recomputeMemoryGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const tokens = Array.from({ length: 8192 }, (_, i) => (i * 7 + 3) % cfg.vocabSize);
  const poolFor = async (recompute: boolean, reclaim: boolean, steps: number, batch: number) => {
    const gpu = (await initWebGPU())!;
    setCheckpointing(recompute);
    const m = new Gemma3Model(cfg, mulberry32(5));
    const g = m.paramGroups();
    try {
      await trainLMGpuResident(m, gpu, {
        tokens,
        seqLen: 128,
        steps,
        batchPerStep: batch,
        optimizer: new MuonGpu(gpu, g.muon, g.aux, {
          lr: 0.01,
          momentum: 0.95,
          aux: { lr: 3e-3, weightDecay: 0, clip: 1 },
        }),
        logEvery: 100,
        seed: 7,
        reclaimTransients: reclaim,
      });
      return gpu.residentBytes().pool;
    } finally {
      setCheckpointing(false);
      // destroy() runs setOpsBackend(null), so this leaves no backend installed.
      // Every caller here installs its own, but say so rather than rely on it.
      gpu.destroy();
    }
  };
  const mb = (n: number) => (n / 1e6).toFixed(1);

  // 1. sync() drain: pool must not grow with step count when reclaim is off.
  const s2 = await poolFor(true, false, 2, 2);
  const s6 = await poolFor(true, false, 6, 2);
  // 1% for bucket jitter. Healthy this is 0%; with that drain deleted the pool
  // grows 44% (10.9 -> 10.9 MB against 14.4 -> 20.8 MB), so the slack is ample.
  const steadySteps = s6 <= s2 * 1.01;

  // 2. reclaim drain: pool must not grow with micro-batch count when on.
  const b2 = await poolFor(true, true, 3, 2);
  const b4 = await poolFor(true, true, 3, 4);
  // 5% for the same reason. Healthy this is 0.013% (one 1 KB bucket); with that
  // drain deleted the pool grows 22% (10.0 -> 12.2 MB).
  const steadyBatch = b4 <= b2 * 1.05;

  // 3. the headline claim, loose on purpose.
  const dense = await poolFor(false, true, 3, 2);
  const shrinks = b2 < 0.9 * dense;

  const ok = steadySteps && steadyBatch && shrinks;
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} recompute memory: flat in steps ` +
      `(${mb(s2)}->${mb(s6)} MB, reclaim off), flat in micro-batches ` +
      `(${mb(b2)}->${mb(b4)} MB, reclaim on), under dense (${mb(dense)} MB)`,
  );
}

/**
 * The eval readback gate. Scoring never runs backward, but every parameter is an
 * external with `requiresGrad`, so `entryFor` gave each one a full-size gradient
 * accumulator and `sync()` staged all of them back to the host on every window.
 * `freezeForScoring` is what stops both, and neither is visible in the score, so
 * only a measurement can tell whether it is still working.
 */
async function evalFreezeGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const ids = Array.from({ length: 65 }, (_, i) => (i * 11 + 5) % cfg.vocabSize);
  const arm = async (freeze: boolean, lossChunk: number) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    try {
      // Before uploadParams on purpose: entryFor sizes the buffer on first use.
      if (freeze) freezeForScoring(m);
      gpu.install();
      gpu.uploadParams(m.params());
      const loss = sequenceLoss(m, ids.slice(0, -1), ids.slice(1), lossChunk);
      await gpu.sync([loss]);
      return {
        readback: gpu.lastSyncReadbackBytes,
        pool: gpu.residentBytes().pool,
        loss: loss.data[0],
        paramBytes: m.params().reduce((a, t) => a + t.size * 4, 0),
      };
    } finally {
      gpu.destroy();
    }
  };
  const mb = (n: number) => (n / 1e6).toFixed(2);
  // Both readout paths. fusedCrossEntropy calls entryFor on the hidden state and
  // the readout weight itself rather than going through linear, so its touched
  // externals, and therefore what sync() stages back, are its own. At vocab 64
  // this is one span: multi-span numerics and the dW gemm are fusedCeParity's
  // job, and neither runs here, since the gate never calls backward.
  for (const lossChunk of [0, 64]) {
    const hot = await arm(false, lossChunk);
    const cold = await arm(true, lossChunk);
    const paramBytes = hot.paramBytes;

    // 1. The unfrozen arm reads back a whole model of gradients, plus the
    //    scalar. Pinning the baseline is what keeps assertion 2 from passing on
    //    a model so small the copies never mattered.
    const wasCopying = hot.readback >= paramBytes;
    // 2. Frozen, the only thing crossing the bus is the loss scalar itself.
    const stopped = cold.readback === 4;
    // 3. And the accumulators are not allocated either, so the pool drops by
    //    roughly the model. Both arms allocate the same data buffers and the
    //    same intermediates, so the gap is the parameter gradients less one
    //    256-byte stub. The 0.9 leaves a tenth of the model as margin, which is
    //    slack for bucket rounding, not for a partial regression.
    const smaller = cold.pool < hot.pool - 0.9 * paramBytes;
    // 4. The score is the point: freezing must not move it at all.
    const same = hot.loss === cold.loss;

    const ok = wasCopying && stopped && smaller && same;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} eval freeze (chunk ${lossChunk}): readback ` +
        `${mb(hot.readback)} MB -> ${cold.readback} B (params ${mb(paramBytes)} MB), ` +
        `pool ${mb(hot.pool)} -> ${mb(cold.pool)} MB, loss ${hot.loss.toFixed(6)} both arms`,
    );
  }
}

/**
 * The same readback gate for `generate`, which pays it per TOKEN rather than per
 * window: `greedyComplete` syncs once per decoded token, so an unfrozen
 * parameter is a whole model of gradients crossing the bus on every one. Worth
 * its own arm rather than an extra case in evalFreezeGate, because the workload
 * is a decode loop with no loss in it and the thing that must not move is the
 * generated text.
 */
async function generateFreezeGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const prompt = [3, 11, 29, 5];
  const maxNew = 3;
  const arm = async (freeze: boolean) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    try {
      // Before uploadParams on purpose: entryFor sizes the buffer on first use,
      // so freezing after it stops the copies but keeps the allocation.
      if (freeze) freezeForScoring(m);
      gpu.install();
      gpu.uploadParams(m.params());
      const ids = await greedyComplete(m, gpu, prompt, maxNew);
      return {
        readback: gpu.lastSyncReadbackBytes,
        pool: gpu.residentBytes().pool,
        ids: ids.join(","),
        paramBytes: m.params().reduce((a, t) => a + t.size * 4, 0),
      };
    } finally {
      gpu.destroy();
    }
  };
  const hot = await arm(false);
  const cold = await arm(true);
  const paramBytes = hot.paramBytes;
  // The last sync reads back the last step's logits, [ctx, vocab] f32: the
  // context has grown by one token per step already taken, and greedyComplete
  // trims it to maxSeq. No stop token is passed, so the loop always runs to
  // maxNew and the count is exact rather than a bound.
  const lastLogits = Math.min(prompt.length + maxNew - 1, cfg.maxSeq) * cfg.vocabSize * 4;

  const wasCopying = hot.readback >= paramBytes;
  const stopped = cold.readback === lastLogits;
  const smaller = cold.pool < hot.pool - 0.9 * paramBytes;
  // A canary, not a guard. No read of requiresGrad feeds an output value: each
  // is entryFor's buffer choice, sync()'s staging decision, or a gate on a dW
  // accumulation (read in the closure on the GPU path, captured as wantsDW at
  // forward time on the reference one). So no regression in the freeze can move the
  // text and this cannot be mutation-proved. It is here for a future forward
  // read of the flag.
  const same = hot.ids === cold.ids;

  const ok = wasCopying && stopped && smaller && same;
  if (!ok) failures++;
  const mb = (n: number) => (n / 1e6).toFixed(2);
  console.log(
    `  ${ok ? "ok " : "FAIL"} generate freeze: readback ${mb(hot.readback)} MB -> ` +
      `${cold.readback} B (logits alone ${lastLogits} B, params ${mb(paramBytes)} MB), ` +
      `pool ${mb(hot.pool)} -> ${mb(cold.pool)} MB, ids ${cold.ids}`,
  );
}

/**
 * What pretrain's trust gate stages back, measured through the real function.
 *
 * The probe forwards, syncs and never runs a backward, and it happens before the
 * optimizer exists, so nothing had called keepGradOnDevice yet and the sync
 * copied one gradient per parameter to the host for a backward that never comes.
 * Nothing reads them: no code in that file reads a host-side gradient, and both
 * GPU optimizers clip and step on device.
 *
 * The two controls reach "keeps nothing" by different routes. The dense one
 * passes an empty adapter list, which is what the helper keeps with its loop
 * deleted, so that arm and its control coincide if the loop goes away. The LoRA
 * one passes null, so the helper takes the model.params() branch and keeps the
 * frozen base, which is a no-op twice over: the adapters stage either way. That
 * is the whole point, in both cases. Without a measurement the line is
 * invisible, since the losses are identical either way and every other gate
 * stays green while the probe copies the model.
 *
 * What this does not reach is the call site. `pretrain` passes `lora` to the
 * helper, and the test passes its own argument, so changing that one argument to
 * null would put a LoRA run back to staging its adapters with every gate green.
 * The refactor shrank that residue rather than closing it: the branch itself is
 * pinned here, the decision to hand it the handle is not.
 */
async function probeReadbackGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const probeIn = [3, 11, 29, 5, 17, 2, 41, 8];
  const probeTgt = [11, 29, 5, 17, 2, 41, 8, 13];
  const arm = async (keepThem: boolean, lossChunk: number) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    try {
      const { gpuLoss, fusedLoss } = await probeGpuLosses(
        gpu,
        m,
        keepThem ? null : { groups: { aux: [] } },
        probeIn,
        probeTgt,
        lossChunk,
      );
      return {
        readback: gpu.lastSyncReadbackBytes,
        gpuLoss,
        fusedLoss,
        paramBytes: m.params().reduce((a, t) => a + t.size * 4, 0),
      };
    } finally {
      gpu.destroy();
    }
  };
  const dense = await arm(true, 0);
  const chunked = await arm(true, 32);
  const bare = await arm(false, 0);
  // The LoRA arm picks a different set, because applyLora freezes everything the
  // model already had and puts the only live accumulators in tensors that
  // model.params() does not return. Keeping the frozen base instead is a no-op
  // twice over, and the adapters stage.
  const loraArm = async (keepAdapters: boolean) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    const l = applyLora(m, 4, 8, mulberry32(4321));
    try {
      await probeGpuLosses(
        gpu,
        m,
        keepAdapters ? l : null,
        probeIn,
        probeTgt,
        0,
      );
      return {
        readback: gpu.lastSyncReadbackBytes,
        adapterBytes: l.groups.aux.reduce((a, t) => a + t.size * 4, 0),
      };
    } finally {
      clearLora(m);
      gpu.destroy();
    }
  };
  const adapters = await loraArm(true);
  const base = await loraArm(false);

  // One scalar for the dense loss, two when --loss-chunk adds the chunked one.
  const denseScalarOnly = dense.readback === 4;
  const chunkedTwoScalars = chunked.readback === 8;
  const controlCopies = bare.readback >= dense.paramBytes;
  // The line changes what is staged, not what is computed.
  const sameLoss = Math.abs(dense.gpuLoss - bare.gpuLoss) < 1e-6;

  const loraScalarOnly = adapters.readback === 4;
  const loraControlCopies = base.readback >= adapters.adapterBytes;

  const ok = denseScalarOnly && chunkedTwoScalars && controlCopies && sameLoss &&
    loraScalarOnly && loraControlCopies;
  if (!ok) failures++;
  const mb = (n: number) => (n / 1e6).toFixed(2);
  console.log(
    `  ${ok ? "ok " : "FAIL"} probe readback: dense ${dense.readback} B, ` +
      `--loss-chunk ${chunked.readback} B, against ${mb(bare.readback)} MB with ` +
      `nothing kept (params ${mb(dense.paramBytes)} MB), loss ` +
      `${dense.gpuLoss.toFixed(6)} either way; LoRA ${adapters.readback} B against ` +
      `${base.readback} B keeping the frozen base (adapters ${adapters.adapterBytes} B)`,
  );
}

/**
 * What a resident training step and the sample after it actually stage back.
 *
 * Both GPU optimizers call `keepGradOnDevice` on the parameters they own while
 * building their state, and `paramGroups()` covers every parameter, so the
 * step's forward+backward sync reads back only its loss scalars and the sample
 * that follows reads back only its logits. Nothing measured that: delete either
 * `keepGradOnDevice` line and the numerics do not move, because the optimizer
 * reads the device gradient either way, so every trajectory and parity gate
 * stays green while each step re-copies the whole model to the host.
 *
 * The sample half is also what says #66 is not a bug: nothing between the
 * trainer returning and `generateGpu` swaps the backend or rebuilds the
 * parameters, so the exemption still holds there.
 */
async function residentReadbackGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const tokens = Array.from({ length: 2048 }, (_, i) => (i * 7 + 3) % cfg.vocabSize);
  const prompt = [3, 11, 29, 5];
  const maxNew = 2;
  const arm = async (withOptimizer: boolean) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    const g = m.paramGroups();
    let step = -1;
    try {
      if (withOptimizer) {
        await trainLMGpuResident(m, gpu, {
          tokens,
          seqLen: 64,
          steps: 1,
          batchPerStep: 1,
          optimizer: new MuonGpu(gpu, g.muon, g.aux, {
            lr: 0.01,
            momentum: 0.95,
            aux: { lr: 3e-3, weightDecay: 0, clip: 1 },
          }),
          logEvery: 100,
          seed: 7,
          reclaimTransients: true,
          // The trainer already instruments the sync this is about, the one its
          // own comment calls "loss scalars only". The step's LAST sync is the
          // optimizer flush, which legitimately stages more.
          onStepTime: (_fwd, _opt, readback) => {
            step = readback;
          },
        });
      }
      gpu.install();
      gpu.uploadParams(m.params());
      await greedyComplete(m, gpu, prompt, maxNew);
      return {
        step,
        sample: gpu.lastSyncReadbackBytes,
        paramBytes: m.params().reduce((a, t) => a + t.size * 4, 0),
      };
    } finally {
      gpu.destroy();
    }
  };
  const trained = await arm(true);
  // The control: the same sample with nothing ever kept on device, so the gate
  // cannot pass on a model too small for the copies to matter.
  const bare = await arm(false);
  const logits = Math.min(prompt.length + maxNew - 1, cfg.maxSeq) * cfg.vocabSize * 4;

  // One micro-batch, so one f32 loss scalar.
  const stepScalarsOnly = trained.step === 4;
  const sampleLogitsOnly = trained.sample === logits;
  const controlCopies = bare.sample >= trained.paramBytes;

  const ok = stepScalarsOnly && sampleLogitsOnly && controlCopies;
  if (!ok) failures++;
  const mb = (n: number) => (n / 1e6).toFixed(2);
  console.log(
    `  ${ok ? "ok " : "FAIL"} resident readback: step ${trained.step} B, sample ` +
      `${trained.sample} B (logits ${logits} B), against ${mb(bare.sample)} MB ` +
      `with no optimizer (params ${mb(trained.paramBytes)} MB)`,
  );
}

/**
 * The clear queue. `sync()` re-arms `gradNeedsClear` for every touched external,
 * and `entryFor` then queues that buffer for a `clearBuffer` on the next window.
 * A frozen external shares one 256-byte stub that nothing ever writes, so every
 * one of those clears was a no-op. The eval case went away entirely once a
 * forward-only window stopped issuing clears at all; what is left is a step that
 * runs a backward with frozen weights, i.e. LoRA and finetune, which is the
 * shape below.
 *
 * Waste has no symptom in a number, so the only way to see it is to count. The
 * second window is what matters: on the first, a frozen parameter is not queued
 * at all, because `entryFor` starts `gradNeedsClear` at `requiresGrad`. The
 * count does not go to zero, and should not: `makeOut` queues every
 * intermediate's gradient buffer, which a backward genuinely needs.
 */
async function frozenClearGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const ids = Array.from({ length: 33 }, (_, i) => (i * 11 + 5) % cfg.vocabSize);
  const arm = async (freeze: boolean) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    try {
      if (freeze) freezeForScoring(m);
      gpu.install();
      gpu.uploadParams(m.params());
      // params().length stands in for "externals this forward touches", which
      // holds because this forward touches every parameter. A parameter a future
      // forward skipped would move the count for a reason unrelated to freezing.
      const window = async () => {
        const loss = sequenceLoss(m, ids.slice(0, -1), ids.slice(1), 0);
        // With a backward: a forward-only window issues no clears at all, so a
        // parameter's is only observable in a window that runs one. That is
        // LoRA and finetune, which is where this still pays.
        backward(loss, 1);
        await gpu.sync([loss]);
        return loss.data[0];
      };
      await window();
      const before = gpu.gradClearsIssued;
      const loss = await window();
      return { second: gpu.gradClearsIssued - before, params: m.params().length, loss };
    } finally {
      gpu.destroy();
    }
  };
  const hot = await arm(false);
  const cold = await arm(true);

  // Exactly one clear per parameter goes away, and nothing else does. The rest
  // of the count is the intermediates, which a backward genuinely accumulates
  // into.
  const savedTheParams = hot.second - cold.second === hot.params;
  // Weak on its own, since the intermediates alone satisfy it: what it catches
  // is makeOut's queue disappearing, which would make the assertion above pass
  // for the wrong reason. That a TRAINABLE accumulator still gets zeroed is
  // proved elsewhere, by the 16 parity checks that fail if the re-arm is dropped
  // rather than narrowed.
  const stillClears = hot.second > hot.params;
  // And the loss does not move, which is the claim that the removed clears were
  // doing nothing in the first place.
  const same = hot.loss === cold.loss;

  const ok = savedTheParams && stillClears && same;
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} frozen clears: second window issues ${hot.second} unfrozen ` +
      `and ${cold.second} frozen, a saving of exactly the ${hot.params} parameters, ` +
      `loss ${hot.loss.toFixed(6)} both`,
  );
}

/**
 * A forward-only window asks the device to zero nothing.
 *
 * `makeOut` queues every intermediate's gradient buffer for a clear at creation,
 * because a backward accumulates into it with `+=` and a pooled buffer arrives
 * dirty. Eval, `generate` and the trust gate never run one, so every one of
 * those clears was zeroing a buffer nobody would read.
 *
 * Two of the six assertions count; the rest guard the invariant that dropping a
 * clear depends on. This is not a speed fix, measuring 26.62 s against 26.69 s
 * on `eval-loss --windows 16`, inside the run-to-run spread. What it buys is a
 * command stream that says what it means.
 *
 * The last arm is the price. Dropping a clear is safe only while no backward
 * runs over a graph built before a sync, and that ordering used to be merely
 * wasteful, so it would now have been silently wrong.
 */
async function forwardOnlyClearGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const ids = Array.from({ length: 33 }, (_, i) => (i * 11 + 5) % cfg.vocabSize);
  const arm = async (withBackward: boolean) => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    try {
      gpu.install();
      gpu.uploadParams(m.params());
      const before = gpu.gradClearsIssued;
      const loss = sequenceLoss(m, ids.slice(0, -1), ids.slice(1), 0);
      if (withBackward) backward(loss, 1);
      await gpu.sync([loss]);
      const clears = gpu.gradClearsIssued - before;
      // On the same backend and the same graph, so the sync that dropped the
      // clears is demonstrably the one whose backward is refused, rather than a
      // second device that merely resembles it.
      let refusedLateBackward = false;
      if (!withBackward) {
        try {
          backward(loss, 1);
          await gpu.sync([]);
        } catch (e) {
          refusedLateBackward = /graph built before a sync/.test((e as Error).message);
        }
      }
      return { clears, loss: loss.data[0], refusedLateBackward };
    } finally {
      gpu.destroy();
    }
  };
  const bwd = await arm(true);
  const fwd = await arm(false);
  const refusesLateBackward = fwd.refusedLateBackward;

  // 1. A window with a backward still zeroes every buffer that backward will
  //    accumulate into. Losing this is a correctness bug, not a tidiness one.
  const stillClears = bwd.clears > 0;
  // 2. A forward-only window issues none.
  const noneWithoutBackward = fwd.clears === 0;
  // 3. And the loss is identical. Weak on its own, since the loss is a forward
  //    quantity and clears only ever touch gradient buffers, which makeOut
  //    acquires separately from data. What carries the claim that nothing was
  //    lost is the rest of this suite's gradient comparisons staying green.
  const same = bwd.loss === fwd.loss;

  // An optimizer constructor queues one entryFor clear per parameter. Those are
  // persistent accumulators, not pool buffers, and the same sync re-arms them,
  // so dropping theirs is free and must not arm the throw. Flagging the whole
  // queue rather than makeOut's share refused this flow.
  const allowsOptimizerOnly = await (async () => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    const g = m.paramGroups();
    try {
      gpu.install();
      new MuonGpu(gpu, g.muon, g.aux, {
        lr: 0.01,
        momentum: 0.95,
        aux: { lr: 3e-3, weightDecay: 0, clip: 1 },
      });
      await gpu.sync([]);
      gpu.seedGradFromHost(g.muon[0]);
      return true;
    } catch (e) {
      // Only the refusal this arm is about; anything else is a real failure and
      // should not be reported as "optimizer-only allowed false".
      if (/graph built before a sync/.test((e as Error).message)) return false;
      throw e;
    } finally {
      // destroy() uninstalls, so an aborted arm cannot leave a dead backend
      // installed for the gates after it.
      gpu.destroy();
    }
  })();

  // The re-arm on the DROP path, which pretrain depends on: its trust gate is a
  // forward-only sync that drops every parameter's clear, and the training loop
  // then accumulates into those same accumulators. Moving the re-arm inside the
  // new backwardBegun branch reads like a tidy-up and would make step 0
  // accumulate into an unzeroed buffer, reporting exactly 2x with nothing else
  // failing.
  const rearmsAcrossAForwardOnlySync = await (async () => {
    const gpu = (await initWebGPU())!;
    const m = new Gemma3Model(cfg, mulberry32(5));
    try {
      gpu.install();
      gpu.uploadParams(m.params());
      const step = async () => {
        const loss = sequenceLoss(m, ids.slice(0, -1), ids.slice(1), 0);
        backward(loss, 1);
        await gpu.sync([loss]);
        return m.params().map((p) => Float32Array.from(p.grad));
      };
      const first = await step();
      const stagedBytes = gpu.lastSyncReadbackBytes;
      // The trust gate's shape: a forward, a sync, no backward.
      await gpu.sync([sequenceLoss(m, ids.slice(0, -1), ids.slice(1), 0)]);
      // Against step 1's own figure, so the arm does not have to assert which
      // parameters the forward touches. Without it, `held` below would pass just
      // as well if this sync had staged nothing at all.
      const staged = gpu.lastSyncReadbackBytes === stagedBytes;
      // The semantic this change moves: that sync no longer zeroes the
      // accumulators before staging them, so the host grads still hold the last
      // backward's rather than zeros. Nothing reads them, but pin it: going back
      // to zeros means someone reintroduced the accumulator clears.
      const afterForwardOnly = m.params().map((p) => Float32Array.from(p.grad));
      const held = first.every((g, i) => g.every((v, j) => v === afterForwardOnly[i][j]));
      const third = await step();
      let worst = 0, n = 0;
      for (let i = 0; i < first.length; i++) {
        for (let j = 0; j < first[i].length; j++) {
          if (Math.abs(first[i][j]) < 1e-6) continue;
          worst = Math.max(worst, Math.abs(third[i][j] / first[i][j] - 1));
          n++;
        }
      }
      return staged && held && n > 0 && worst < 1e-4;
    } finally {
      gpu.destroy();
    }
  })();

  const ok = stillClears && noneWithoutBackward && same && refusesLateBackward &&
    allowsOptimizerOnly && rearmsAcrossAForwardOnlySync;
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} forward-only clears: ${bwd.clears} issued with a backward, ` +
      `${fwd.clears} without, loss ${bwd.loss.toFixed(6)} both, late backward refused ` +
      `${refusesLateBackward}, optimizer-only allowed ${allowsOptimizerOnly}, ` +
      `re-armed across a forward-only sync ${rearmsAcrossAForwardOnlySync}`,
  );
}

/**
 * Which predicate re-arms the clear queue, pinned by the one ordering the two
 * candidates disagree on.
 *
 * `e.grad !== frozenStub` and `t.requiresGrad` agree wherever the freeze came
 * before the first `entryFor`, which is every caller today, so the counting gate
 * above cannot tell them apart. They differ when a parameter is frozen
 * mid-window, after that window's `entryFor` and before its `sync()`: keying on
 * the flag records "no clear needed" while a full-size accumulator still holds
 * that window's gradients, and the next backward after a thaw accumulates on top
 * of them. Measured at exactly 2x when this was written.
 *
 * Nothing in the tree freezes mid-window. This is here so that simplifying the
 * predicate to the flag, which reads like the same thing and passes every other
 * check, fails something.
 *
 * It reads host `p.grad`, which `sync()` refreshes only while the tensor
 * requires grad and is not in `gradKeptOnDevice`. Construct an optimizer here,
 * or call `keepGradOnDevice`, and the staging stops: `third` would be a copy of
 * the step-1 host array and the gate would pass against any device state.
 */
async function clearRearmPredicateGate() {
  const cfg = gemma3Config(64, 64, 4, 256, 16);
  const ids = Array.from({ length: 33 }, (_, i) => (i * 11 + 5) % cfg.vocabSize);
  const gpu = (await initWebGPU())!;
  const m = new Gemma3Model(cfg, mulberry32(5));
  try {
    gpu.install();
    gpu.uploadParams(m.params());
    const step = async () => {
      const loss = sequenceLoss(m, ids.slice(0, -1), ids.slice(1), 0);
      backward(loss, 1);
      await gpu.sync([loss]);
      return m.params().map((p) => Float32Array.from(p.grad));
    };
    const first = await step();

    // The freeze lands between this window's backward and its sync, which is the
    // only moment the two predicates disagree about.
    const loss = sequenceLoss(m, ids.slice(0, -1), ids.slice(1), 0);
    backward(loss, 1);
    freezeForScoring(m);
    await gpu.sync([loss]);

    for (const p of m.params()) p.requiresGrad = true;
    const third = await step();

    // Same inputs, same weights (nothing stepped an optimizer), so an accumulator
    // that was properly zeroed gives the same gradients as the first step. A
    // stale one gives twice them.
    let worst = 0, n = 0;
    for (let i = 0; i < first.length; i++) {
      for (let j = 0; j < first[i].length; j++) {
        if (Math.abs(first[i][j]) < 1e-6) continue;
        worst = Math.max(worst, Math.abs(third[i][j] / first[i][j] - 1));
        n++;
      }
    }
    // n > 0 or this passes on an all-zero gradient: every element below the
    // threshold is skipped, so an empty comparison leaves `worst` at 0.
    const ok = n > 0 && worst < 1e-4;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} clear re-arm survives a mid-window freeze: ` +
        `worst |g3/g1 - 1| = ${worst.toExponential(2)} over ${n} elems`,
    );
  } finally {
    gpu.destroy();
  }
}

/**
 * LoRA end to end on the device, over a whole model, against the reference
 * running the same adapters. Reaches three things the gradcheck cannot: the
 * adapted `linear` composing correctly through every architecture's projections,
 * the frozen-base path where the backend skips the dW gemm and binds a shared
 * stub for the gradient, and merge/unmerge round-tripping f32 weights.
 */
async function loraModelParity(gpu: WebGPUBackend) {
  for (const name of ["gemma3", "llama", "qwen3"]) {
    const arch = getArch(name)!;
    // oxlint-disable-next-line typescript/no-explicit-any
    const cfg = arch.tinyConfig(23) as any;
    const ids = [3, 9, 1, 14, 7, 2], targets = [9, 1, 14, 7, 2, 5];

    const ref = arch.build(cfg, mulberry32(5));
    const hc = applyLora(ref, 4, 8, mulberry32(99));
    // Move B off zero, or every adapter contributes nothing and this proves little.
    for (const t of hc.groups.aux) for (let i = 0; i < t.data.length; i++) t.data[i] += 0.05;
    const refLoss = crossEntropy(ref.forward(ids), targets);
    backward(refLoss, 1);
    const refGrads = hc.groups.aux.map((p) => p.grad.slice());
    clearLora(ref);

    const model = arch.build(cfg, mulberry32(5));
    const h = applyLora(model, 4, 8, mulberry32(99));
    for (const t of h.groups.aux) for (let i = 0; i < t.data.length; i++) t.data[i] += 0.05;
    gpu.install();
    // With recompute on, which is the combination the measured table uses and
    // which nothing else covers: the replay rebuilds the adapter subgraph inside
    // each block, so a double-counted adapter gradient would show up here as a
    // 2x against the reference rather than as a plausible learning rate.
    setCheckpointing(true);
    const regionsBefore = gpu.regionCount();
    let ok = true;
    try {
      const loss = crossEntropy(model.forward(ids), targets);
      backward(loss, 1);
      await gpu.sync([loss]);
      const dl = Math.abs(loss.data[0] - refLoss.data[0]);
      if (dl > 1e-3 + 1e-3 * Math.abs(refLoss.data[0])) {
        console.log(`    MISMATCH ${name} lora loss: ${loss.data[0]} vs ${refLoss.data[0]}`);
        ok = false;
      }
      for (let i = 0; i < refGrads.length; i++) {
        ok = compare(`lora.${name}.dAdapter${i}`, h.groups.aux[i].grad, refGrads[i], BWD) && ok;
      }
      // "+ recompute" in the label has to be a claim, not a word: an arch that
      // stopped calling checkpoint() would otherwise keep this green.
      if (gpu.regionCount() === regionsBefore) {
        console.log(`    MISMATCH ${name} opened no recompute regions`);
        ok = false;
      }
    } finally {
      setCheckpointing(false);
      gpu.uninstall();
    }

    // The freeze, checked on the DEVICE. Reading `w.grad` on the host proves
    // nothing: sync() only stages gradients for requiresGrad tensors, so a
    // frozen base's host array stays zero whatever the kernels did. Two real
    // properties instead: every frozen base shares ONE buffer (so no full-size
    // accumulator was allocated for any of them), and zeroing that buffer and
    // running another backward leaves it zero (so nothing writes through it).
    // It has to be zeroed first, since a pooled buffer arrives dirty.
    gpu.install();
    let sharedStub = true;
    let stubDirty = 0;
    try {
      const bases = model.paramGroups().muon;
      const stubBuf = gpu.buffersFor(bases[0]).grad;
      for (const w of bases) if (gpu.buffersFor(w).grad !== stubBuf) sharedStub = false;
      gpu.writeStateBuffer(stubBuf, new Float32Array(64));
      const l2 = crossEntropy(model.forward(ids), targets);
      backward(l2, 1);
      await gpu.sync([l2]);
      const stub = await gpu.readStateBuffer(stubBuf, 64);
      for (const v of stub) stubDirty = Math.max(stubDirty, Math.abs(v));
    } finally {
      gpu.uninstall();
    }
    if (!sharedStub || stubDirty !== 0) {
      console.log(`    MISMATCH ${name} freeze: shared=${sharedStub} stub max=${stubDirty}`);
      ok = false;
    }

    // merge/unmerge must return the weights bit-close to where they started.
    const snapshot = model.paramGroups().muon.map((w) => w.data.slice());
    h.merge();
    h.unmerge();
    let drift = 0;
    const bases = model.paramGroups().muon;
    for (let i = 0; i < bases.length; i++) {
      for (let j = 0; j < snapshot[i].length; j++) {
        drift = Math.max(drift, Math.abs(bases[i].data[j] - snapshot[i][j]));
      }
    }
    if (drift > 1e-5) {
      console.log(`    MISMATCH ${name} merge/unmerge drift ${drift}`);
      ok = false;
    }
    clearLora(model);

    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${name} lora + recompute vs reference (${h.adapted} adapters, ` +
        `stub ${stubDirty}, merge drift ${drift.toExponential(1)})`,
    );
  }
}

/**
 * Element-wise ops given the SAME tensor twice, and two frozen tensors at once.
 *
 * `add(t, t)` and `mul(t, t)` have one gradient accumulator for both operands.
 * Their backward used to bind it to two `read_write` slots, which WebGPU
 * forbids: "Encoder bind groups alias a writable resource" (section 14.1,
 * https://www.w3.org/TR/webgpu/#abstract-opdef-encoder-bind-groups-alias-a-writable-resource)
 * holds when any writable buffer binding range overlaps any other binding range
 * of the same buffer, and the spec's note says this is what limits the usage
 * scope storage exception. wgpu (Deno) does not enforce it; Dawn does, and this
 * case failed there with "Writable storage buffer binding aliasing found".
 * Read-only duplicates stay legal: `mul(t, t)` still binds its data twice.
 *
 * Two distinct frozen externals alias for a different reason: they share the
 * one gradient stub, so a backward that wrote both would bind the stub twice.
 * Neither has a gradient to take, so nothing may be written there at all.
 */
async function aliasedBinaryOpParity(gpu: WebGPUBackend) {
  for (const n of [1, 6, 257, 5000]) {
    const t = randTensor([n], mulberry32(4));
    await opCase(gpu, `add(t, t) [n=${n}]`, [t], () => add(t, t));
    const u = randTensor([n], mulberry32(9));
    await opCase(gpu, `mul(t, t) [n=${n}]`, [u], () => mul(u, u));
  }

  const n = 257;
  const frozen = (seed: number) => {
    const x = randTensor([n], mulberry32(seed));
    x.requiresGrad = false;
    return x;
  };
  const f = frozen(11), g = frozen(12);
  const t = randTensor([n], mulberry32(13));
  const stub = gpu.buffersFor(f).grad;
  gpu.writeStateBuffer(stub, new Float32Array(64));
  await opCase(gpu, `add(frozen, frozen) [n=${n}]`, [], () => add(f, g));
  await opCase(gpu, `mul(frozen, frozen) [n=${n}]`, [], () => mul(f, g));
  await opCase(gpu, `add(t, frozen) [n=${n}]`, [t], () => add(t, f));
  await opCase(gpu, `mul(frozen, t) [n=${n}]`, [t], () => mul(f, t));
  let dirty = 0;
  for (const v of await gpu.readStateBuffer(stub, 64)) dirty = Math.max(dirty, Math.abs(v));
  const shared = gpu.buffersFor(g).grad === stub;
  const ok = shared && dirty === 0;
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} frozen operands share the stub and leave it clean ` +
      `(shared=${shared}, stub max=${dirty})`,
  );
}

/**
 * The alias assertion throws on the host, before anything is recorded.
 *
 * wgpu accepts a writable binding that overlaps another binding of the same
 * buffer, so on Deno this throw is the only thing that stops such a kernel
 * before it fails on Dawn (see aliasedBinaryOpParity for the spec rule). Both
 * forbidden shapes must throw; the read-only duplicate is the control, since
 * the spec allows it and Muon's Newton-Schulz binds `ns.X` twice that way. A
 * binding whose declaration the parser misses must be refused too, or the
 * check would pass a writable alias it could not see.
 */
function writableAliasGate(gpu: WebGPUBackend) {
  const n = 64;
  const buf = gpu.buffersFor(randTensor([n], mulberry32(21))).data;
  const other = gpu.buffersFor(randTensor([n], mulberry32(22))).data;
  const throws = (
    code: string,
    buffers: typeof buf[],
    want: typeof WritableBindingAliasError | typeof UnparsedBindingError =
      WritableBindingAliasError,
  ) => {
    try {
      gpu.prepareDispatch(code, buffers, 1, 1, "aliasGate");
      return false;
    } catch (e) {
      if (e instanceof want) return true;
      throw e;
    }
  };
  const rwRw = throws(
    srcElementwise(
      [bindF32(0, "A", "read_write"), bindF32(1, "B", "read_write")],
      n,
      "A[i] = A[i] + 1.0; B[i] = B[i] + 1.0;",
    ),
    [buf, buf],
  );
  const rRw = throws(
    srcElementwise(
      [bindF32(0, "A", "read"), bindF32(1, "B", "read_write")],
      n,
      "B[i] = B[i] + A[i];",
    ),
    [buf, buf],
  );
  const rR = throws(
    srcElementwise(
      [bindF32(0, "A", "read"), bindF32(1, "B", "read"), bindF32(2, "C", "read_write")],
      n,
      "C[i] = A[i] + B[i];",
    ),
    [buf, buf, other],
  );
  // Fail closed: `@binding` before `@group` is valid WGSL the parser does not
  // match, so binding 1's mode is unknown and the dispatch is refused even
  // though nothing in it aliases.
  const unparsed = throws(
    `@group(0) @binding(0) var<storage, read> A: array<f32>;
@binding(1) @group(0) var<storage, read_write> B: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  if (g.x < ${n}u) { B[g.x] = A[g.x]; }
}`,
    [buf, other],
    UnparsedBindingError,
  );
  const ok = rwRw && rRw && !rR && unparsed;
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} writable alias refused before dispatch ` +
      `(rw+rw threw=${rwRw}, read+rw threw=${rRw}, read+read threw=${rR}, ` +
      `unparsed binding threw=${unparsed})`,
  );
}

/**
 * Malformed op inputs, refused on the host, with an installed backend.
 *
 * Every refusal arm here pins placement. Each guard sits ABOVE the backend
 * dispatch, so no backend can skip it, and moving any of them below leaves the
 * reference cases in gradcheck passing while this fails. The two losses arrived last:
 * they validated below the dispatch until recently, with each implementation
 * carrying its own call, and these arms proved the device ones were still
 * there. Now there are no device-side calls left to prove, and they pin what
 * the other three pin. For those two the move is no longer expressible, since
 * the dispatch reads the count the validator returns; the mutation that
 * reproduces it is a bare counting loop in the validator's place.
 *
 * Three arms are not about ids at all. `linear` is
 * the same placement check for a shape rather than an index, and the last of
 * that shape in the op set. `fusedDim` and `fusedChunk` pin the two wrapper
 * guards whose GPU-side duplicates were deleted once the wrapper was proven to
 * run first, which is what makes deleting them safe rather than merely tidy.
 *
 * The `scores` conjunct is not one of them. It is the control: a guard that
 * refused everything would pass all eight refusal arms, and reading `loss.data`
 * before the sync would pass on an unwritten buffer.
 *
 * No kernel could catch the loss cases, wherever the check is called from: the
 * logits buffer is bound whole, so `LOG[t * V + tgt]` with `tgt >= V` is an
 * in-bounds read of the next row, measured returning exactly the reference's wrong
 * value.
 */
async function targetRangeGate(gpu: WebGPUBackend) {
  const T = 3, H = 4, V = 6;
  const hid = randTensor([T, H], mulberry32(31));
  const w = randTensor([V, H], mulberry32(37));
  gpu.install();
  try {
    const refused = (
      fn: () => unknown,
      pattern = /is not -1 \(ignore\) or an integer in \[0,/,
    ) => {
      try {
        fn();
        return false;
      } catch (e) {
        return pattern.test((e as Error).message);
      }
    };
    // The legal arm first, and read back: on the device `loss.data` holds zeros
    // until sync, so checking it before would pass on an unwritten buffer.
    const good = crossEntropy(linear(hid, w), [0, V - 1, 1]);
    await gpu.sync([good]);
    const scores = Number.isFinite(good.data[0]) && good.data[0] > 0;

    const logits = linear(hid, w);
    const dense = refused(() => crossEntropy(logits, [0, V, 1]));
    const fused = refused(() => fusedCrossEntropy(hid, w, [0, V, 1], 2));
    // The input side too, reusing w as the table since it is already [V, H].
    // Its guard sits above the backend dispatch, so this fails if someone moves
    // it below, where an installed backend would skip it.
    const embed = refused(() => embedding(w, [0, V, 1]), /^embedding: id \d+ at position \d+ /);
    // softCrossEntropy's guard is above the dispatch too, and the GPU path never
    // had one of its own: that was #61.
    const soft = refused(
      () => softCrossEntropy(logits, [0, V, 1], [0.5, 0.5, 1], 1),
      /^softCrossEntropy: teacher id \d+ at slot \d+ of row \d+ /,
    );
    // Rank, checked above the dispatch for all three losses: a 1-D logits makes
    // V undefined, so every id-range guard silently accepts. The target array is
    // T*V long on purpose, so the kept-row count check passes and the rank guard
    // is what has to fire.
    const flat = randTensor([T * V], mulberry32(53));
    const flatTargets = Array.from({ length: T * V }, (_, i) => (i === 0 ? 999 : 0));
    const rank = refused(
      () => crossEntropy(flat, flatTargets),
      /^crossEntropy: logits must be 2-D/,
    );
    // linear's contracted-dimension check, hoisted above the dispatch in #91.
    // It was the last guard in autograd.ts that lived in the reference body, covered
    // on the GPU path only because webgpu.ts repeated it with the same message.
    // Put it back below `if (opsBackend)` and this arm turns false while every
    // reference caller keeps passing, which is what the duplicate was hiding.
    const badW = randTensor([V, H + 1], mulberry32(41));
    const linearDim = refused(() => linear(hid, badW), /^linear dim mismatch: x is \[/);
    // fusedCrossEntropy's own dim and chunk guards. The wrapper has checked both
    // above the dispatch since before #82, and webgpu.ts repeated them with the
    // identical message until #91 deleted the copies. These two arms are what
    // says the copies were dead rather than load-bearing: they fail if the
    // wrapper ever stops checking, which is the only way deleting them bites.
    const fusedDim = refused(
      () => fusedCrossEntropy(hid, badW, [0, 1, 1], 2),
      /^fusedCrossEntropy dim mismatch/,
    );
    // This one does not fail cleanly if the wrapper's guard goes: with a backend
    // installed the dispatch reaches webgpu.ts's span builder, which never
    // advances on a zero chunk and allocates until the heap is gone. The suite
    // dies here with `Fatal JavaScript out of memory` and exit 133 rather than a
    // mismatch line and exit 1. Caught either way, but do not go looking for the
    // assertion that fired.
    const fusedChunk = refused(
      () => fusedCrossEntropy(hid, w, [0, 1, 1], 0),
      /^fusedCrossEntropy chunk must be positive/,
    );
    const ok = dense && fused && embed && soft && rank && linearDim && fusedDim &&
      fusedChunk && scores;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} GPU refuses malformed op inputs ` +
        `(dense ${dense}, fused ${fused}, embedding ${embed}, softCE ${soft}, ` +
        `rank ${rank}, linear ${linearDim}, fusedDim ${fusedDim}, ` +
        `fusedChunk ${fusedChunk}, V-1 scores ${good.data[0].toFixed(4)})`,
    );
  } finally {
    // The legal arm above recorded work; draining here keeps the gate
    // independent of what runs after it.
    await gpu.sync([]);
    gpu.uninstall();
  }
}

/**
 * A sync() that stages nothing awaits nothing, and still hands every transient
 * back to the pool. What keeps that sound is queue ordering, not a fence; the
 * argument is written out at the release loop in sync().
 *
 * Nothing in the shipped trainer reaches that combination: measured over four
 * steps, the four empty-staging syncs each released zero transients, because
 * the loss sync immediately before them already emptied the list. The path is
 * reachable through the public bare `sync()`, which is what this exercises, and
 * it becomes live the moment a caller keeps its gradients on device and syncs
 * with work outstanding.
 *
 * Three checks, and they cover different halves:
 *
 *   - The bare sync() stages nothing. Without it the arm is not on the path
 *     under test at all, which is what the first draft got wrong.
 *   - The pool does not grow across the second chain. Delete the release loop
 *     in sync() and the second chain allocates instead of reusing, so this
 *     fires. It is what proves the reuse under test happens at all.
 *   - The first chain's gradients still match the reference after that reuse. No
 *     mutation inside the repo forces this one: it fails only if a later submit
 *     is allowed to overtake an earlier one, which is the assumption being
 *     leaned on rather than a line anyone here can break.
 *
 * The first chain runs its BACKWARD before the bare sync, and that is what
 * makes the second assertion mean anything. Forward-only, the four recycled
 * [T, HID] buffers split cleanly: `makeOut` takes a data buffer then a gradient
 * buffer, the pool pops LIFO, so the second chain's writes land on the first
 * chain's gradient buffers, which a forward-only graph never touches, while the
 * first chain reads only its data buffers. Two disjoint sets, no overlap to
 * race, and the arm passes for a reason unrelated to what it tests. With the
 * backward recorded, the second chain's two data buffers are both read by work
 * still in flight: gelu's backward reads one, linear's backward reads the other
 * twice, and both feed dx and dw1, which the comparison checks. Two write-vs-read
 * overlaps, on the buffers that matter. Backward allocates nothing (linear, gelu
 * and crossEntropy all dispatch into buffers they already have), so the pool
 * assertion is unchanged.
 *
 * The gradients are read from the persistent accumulators rather than from any
 * graph output, whose buffer the bare sync() already returned to the pool.
 *
 * One dependency worth naming, because breaking it looks like an ordering
 * violation and is not: the second chain's entryFor re-queues clears for x.grad
 * and w1.grad, and the final sync() DROPS them because no backward began. Turn
 * that drop into a deferral and this gate fails with all-zero gradients.
 */
async function recycleReuseGate(gpu: WebGPUBackend) {
  const T = 24, HID = 64, OUT = 40;
  const rng = mulberry32(0xfeed);
  const x = randTensor([T, HID], rng);
  const w1 = randTensor([HID, HID], rng);
  const w2 = randTensor([OUT, HID], rng);

  // Ends in a scalar loss because `backward` seeds `loss.grad[0]` on the host:
  // a non-scalar output would never get its seed to the device.
  const targets = Array.from({ length: T }, (_, i) => (i * 7 + 3) % OUT);
  const chain = () => crossEntropy(linear(gelu(linear(x, w1)), w2), targets);

  for (const t of [x, w1, w2]) t.zeroGrad();
  backward(chain(), 1);
  const refGrads = [x, w1, w2].map((t) => t.grad.slice());

  for (const t of [x, w1, w2]) t.zeroGrad();
  // Without this the bare sync() is not empty: every touched external with a
  // gradient stages one, 32768 bytes here, and the path under test is gone.
  // train-gpu keeps both parameter groups on device for the same reason.
  for (const t of [x, w1, w2]) gpu.keepGradOnDevice(t);
  gpu.install();
  let ok = true;
  try {
    backward(chain(), 1);
    await gpu.sync(); // stages nothing, awaits nothing, recycles everything
    if (gpu.lastSyncReadbackBytes !== 0) {
      console.log(`    MISMATCH recycleReuse: sync() staged ${gpu.lastSyncReadbackBytes} bytes`);
      ok = false;
    }
    // Exactly the four [T, HID] buffers the first chain released (two ops, each
    // taking a data and a gradient buffer), so a pool that grew by a byte means
    // the recycle did not happen.
    const poolBefore = gpu.residentBytes().pool;
    gelu(linear(x, w1));
    const poolAfter = gpu.residentBytes().pool;
    if (poolAfter !== poolBefore) {
      console.log(`    MISMATCH recycleReuse: pool grew ${poolBefore} -> ${poolAfter} on reuse`);
      ok = false;
    }
    await gpu.sync();
    const names = ["x", "w1", "w2"];
    for (const [i, t] of [x, w1, w2].entries()) {
      const got = await gpu.readStateBuffer(gpu.buffersFor(t).grad, t.size);
      ok = compare(`recycleReuse.d${names[i]}`, got, refGrads[i], BWD) && ok;
    }
  } finally {
    gpu.uninstall();
  }
  if (!ok) failures++;
  console.log(
    `  ${ok ? "ok " : "FAIL"} an empty sync() recycles without corrupting in-flight work`,
  );
}

/**
 * An all-ignored batch, on the GPU, for all three losses.
 *
 * `kept` is the loss denominator, and every path clamps it with the same
 * `kept > 0 ? kept : 1` written out six times: three in autograd.ts and three in
 * webgpu.ts. Without the clamp the mean is 0/0. With one clamp missing on one
 * side, that path reports NaN while the other reports 0, and neither throws.
 *
 * `tests/gradcheck.ts` drives `every row ignored` through the two hard-target
 * losses, but only on the reference, since it runs with no backend installed. The
 * device copies of the clamp had nothing driving them, and `softCrossEntropy`
 * had nothing on either side. A masked batch is not exotic: assistant-only loss
 * masking produces one whenever a window lands entirely inside a prompt.
 *
 * What this pins is the clamp and nothing more. At `kept == 0` the numerator is
 * 0 too, so every divisor looks alike and no arm here can grip the count's
 * VALUE; that is pinned elsewhere and on both paths, by the partial-mask cases
 * above and by `chunked summed NLL` and `softCE summed NLL` in gradcheck, which
 * check `mean * kept` against an independently summed numerator.
 *
 * Delete any one of the six clamps and the matching arm fails. On this adapter
 * the device three turn NaN. WGSL does not promise that `0.0 / 0.0` is NaN,
 * and the check is `got !== 0` and `ref !== 0` independently rather than a
 * comparison, so an adapter that yields 0 there would make those three
 * mutations invisible and the reference oracle could not rescue them, being 0 too.
 */
async function allIgnoredGate(gpu: WebGPUBackend) {
  const T = 3, H = 4, V = 6, K = 2;
  const hid = randTensor([T, H], mulberry32(71));
  const w = randTensor([V, H], mulberry32(73));
  const ignored = [-1, -1, -1];
  // Every teacher row ignored too: the first slot is the marker, and the rest
  // are in-range by choice rather than by contract, since keptTeacherRows does
  // not look at slots >= 1 of an ignored row.
  // The probabilities are NONZERO on purpose: with zeros, both bodies would
  // return 0 for a second reason (`q === 0` skips the term on the reference, `q != 0.0`
  // in the kernel), and the row skip this arm is about would stop being
  // load-bearing.
  const teacherIds = [-1, 0, -1, 0, -1, 0];
  const teacherQ = [0.6, 0.4, 0.6, 0.4, 0.6, 0.4];

  // The control, and it is not optional here: `makeOut` hands back a
  // `Tensor.zeros`, so an unread host buffer is all zeros and "everything is 0"
  // is exactly this arm's pass condition. Delete the sync below and the ignored
  // arms would pass on unwritten memory. `targetRangeGate` carries the same
  // control for the same reason. These three run in the SAME sync, so they
  // cannot be satisfied by a readback the ignored three did not get.
  const scoredTargets = [0, V - 1, 1];
  const scoredIds = [0, 1, 2, 3, 4, 5];

  const ref = [
    crossEntropy(linear(hid, w), ignored).data[0],
    fusedCrossEntropy(hid, w, ignored, 2).data[0],
    softCrossEntropy(linear(hid, w), teacherIds, teacherQ, K).data[0],
    crossEntropy(linear(hid, w), scoredTargets).data[0],
    fusedCrossEntropy(hid, w, scoredTargets, 2).data[0],
    softCrossEntropy(linear(hid, w), scoredIds, teacherQ, K).data[0],
  ];

  gpu.install();
  let ok = true;
  try {
    const out = [
      crossEntropy(linear(hid, w), ignored),
      fusedCrossEntropy(hid, w, ignored, 2),
      softCrossEntropy(linear(hid, w), teacherIds, teacherQ, K),
      crossEntropy(linear(hid, w), scoredTargets),
      fusedCrossEntropy(hid, w, scoredTargets, 2),
      softCrossEntropy(linear(hid, w), scoredIds, teacherQ, K),
    ];
    // Seeded per tensor so each of the six proves individually that the readback
    // wrote it. Without this, an op that never reaches the device leaves its
    // host `Tensor.zeros` untouched and passes an arm whose expected value IS
    // zero; the scored control cannot see that, because it took the real path.
    // `NaN !== 0` fails an ignored arm and `!(Math.abs(NaN) > 1e-6)` fails a
    // control arm, so nothing here can be satisfied by an unwritten buffer.
    for (const t of out) t.data[0] = NaN;
    await gpu.sync(out);
    const names = ["dense", "fused", "softCE"];
    const got = out.map((t) => t.data[0]);
    for (let i = 3; i < got.length; i++) {
      // The control: a scored batch must be nonzero and must match the reference.
      if (!(Math.abs(got[i]) > 1e-6) || Math.abs(got[i] - ref[i]) > 1e-4) {
        console.log(`    MISMATCH allIgnored.scored.${names[i - 3]}: gpu=${got[i]} ref=${ref[i]}`);
        ok = false;
      }
    }
    for (let i = 0; i < 3; i++) {
      // `!== 0` rather than a tolerance, doing two jobs. Exact zero is guaranteed
      // here rather than hoped for: every kernel writes 0 for an ignored row and
      // the reference totals are sums over no terms, so nothing accumulates and there
      // is no float noise to absorb. And `NaN !== 0` is TRUE, so this catches a
      // dropped clamp on either side without a separate finiteness test. Written
      // the other way round, `Math.abs(got[i]) > 0` is FALSE for NaN, which is
      // the trap the first draft fell into by comparing against a NaN oracle.
      if (got[i] !== 0 || ref[i] !== 0) {
        console.log(`    MISMATCH allIgnored.${names[i]}: gpu=${got[i]} ref=${ref[i]}`);
        ok = false;
      }
    }
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} an all-ignored batch is 0 on both sides, not NaN ` +
        `(dense ${got[0]}, fused ${got[1]}, softCE ${got[2]}; ` +
        `scored control ${got[3].toFixed(4)}, ${got[4].toFixed(4)}, ${got[5].toFixed(4)})`,
    );
  } finally {
    gpu.uninstall();
  }
}

/**
 * The two checkpoint triggers, and the fact that either one fires a write.
 * The wall-clock trigger exists because a step count is a proxy for time that
 * stops holding the moment step time changes, so a long run bounds what an
 * interruption costs in minutes instead. ANDing the triggers rather than ORing
 * them would quietly stretch that bound back out to the step cadence, which is
 * a silent failure everywhere except here.
 */
async function checkpointCadence(gpu: WebGPUBackend) {
  const cfg = microConfig();
  const rngTok = mulberry32(0x5ec2);
  const tokens = Array.from({ length: 160 }, () => Math.floor(rngTok() * cfg.vocabSize));
  const hyper = { lr: 0.02, momentum: 0.95, aux: { lr: 3e-3, weightDecay: 0.0, clip: 1.0 } };

  const firedAt = async (cadence: { checkpointEvery?: number; checkpointEveryMs?: number }) => {
    const model = new Gemma3Model(cfg, mulberry32(5));
    const g = model.paramGroups();
    const hit: number[] = [];
    await trainLMGpuResident(model, gpu, {
      tokens,
      seqLen: 8,
      steps: 6,
      batchPerStep: 1,
      optimizer: new MuonGpu(gpu, g.muon, g.aux, hyper),
      logEvery: 100,
      seed: 7,
      onCheckpoint: (step) => {
        hit.push(step);
      },
      ...cadence,
    });
    return hit;
  };

  // A step takes milliseconds, so 1e-3 ms is due at every step and 1e9 ms at none.
  const cases: [string, { checkpointEvery?: number; checkpointEveryMs?: number }, number[]][] = [
    ["steps only", { checkpointEvery: 2 }, [2, 4]],
    ["wall clock only", { checkpointEveryMs: 1e-3 }, [1, 2, 3, 4, 5]],
    ["both, only steps due", { checkpointEvery: 2, checkpointEveryMs: 1e9 }, [2, 4]],
    ["both, only the clock due", { checkpointEvery: 1e9, checkpointEveryMs: 1e-3 }, [
      1,
      2,
      3,
      4,
      5,
    ]],
    ["neither set", {}, []],
    ["clock set but never due", { checkpointEveryMs: 1e9 }, []],
  ];

  for (const [why, cadence, want] of cases) {
    const got = await firedAt(cadence);
    const ok = JSON.stringify(got) === JSON.stringify(want);
    if (!ok) {
      failures++;
      console.log(`    MISMATCH ${why}: fired at [${got}], expected [${want}]`);
    }
    console.log(`  ${ok ? "ok " : "FAIL"} checkpoint cadence (${why})`);
  }
}
