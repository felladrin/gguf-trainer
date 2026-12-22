// GPU parity and integration checks for --grad-rank. The reference is the host
// math in src/train/gradrank.ts; the device path is the same helper the
// optimizer uses, plus a real linear backward and a tiny resident training run.
// Run:  bun --no-install tests/grad-rank-gpu.ts

import process from "node:process";
import { gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import { linear, mulberry32, randn, setProjectedGradients, Tensor } from "../src/model/autograd.ts";
import { gemma3 } from "../src/arch/gemma3.ts";
import {
  applyGradRank,
  clearGradRank,
  fitBasisHost,
  liftUpdateHost,
  projectGradHost,
  rowAdamStateHost,
  sketchAccumulateHost,
} from "../src/train/gradrank.ts";
import {
  GradRankGpu,
  projectedGradientGpu,
  sketchAccumulateGpu,
  srcRowAdamState,
} from "../src/backend/gradrank-gpu.ts";
import { type GpuBuffer, initWebGPU, type WebGPUBackend } from "../src/backend/webgpu.ts";
import { ceilDiv, GEMM_BM, GEMM_BN, grid2D, srcGemm } from "../src/backend/wgsl.ts";
import { reduceGroups, srcSsqPartial, srcSsqStore } from "../src/backend/adamw-gpu.ts";
import { residentWindowOpts, trainLMGpuResident } from "../src/backend/train-gpu.ts";
import { stepWindows } from "../src/train/trainer.ts";
import { AdamWGpu } from "../src/backend/adamw-gpu.ts";
import { AdamW } from "../src/train/adam.ts";

const FWD = { atol: 2e-4, rtol: 2e-3 };
const BWD = { atol: 1e-3, rtol: 1e-2 };
let failures = 0;

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

function compare(label: string, got: Float32Array, want: Float32Array, tol = BWD): boolean {
  let bad = 0;
  for (let i = 0; i < want.length; i++) {
    if (
      Math.abs(got[i] - want[i]) >
        tol.atol + tol.rtol * Math.max(Math.abs(got[i]), Math.abs(want[i]))
    ) {
      if (bad < 3) console.log(`    MISMATCH ${label}[${i}]: gpu=${got[i]} ref=${want[i]}`);
      bad++;
    }
  }
  if (bad > 0) {
    failures++;
    console.log(`  FAIL ${label} (${bad} elements)`);
    return false;
  }
  console.log(`  ok ${label}`);
  return true;
}

function randomArray(n: number, rng: () => number, scale = 0.5): Float32Array {
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = randn(rng) * scale;
  return out;
}

function state(gpu: WebGPUBackend, values: Float32Array): GpuBuffer {
  const buf = gpu.createStateBuffer(Math.max(1, values.length) * 4);
  gpu.writeStateBuffer(buf, values);
  return buf;
}

function denseDW(
  dy: Float32Array,
  x: Float32Array,
  tokens: number,
  outDim: number,
  inDim: number,
): Float32Array {
  const out = new Float32Array(outDim * inDim);
  for (let o = 0; o < outDim; o++) {
    for (let i = 0; i < inDim; i++) {
      let acc = 0;
      for (let t = 0; t < tokens; t++) acc += dy[t * outDim + o] * x[t * inDim + i];
      out[o * inDim + i] = acc;
    }
  }
  return out;
}

async function sketchParity(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x51a7);
  const tokens = 5, inDim = 7, rank = 3;
  const omega = randomArray(rank * tokens, rng);
  const x = randomArray(tokens * inDim, rng);
  const initial = randomArray(rank * inDim, rng, 0.1);
  const want = initial.slice();
  sketchAccumulateHost(omega, x, want, rank, inDim, tokens);
  const omegaBuf = state(gpu, omega);
  const xBuf = state(gpu, x);
  const sBuf = state(gpu, initial);
  sketchAccumulateGpu(gpu, omegaBuf, xBuf, sBuf, rank, inDim, tokens);
  const got = await gpu.readStateBuffer(sBuf, rank * inDim);
  compare("grad-rank sketch accumulation", got, want, FWD);
}

async function projectedParity(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x52b8);
  const tokens = 5, outDim = 4, inDim = 7, rank = 3;
  const x = randomArray(tokens * inDim, rng);
  const dy = randomArray(tokens * outDim, rng);
  const q = randomArray(rank * inDim, rng);
  const initial = randomArray(outDim * rank, rng, 0.1);
  const dense = denseDW(dy, x, tokens, outDim, inDim);
  const projected = projectGradHost(dense, outDim, inDim, q, rank);
  const want = initial.slice();
  for (let i = 0; i < want.length; i++) want[i] += 2 * projected[i];
  const xBuf = state(gpu, x);
  const dyBuf = state(gpu, dy);
  const qBuf = state(gpu, q);
  const gBuf = state(gpu, initial);
  const xqBuf = state(gpu, new Float32Array(tokens * rank));
  // Two calls model two micro-batches accumulating into the same G buffer.
  projectedGradientGpu(gpu, xBuf, dyBuf, qBuf, gBuf, xqBuf, outDim, inDim, rank, tokens);
  projectedGradientGpu(gpu, xBuf, dyBuf, qBuf, gBuf, xqBuf, outDim, inDim, rank, tokens);
  const got = await gpu.readStateBuffer(gBuf, outDim * rank);
  compare("grad-rank projected gradient accumulation", got, want);
}

async function rowAdamParity(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x53c9);
  const outDim = 2, rank = 3, inDim = 5, t = 3;
  const beta1 = 0.9, beta2 = 0.95, eps = 1e-8, lr = 0.01, clipScale = 0.7;
  const G = randomArray(outDim * rank, rng);
  const M = randomArray(outDim * rank, rng, 0.1);
  const v = randomArray(outDim, rng, 0.1);
  const U = new Float32Array(outDim * rank);
  const hyp = Float32Array.of(
    lr,
    1 - Math.pow(beta1, t),
    1 - Math.pow(beta2, t),
  );
  const scale = Float32Array.of(clipScale);
  const gBuf = state(gpu, G);
  const mBuf = state(gpu, M);
  const vBuf = state(gpu, v);
  const uBuf = state(gpu, U);
  const hypBuf = state(gpu, hyp);
  const scaleBuf = state(gpu, scale);
  const grid = grid2D(outDim);
  const dispatch = gpu.prepareDispatch(
    srcRowAdamState(outDim, rank, inDim, beta1, beta2, eps),
    [gBuf, mBuf, vBuf, uBuf, hypBuf, scaleBuf],
    grid.x,
    grid.y,
    "gradrank-test-row-adam",
  );
  dispatch();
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
  compare("grad-rank row Adam M", await gpu.readStateBuffer(mBuf, M.length), want.M);
  compare("grad-rank row Adam v", await gpu.readStateBuffer(vBuf, v.length), want.v);
  compare("grad-rank row Adam U", await gpu.readStateBuffer(uBuf, U.length), want.U);
}

async function liftParity(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x54da);
  const outDim = 3, inDim = 5, rank = 2;
  const W = randomArray(outDim * inDim, rng);
  const U = randomArray(outDim * rank, rng);
  const Q = randomArray(rank * inDim, rng);
  const want = W.slice();
  liftUpdateHost(want, U, Q, outDim, inDim, rank);
  const uBuf = state(gpu, U);
  const qBuf = state(gpu, Q);
  const wBuf = state(gpu, W);
  const dispatch = gpu.prepareGemm("NN", true, outDim, inDim, rank, uBuf, qBuf, wBuf);
  dispatch();
  compare("grad-rank lift update", await gpu.readStateBuffer(wBuf, W.length), want, FWD);
}

async function linearProjectedBackward(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x55eb);
  const tokens = 4, outDim = 5, inDim = 6, rank = 3;
  const xData = randomArray(tokens * inDim, rng);
  const wData = randomArray(outDim * inDim, rng);
  const gradOut = randomArray(tokens * outDim, rng);
  const S = randomArray(rank * inDim, rng);
  const Q = fitBasisHost(S, rank, inDim, mulberry32(88));

  const xRef = Tensor.zeros([tokens, inDim], true);
  const wRef = Tensor.zeros([outDim, inDim], true);
  xRef.data.set(xData);
  wRef.data.set(wData);
  const refOut = linear(xRef, wRef);
  refOut.grad.set(gradOut);
  refOut._backward();
  const expectedG = projectGradHost(wRef.grad, outDim, inDim, Q, rank);

  const xGpu = Tensor.zeros([tokens, inDim], true);
  const wGpu = Tensor.zeros([outDim, inDim], false);
  xGpu.data.set(xData);
  wGpu.data.set(wData);
  const qBuf = state(gpu, Q);
  const gBuf = state(gpu, new Float32Array(outDim * rank));
  const xqBuf = state(gpu, new Float32Array(tokens * rank));
  let calls = 0;
  setProjectedGradients(
    new Map([[wGpu, {
      rank,
      inDim,
      outDim,
      Q,
      G: new Float32Array(outDim * rank),
      device: {
        backward: (xBuf, dyBuf, t) => {
          calls++;
          projectedGradientGpu(
            gpu,
            xBuf as GpuBuffer,
            dyBuf as GpuBuffer,
            qBuf,
            gBuf,
            xqBuf,
            outDim,
            inDim,
            rank,
            t,
          );
        },
        sketch: () => {
          throw new Error("calibration sketch must not run during an ordinary backward");
        },
      },
    }]]),
  );
  gpu.install();
  try {
    const out = linear(xGpu, wGpu);
    out.grad.set(gradOut);
    gpu.seedGradFromHost(out);
    out._backward();
    await gpu.sync([out]);
    const gotG = await gpu.readStateBuffer(gBuf, outDim * rank);
    compare("linear projected callback G", gotG, expectedG);
    compare("linear projected callback dX", xGpu.grad, xRef.grad);
    ok(calls === 1, `projected callback ran once, got ${calls}`);
    ok(wGpu.grad.every((v) => v === 0), "projected linear skipped dense weight grad");
    console.log("  ok linear projected callback invoked once and dense dW skipped");
  } finally {
    gpu.uninstall();
    setProjectedGradients(new Map());
  }
}

async function diagnosticParity(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x58d1);
  const tokens = 5, outDim = 4, inDim = 7, rank = 3;
  const x = randomArray(tokens * inDim, rng);
  const dy = randomArray(tokens * outDim, rng);
  const S = randomArray(rank * inDim, rng);
  const Q = fitBasisHost(S, rank, inDim, mulberry32(91));
  const dense = denseDW(dy, x, tokens, outDim, inDim);
  const projected = projectGradHost(dense, outDim, inDim, Q, rank);
  const xBuf = state(gpu, x), dyBuf = state(gpu, dy), qBuf = state(gpu, Q);
  const denseBuf = state(gpu, new Float32Array(outDim * inDim));
  const projectedBuf = state(gpu, new Float32Array(outDim * rank));
  const xqBuf = state(gpu, new Float32Array(tokens * rank));
  gpu.dispatchNow(
    srcGemm("TN", false, outDim, inDim, tokens),
    [dyBuf, xBuf, denseBuf],
    ceilDiv(inDim, GEMM_BN),
    ceilDiv(outDim, GEMM_BM),
    "gradrank-test-diag-dense",
  );
  projectedGradientGpu(gpu, xBuf, dyBuf, qBuf, projectedBuf, xqBuf, outDim, inDim, rank, tokens);
  const partialBuf = state(
    gpu,
    new Float32Array(Math.max(reduceGroups(outDim * inDim), reduceGroups(outDim * rank))),
  );
  const diagBuf = state(gpu, new Float32Array(2));
  const groupsDW = reduceGroups(outDim * inDim), groupsG = reduceGroups(outDim * rank);
  gpu.prepareDispatch(srcSsqPartial(outDim * inDim, groupsDW), [denseBuf, partialBuf], groupsDW)();
  gpu.prepareDispatch(srcSsqStore(groupsDW, 0), [partialBuf, diagBuf], 1)();
  gpu.prepareDispatch(srcSsqPartial(outDim * rank, groupsG), [projectedBuf, partialBuf], groupsG)();
  gpu.prepareDispatch(srcSsqStore(groupsG, 1), [partialBuf, diagBuf], 1)();
  const got = await gpu.readStateBuffer(diagBuf, 2);
  const sum = (a: Float32Array) => a.reduce((acc, x) => acc + x * x, 0);
  compare("grad-rank diagnostic dense SSQ", got.slice(0, 1), Float32Array.of(sum(dense)), FWD);
  compare(
    "grad-rank diagnostic projected SSQ",
    got.slice(1, 2),
    Float32Array.of(sum(projected)),
    FWD,
  );
  const expectedKeep = Math.sqrt(sum(projected) / sum(dense));
  const gotKeep = Math.sqrt(got[1] / got[0]);
  ok(Math.abs(gotKeep - expectedKeep) < 1e-3, `diagnostic keep ${gotKeep} vs ${expectedKeep}`);
  console.log(`  ok grad-rank diagnostic keep fraction ${gotKeep.toFixed(4)}`);
}

async function combinedClipParity(gpu: WebGPUBackend): Promise<void> {
  const rng = mulberry32(0x56fc);
  const opts = { lr: 0.005, beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: 0, clip: 0.5 };
  const base = randomArray(4, rng, 0.2);
  const extra = randomArray(6, rng, 0.4);
  const refParam = new Tensor(base.slice(), [4], true);
  const refOpt = new AdamW([refParam], { ...opts, clip: 0 });
  const gpuParam = new Tensor(base.slice(), [4], true);
  const extraBuf = state(gpu, new Float32Array(extra.length));
  const gpuOpt = new AdamWGpu(gpu, [gpuParam], opts, [
    { size: extra.length, grad: extraBuf },
  ]);
  const gradScale = [2.0, 0.05];
  for (const scale of gradScale) {
    const grad = randomArray(refParam.size, rng, scale);
    const extraGrad = randomArray(extra.length, rng, scale);
    refParam.grad.set(grad);
    let sq = 0;
    for (const x of grad) sq += x * x;
    for (const x of extraGrad) sq += x * x;
    const norm = Math.sqrt(sq);
    const clipScale = norm > opts.clip ? opts.clip / (norm + 1e-12) : 1;
    for (let i = 0; i < grad.length; i++) refParam.grad[i] = grad[i] * clipScale;
    refOpt.step();

    gpuParam.grad.set(grad);
    gpu.seedGradFromHost(gpuParam);
    gpu.writeStateBuffer(extraBuf, extraGrad);
    gpuOpt.recordStep();
    await gpu.sync();
    // The step line's grad norm is the clip's input: the projected grads included.
    const reported = await gpuOpt.gradNorm();
    ok(
      reported !== null && Math.abs(reported - norm) <= 1e-4 * norm,
      `combined clip grad norm ${reported} vs ${norm}`,
    );
  }
  await gpuOpt.syncWeightsToHost();
  compare("grad-rank combined clip aux weights", gpuParam.data, refParam.data);
}

async function tinyTrainingGate(gpu: WebGPUBackend): Promise<void> {
  const model = gemma3.build(gemma3.tinyConfig(16), mulberry32(1234));
  const before = model.params().map((p) => p.data.slice());
  const handle = applyGradRank(model, 2, 1);
  const opt = new GradRankGpu(gpu, model, handle, {
    lr: 0.001,
    aux: { lr: 0.001, weightDecay: 0, clip: 1 },
    seqLen: 4,
    startStep: 0,
  });
  const tokens = Array.from({ length: 40 }, (_, i) => i % 16);
  // The refit calibrates on the window the step trains on first: record what
  // it is given, to compare with the step's first seeded draw.
  const refitWindows: number[][] = [];
  const refit = opt.beforeStep.bind(opt);
  opt.beforeStep = (step, ids) => {
    refitWindows.push([...ids]);
    return refit(step, ids);
  };
  const runOpts = { tokens, seqLen: 4, steps: 2, batchPerStep: 2, seed: 7 };
  const hist = await trainLMGpuResident(model, gpu, { ...runOpts, optimizer: opt, logEvery: 1 });
  const firstDraws = [0, 1].map((s) =>
    stepWindows(residentWindowOpts(runOpts, tokens.length, s)).map((d) => d.start)
  );
  ok(
    refitWindows.length === 2 &&
      refitWindows.every((w, s) =>
        JSON.stringify(w) === JSON.stringify(tokens.slice(firstDraws[s][0], firstDraws[s][0] + 4))
      ),
    `the refit sees each step's first seeded window (starts ${JSON.stringify(firstDraws)}, ` +
      `refit ${JSON.stringify(refitWindows)})`,
  );
  ok(
    hist.length === 2 && hist.every((h) => Number.isFinite(h.loss)),
    "tiny grad-rank losses finite",
  );
  let changed = 0;
  for (let i = 0; i < model.params().length; i++) {
    const p = model.params()[i];
    for (let j = 0; j < p.data.length; j++) {
      if (Math.abs(p.data[j] - before[i][j]) > 1e-8) changed++;
    }
  }
  ok(changed > 0, "tiny grad-rank training changed dense weights");
  for (const p of handle.auxParams) ok(p.requiresGrad, "tiny grad-rank norm remains trainable");
  clearGradRank(model);
  console.log("  ok tiny grad-rank resident training (2 steps, dense weights updated)");
}

async function main(): Promise<void> {
  const loadError = gpuRuntimeLoadError();
  if (loadError) throw loadError;
  const gpu = await initWebGPU();
  if (!gpu) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("SKIP: no GPU adapter found, so grad-rank GPU checks were not run");
    return;
  }
  console.log(`=== grad-rank GPU checks (adapter: ${gpu.adapterName}) ===`);
  await sketchParity(gpu);
  await projectedParity(gpu);
  await rowAdamParity(gpu);
  await liftParity(gpu);
  await linearProjectedBackward(gpu);
  await diagnosticParity(gpu);
  await combinedClipParity(gpu);
  await tinyTrainingGate(gpu);
  if (failures > 0) throw new Error(`${failures} grad-rank GPU checks failed`);
  console.log("grad-rank-gpu: all assertions passed");
}

main().catch((e) => {
  console.error("GRAD-RANK GPU FAILED:", e);
  process.exit(1);
});
