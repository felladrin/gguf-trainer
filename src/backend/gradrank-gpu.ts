// Device-resident optimizer for `--grad-rank`.
//
// The dense weights stay on the GPU and are updated only through their fitted
// basis: G = dY^T (X Q^T), a row-wise Adam state in that basis, and W += U Q.
// The sketch and both projected products reuse the backend's tiled GEMM; the
// only new arithmetic kernel is the row-wise Adam state update. There is no
// [out, in] gradient allocation for a projected weight: its autograd weight is
// frozen, so the backend's frozen stub is used and G lives here instead.
//
// A refit is a forward-only calibration pass over the step's first input
// window. Its linear hook sketches S += Omega X for every projected matrix;
// the host fits Q from S, uploads it, and carries momentum through Q_old Q_new^T.
// The diagnostic on a refit step builds the dense dW of the first micro-batch
// once, reduces it and the matching projected G on device, and reads back two
// floats per projection to report the kept fraction.

import { linear, projectedGradFor, setLinearForwardHook } from "../model/autograd.ts";
import type { LinearForwardHook, ProjectedGrad } from "../model/autograd.ts";
import type { LanguageModel } from "../model/arch.ts";
import type { AdamOpts } from "../train/adam.ts";
import {
  applyGradRank,
  fitBasisHost,
  generateOmega,
  type GradRankHandle,
  type GradRankProjection,
  gradRankRng,
} from "../train/gradrank.ts";
import { AdamWGpu, reduceGroups, srcSsqPartial, srcSsqStore } from "./adamw-gpu.ts";
import {
  bindF32,
  ceilDiv,
  f32lit,
  GEMM_BM,
  GEMM_BN,
  grid2D,
  srcElementwise,
  srcGemm,
} from "./wgsl.ts";
import type { GpuBuffer, WebGPUBackend } from "./webgpu.ts";

export interface GradRankGpuOpts {
  lr: number;
  aux: AdamOpts;
  seqLen: number;
  startStep?: number;
  seed?: number;
}

interface ProjectionState {
  p: GradRankProjection;
  pg: ProjectedGrad;
  q: GpuBuffer;
  qAlt: GpuBuffer;
  s: GpuBuffer;
  omega: GpuBuffer | null;
  m: GpuBuffer;
  v: GpuBuffer;
  g: GpuBuffer;
  diagG: GpuBuffer;
  rng: (() => number) | null;
  diagDone: boolean;
  zeroG: () => void;
  zeroS: () => void;
  rowAdam: () => void;
  lift: () => void;
  carryP: () => void;
  carryM: () => void;
  copyM: () => void;
  copyQ: () => void;
  diagDWPartial: () => void;
  diagDWStore: () => void;
  diagGPartial: () => void;
  diagGStore: () => void;
}

/** S += Omega X, using the backend's live-buffer dispatch path. */
export function sketchAccumulateGpu(
  gpu: WebGPUBackend,
  omega: GpuBuffer,
  input: GpuBuffer,
  s: GpuBuffer,
  rank: number,
  inDim: number,
  tokens: number,
): void {
  gpu.dispatchNow(
    srcGemm("NN", true, rank, inDim, tokens),
    [omega, input, s],
    ceilDiv(inDim, GEMM_BN),
    ceilDiv(rank, GEMM_BM),
    "gradrank-sketch",
  );
}

/** XQ = X Q^T and G += dY^T XQ, with live activation buffers. */
export function projectedGradientGpu(
  gpu: WebGPUBackend,
  x: GpuBuffer,
  dy: GpuBuffer,
  q: GpuBuffer,
  g: GpuBuffer,
  xq: GpuBuffer,
  outDim: number,
  inDim: number,
  rank: number,
  tokens: number,
): void {
  gpu.dispatchNow(
    srcGemm("NT", false, tokens, rank, inDim),
    [x, q, xq],
    ceilDiv(rank, GEMM_BN),
    ceilDiv(tokens, GEMM_BM),
    "gradrank-xq",
  );
  gpu.dispatchNow(
    srcGemm("TN", true, outDim, rank, tokens),
    [dy, xq, g],
    ceilDiv(rank, GEMM_BN),
    ceilDiv(outDim, GEMM_BM),
    "gradrank-projected-grad",
  );
}

function elementwiseOp(
  gpu: WebGPUBackend,
  bindings: string[],
  n: number,
  body: string,
  buffers: GpuBuffer[],
  label: string,
): () => void {
  const grid = grid2D(n);
  return gpu.prepareDispatch(srcElementwise(bindings, n, body), buffers, grid.x, grid.y, label);
}

function zeroOp(gpu: WebGPUBackend, buf: GpuBuffer, n: number, label: string): () => void {
  return elementwiseOp(
    gpu,
    [bindF32(0, "DST", "read_write")],
    n,
    "DST[i] = 0.0;",
    [buf],
    label,
  );
}

function copyOp(
  gpu: WebGPUBackend,
  src: GpuBuffer,
  dst: GpuBuffer,
  n: number,
  label: string,
): () => void {
  return elementwiseOp(
    gpu,
    [bindF32(0, "SRC", "read"), bindF32(1, "DST", "read_write")],
    n,
    "DST[i] = SRC[i];",
    [src, dst],
    label,
  );
}

/** One thread per matrix row: clip, update M/v, and write the lifted update U. */
export function srcRowAdamState(
  outDim: number,
  rank: number,
  inDim: number,
  beta1: number,
  beta2: number,
  eps: number,
): string {
  const grid = grid2D(outDim);
  return `
${bindF32(0, "GB", "read")}
${bindF32(1, "MB", "read_write")}
${bindF32(2, "VB", "read_write")}
${bindF32(3, "UB", "read_write")}
${bindF32(4, "HYP", "read")}
${bindF32(5, "SCALE", "read")}
const ROWS: u32 = ${outDim}u; const RANK: u32 = ${rank}u;
const B1: f32 = ${f32lit(beta1)}; const B2: f32 = ${f32lit(beta2)}; const EPS: f32 = ${f32lit(eps)};
const ROOT: f32 = ${f32lit(Math.sqrt(inDim / rank))};
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y * ${grid.roww}u + gid.x;
  if (row >= ROWS) { return; }
  let base = row * RANK;
  var sq = 0.0;
  for (var k = 0u; k < RANK; k++) {
    let g = GB[base + k] * SCALE[0];
    let m = B1 * MB[base + k] + (1.0 - B1) * g;
    MB[base + k] = m;
    sq = sq + g * g;
  }
  let v = B2 * VB[row] + (1.0 - B2) * (sq / f32(RANK));
  VB[row] = v;
  let denom = sqrt(v / HYP[2]) + EPS;
  let fac = -HYP[0] * ROOT / (HYP[1] * denom);
  for (var k = 0u; k < RANK; k++) {
    UB[base + k] = fac * MB[base + k];
  }
}`;
}

/**
 * GPU optimizer for one `--grad-rank` handle. `recordStep` is async because a
 * refit diagnostic reads its two-float reduction buffer back before recording
 * the optimizer dispatches; the resident trainer awaits it.
 */
export class GradRankGpu {
  readonly handle: GradRankHandle;
  private gpu: WebGPUBackend;
  private model: LanguageModel;
  private opts: GradRankGpuOpts;
  private states: ProjectionState[] = [];
  private aux: AdamWGpu;
  private hyp: GpuBuffer;
  private xq: GpuBuffer;
  private u: GpuBuffer;
  private p: GpuBuffer;
  private mnew: GpuBuffer;
  private diagDW: GpuBuffer;
  private diagPartial: GpuBuffer;
  private diagSsq: GpuBuffer;
  private lrScale = 1;
  private t = 0;
  private diagPending = false;
  private diagActive = false;

  constructor(
    gpu: WebGPUBackend,
    model: LanguageModel,
    handle: GradRankHandle,
    opts: GradRankGpuOpts,
  ) {
    if (handle.projections.length === 0) {
      throw new Error("--grad-rank: the model has no 2-D muon projections to project");
    }
    if (!Number.isInteger(opts.seqLen) || opts.seqLen <= 0) {
      throw new Error(`--grad-rank: seqLen must be a positive integer, got ${opts.seqLen}`);
    }
    this.gpu = gpu;
    this.model = model;
    this.handle = handle;
    this.opts = opts;
    const stateBuffer = (elems: number): GpuBuffer => gpu.createStateBuffer(Math.max(1, elems) * 4);
    const maxRank = Math.max(...handle.projections.map((p) => p.rank));
    const maxOutRank = Math.max(...handle.projections.map((p) => p.outDim * p.rank));
    const maxOutIn = Math.max(...handle.projections.map((p) => p.outDim * p.inDim));
    const maxGroups = Math.max(
      ...handle.projections.flatMap((
        p,
      ) => [reduceGroups(p.outDim * p.inDim), reduceGroups(p.outDim * p.rank)]),
    );

    this.xq = stateBuffer(opts.seqLen * maxRank);
    this.u = stateBuffer(maxOutRank);
    this.p = stateBuffer(maxRank * maxRank);
    this.mnew = stateBuffer(maxOutRank);
    this.diagDW = stateBuffer(maxOutIn);
    this.diagPartial = stateBuffer(maxGroups);
    this.diagSsq = stateBuffer(handle.projections.length * 2);
    this.hyp = stateBuffer(3);

    for (let i = 0; i < handle.projections.length; i++) {
      const p = handle.projections[i];
      const pg = projectedGradFor(p.weight);
      if (!pg) throw new Error(`--grad-rank: no projected map entry for projection ${i}`);
      const q = stateBuffer(p.rank * p.inDim);
      const qAlt = stateBuffer(p.rank * p.inDim);
      const s = stateBuffer(p.rank * p.inDim);
      const m = stateBuffer(p.outDim * p.rank);
      const v = stateBuffer(p.outDim);
      const g = stateBuffer(p.outDim * p.rank);
      const diagG = stateBuffer(p.outDim * p.rank);
      const state: ProjectionState = {
        p,
        pg,
        q,
        qAlt,
        s,
        omega: null,
        m,
        v,
        g,
        diagG,
        rng: null,
        diagDone: false,
        zeroG: zeroOp(gpu, g, p.outDim * p.rank, "gradrank-zero-g"),
        zeroS: zeroOp(gpu, s, p.rank * p.inDim, "gradrank-zero-s"),
        rowAdam: () => {},
        lift: () => {},
        carryP: () => {},
        carryM: () => {},
        copyM: () => {},
        copyQ: () => {},
        diagDWPartial: () => {},
        diagDWStore: () => {},
        diagGPartial: () => {},
        diagGStore: () => {},
      };
      this.states.push(state);
    }

    const extraClip = this.states.map((s) => ({
      size: s.p.outDim * s.p.rank,
      grad: s.g,
    }));
    this.aux = new AdamWGpu(gpu, handle.auxParams, opts.aux, extraClip);
    const scale = this.aux.clipScaleBuffer();
    const beta1 = opts.aux.beta1 ?? 0.9;
    const beta2 = opts.aux.beta2 ?? 0.95;
    const eps = opts.aux.eps ?? 1e-8;

    for (let i = 0; i < this.states.length; i++) {
      const s = this.states[i];
      const { p } = s;
      const nDW = p.outDim * p.inDim;
      const nG = p.outDim * p.rank;
      const groupsDW = reduceGroups(nDW);
      const groupsG = reduceGroups(nG);
      s.rowAdam = gpu.prepareDispatch(
        srcRowAdamState(p.outDim, p.rank, p.inDim, beta1, beta2, eps),
        [s.g, s.m, s.v, this.u, this.hyp, scale],
        grid2D(p.outDim).x,
        grid2D(p.outDim).y,
        "gradrank-row-adam",
      );
      s.lift = gpu.prepareGemm(
        "NN",
        true,
        p.outDim,
        p.inDim,
        p.rank,
        this.u,
        s.q,
        gpu.buffersFor(p.weight).data,
        "gradrank-lift",
      );
      // P = Q_old Q_new^T, M_new = M P, then copy both back. The first refit
      // has Q_old = 0 and M = 0, so the same path is the initialization.
      s.carryP = gpu.prepareGemm("NT", false, p.rank, p.rank, p.inDim, s.q, s.qAlt, this.p);
      s.carryM = gpu.prepareGemm("NN", false, p.outDim, p.rank, p.rank, s.m, this.p, this.mnew);
      s.copyM = copyOp(gpu, this.mnew, s.m, nG, "gradrank-copy-m");
      s.copyQ = copyOp(gpu, s.qAlt, s.q, p.rank * p.inDim, "gradrank-copy-q");
      // Diagnostic reductions are persistent-buffer dispatches; the dense and
      // projected products themselves are recorded by the live backward hook.
      s.diagDWPartial = gpu.prepareDispatch(
        srcSsqPartial(nDW, groupsDW),
        [this.diagDW, this.diagPartial],
        groupsDW,
        1,
        "gradrank-diag-dw-partial",
      );
      s.diagDWStore = gpu.prepareDispatch(
        srcSsqStore(groupsDW, i * 2),
        [this.diagPartial, this.diagSsq],
        1,
        1,
        "gradrank-diag-dw-store",
      );
      s.diagGPartial = gpu.prepareDispatch(
        srcSsqPartial(nG, groupsG),
        [s.diagG, this.diagPartial],
        groupsG,
        1,
        "gradrank-diag-g-partial",
      );
      s.diagGStore = gpu.prepareDispatch(
        srcSsqStore(groupsG, i * 2 + 1),
        [this.diagPartial, this.diagSsq],
        1,
        1,
        "gradrank-diag-g-store",
      );
      s.pg.device = {
        backward: (xBuf, dyBuf, tokens) =>
          this.projectedBackward(s, xBuf as GpuBuffer, dyBuf as GpuBuffer, tokens),
        sketch: (inputBuf, tokens) => this.sketch(s, inputBuf as GpuBuffer, tokens),
      };
    }
  }

  private sketch(s: ProjectionState, input: GpuBuffer, tokens: number): void {
    if (tokens !== this.opts.seqLen) {
      throw new Error(`grad-rank sketch: expected ${this.opts.seqLen} tokens, got ${tokens}`);
    }
    const { p } = s;
    if (!s.omega) throw new Error("grad-rank sketch: Omega buffer is not active");
    sketchAccumulateGpu(this.gpu, s.omega, input, s.s, p.rank, p.inDim, tokens);
  }

  private projectedBackward(
    s: ProjectionState,
    x: GpuBuffer,
    dy: GpuBuffer,
    tokens: number,
  ): void {
    if (tokens !== this.opts.seqLen) {
      throw new Error(`grad-rank backward: expected ${this.opts.seqLen} tokens, got ${tokens}`);
    }
    const { p } = s;
    // Both inputs are live activation buffers, so the helper deliberately uses
    // one-off dispatches rather than cached bind groups.
    projectedGradientGpu(
      this.gpu,
      x,
      dy,
      s.q,
      s.g,
      this.xq,
      p.outDim,
      p.inDim,
      p.rank,
      tokens,
    );
    if (!this.diagActive || s.diagDone) return;
    // One dense dW for this projection and this micro-batch, then the matching
    // projected G. The reductions run immediately, so the shared dense scratch
    // can be reused by the next projection without a per-matrix allocation.
    this.gpu.dispatchNow(
      srcGemm("TN", false, p.outDim, p.inDim, tokens),
      [dy, x, this.diagDW],
      ceilDiv(p.inDim, GEMM_BN),
      ceilDiv(p.outDim, GEMM_BM),
      "gradrank-diag-dense",
    );
    this.gpu.dispatchNow(
      srcGemm("TN", false, p.outDim, p.rank, tokens),
      [dy, this.xq, s.diagG],
      ceilDiv(p.rank, GEMM_BN),
      ceilDiv(p.outDim, GEMM_BM),
      "gradrank-diag-projected",
    );
    s.diagDWPartial();
    s.diagDWStore();
    s.diagGPartial();
    s.diagGStore();
    s.diagDone = true;
  }

  /** The trainer calls this before each micro-batch; only b=0 carries the diagnostic. */
  setMicroBatch(b: number): void {
    this.diagActive = this.diagPending && b === 0;
    if (b === 0) {
      for (const s of this.states) s.diagDone = false;
    }
  }

  zeroGrad(): void {
    this.aux.zeroGrad();
    for (const s of this.states) s.zeroG();
  }

  setLrScale(scale: number): void {
    this.lrScale = scale;
    this.aux.setLrScale(scale);
  }

  /**
   * Refit at local steps 0, E, 2E, ... . The calibration forward is the only
   * extra forward in a refit step; its rng is the projection's own seeded stream,
   * never the trainer's batch rng.
   */
  async beforeStep(step: number, firstInputIds: number[]): Promise<void> {
    const refit = step % this.handle.refitEvery === 0;
    this.diagPending = refit;
    this.diagActive = false;
    for (const s of this.states) s.diagDone = false;
    if (!refit) return;
    const refitIndex = Math.floor(((this.opts.startStep ?? 0) + step) / this.handle.refitEvery);
    const seed = this.opts.seed ?? 4321;
    for (let i = 0; i < this.states.length; i++) {
      const s = this.states[i];
      const rng = gradRankRng(seed, i, refitIndex);
      s.rng = rng;
      const omega = generateOmega(rng, s.p.rank, this.opts.seqLen);
      s.omega = this.gpu.uploadTransientF32(omega);
      s.zeroS();
    }
    const hook: LinearForwardHook = (weight, input, inputData) => {
      const pg = projectedGradFor(weight);
      if (pg?.device) pg.device.sketch(inputData, input.shape[0]);
    };
    setLinearForwardHook(hook);
    try {
      if (this.model.forwardToReadout) {
        const { hidden, readout } = this.model.forwardToReadout(firstInputIds);
        // All registered architectures keep the readout in aux. If a future one
        // projects it, finish the forward so its input is sketched too.
        if (this.handle.projections.some((p) => p.weight === readout)) linear(hidden, readout);
      } else {
        this.model.forward(firstInputIds);
      }
    } finally {
      setLinearForwardHook(null);
    }
    await this.gpu.sync([]);
    for (const s of this.states) s.omega = null;

    for (const s of this.states) {
      if (!s.rng) throw new Error("grad-rank refit: missing projection rng");
      const sketch = await this.gpu.readStateBuffer(s.s, s.p.rank * s.p.inDim);
      const q = fitBasisHost(sketch, s.p.rank, s.p.inDim, s.rng);
      this.gpu.writeStateBuffer(s.qAlt, q);
      s.rng = null;
    }
    for (const s of this.states) {
      s.carryP();
      s.carryM();
      s.copyM();
      s.copyQ();
    }
    await this.gpu.sync([]);
  }

  /** Read the refit diagnostic, then record aux AdamW and projected rowAdam+lift. */
  async recordStep(): Promise<void> {
    if (this.diagPending) {
      const diag = await this.gpu.readStateBuffer(this.diagSsq, this.states.length * 2);
      for (let i = 0; i < this.states.length; i++) {
        const s = this.states[i];
        const dense = diag[i * 2];
        const projected = diag[i * 2 + 1];
        const keep = dense > 0 ? Math.sqrt(projected / dense) : 0;
        console.log(
          `Grad rank diag: projection ${i} [${s.p.outDim}x${s.p.inDim}] rank ${s.p.rank} ` +
            `||dW Q^T Q||/||dW||=${keep.toFixed(4)}`,
        );
      }
      this.diagPending = false;
    }
    this.t += 1;
    const beta1 = this.opts.aux.beta1 ?? 0.9;
    const beta2 = this.opts.aux.beta2 ?? 0.95;
    const bc1 = 1 - Math.pow(beta1, this.t);
    const bc2 = 1 - Math.pow(beta2, this.t);
    this.gpu.writeStateBuffer(
      this.hyp,
      Float32Array.of(this.opts.lr * this.lrScale, bc1, bc2),
    );
    this.aux.recordStep();
    for (const s of this.states) {
      s.rowAdam();
      s.lift();
    }
  }

  /**
   * The AdamW clip's input at the last step. The projected gradients share that
   * clip, so the norm covers them as well as the aux group.
   */
  auxGradNorm(): Promise<number | null> {
    return this.aux.gradNorm();
  }

  async syncWeightsToHost(): Promise<void> {
    await this.gpu.sync([
      ...this.states.map((s) => s.p.weight),
      ...this.handle.auxParams,
    ]);
  }
}

/** Convenience for callers that already have a model but not a handle. */
export function makeGradRankGpu(
  gpu: WebGPUBackend,
  model: LanguageModel,
  rank: number,
  refitEvery: number,
  opts: GradRankGpuOpts,
): GradRankGpu {
  const handle = applyGradRank(model, rank, refitEvery);
  return new GradRankGpu(gpu, model, handle, opts);
}
