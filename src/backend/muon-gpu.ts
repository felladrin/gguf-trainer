// GPU-resident Muon: the exact math of ../train/muon.ts (momentum, optional
// Nesterov, quintic Newton–Schulz, sqrt(rows/cols) scaling) expressed as GPU
// dispatches, so Muon-group weights, momentum, and gradients never cross the
// PCIe/host boundary during training. The reference implementation is the spec; the
// only differences here are f32 accumulation order (GEMM tiles, tree
// reductions), which the parity gates in tests/gpu-parity.ts bound.
//
// Why not implement Optimizer from ../train/optimizer.ts: step() there is
// synchronous and host-side. This class instead RECORDS its dispatches into
// the backend's shared encoder: call recordStep() after all backward passes
// of a step and before the next forward, so in queue order the optimizer
// consumes gradients after backward completes and lands weight updates before
// the next forward reads them, and both before the next step's deferred grad
// clears (flushed when the next backward begins). The aux group (embeddings,
// head, norms) is now device-resident too via AdamWGpu (./adamw-gpu.ts), so
// recordStep() steps both groups and nothing but loss scalars is read back.
//
// State buffers come from createStateBuffer(): outside the pool, so nothing
// here is recycled at sync(), and momentum starts at guaranteed zero.

import { openReader, writeFilePieces } from "../io.ts";
import { Tensor } from "../model/autograd.ts";
import type { AdamOpts } from "../train/adam.ts";
import { AdamWGpu } from "./adamw-gpu.ts";
import { bindF32, ceilDiv, f32lit, grid2D } from "./wgsl.ts";
import type { GpuBuffer, WebGPUBackend } from "./webgpu.ts";

export interface MuonGpuOpts {
  lr: number;
  momentum?: number; // default 0.95
  nesterov?: boolean; // default true
  nsSteps?: number; // Newton-Schulz iterations, default 5
  aux: AdamOpts; // AdamW settings for the non-Muon param group (host-side)
}

// Same quintic coefficients as ../train/muon.ts.
const NS_A = 3.4445;
const NS_B = -4.7750;
const NS_C = 2.0315;

// Frobenius-norm reduction sizing: stage 1 writes one partial per workgroup,
// stage 2 folds the partials in a single workgroup, so cap the partial count
// at one workgroup's width.
const RED_WG = 256;
function reduceGroups(n: number): number {
  return Math.min(RED_WG, ceilDiv(n, RED_WG));
}

// --- WGSL sources (shapes/hyperparams baked, matching the backend's style) ------

/** buf = m·buf + grad; U = nesterov ? grad + m·buf : buf (buf already updated). */
function srcMomentum(n: number, momentum: number, nesterov: boolean): string {
  return `
${bindF32(0, "GB", "read")}
${bindF32(1, "BUF", "read_write")}
${bindF32(2, "UB", "read_write")}
const N: u32 = ${n}u; const M: f32 = ${f32lit(momentum)};
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * ${grid2D(n).roww}u + gid.x;
  if (i >= N) { return; }
  BUF[i] = M * BUF[i] + GB[i];
  UB[i] = ${nesterov ? "GB[i] + M * BUF[i]" : "BUF[i]"};
}`;
}

/** Stage 1 of sum-of-squares: one grid-strided partial sum per workgroup. */
function srcSumSqPartial(n: number, groups: number): string {
  return `
${bindF32(0, "UB", "read")}
${bindF32(1, "PART", "read_write")}
const N: u32 = ${n}u; const STRIDE: u32 = ${groups * RED_WG}u;
var<workgroup> red: array<f32, ${RED_WG}>;
@compute @workgroup_size(${RED_WG})
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) li: vec3<u32>) {
  var s = 0.0;
  for (var i = wg.x * ${RED_WG}u + li.x; i < N; i += STRIDE) { let v = UB[i]; s = s + v * v; }
  red[li.x] = s;
  workgroupBarrier();
  var off = ${RED_WG / 2}u;
  loop {
    if (li.x < off) { red[li.x] = red[li.x] + red[li.x + off]; }
    workgroupBarrier();
    if (off == 1u) { break; }
    off = off / 2u;
  }
  if (li.x == 0u) { PART[wg.x] = red[0]; }
}`;
}

/** Stage 2: fold the partials and store the Frobenius norm (sqrt of total). */
function srcSumSqFinal(groups: number): string {
  return `
${bindF32(0, "PART", "read")}
${bindF32(1, "NORM", "read_write")}
const G: u32 = ${groups}u;
var<workgroup> red: array<f32, ${RED_WG}>;
@compute @workgroup_size(${RED_WG})
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var s = 0.0;
  for (var i = li.x; i < G; i += ${RED_WG}u) { s = s + PART[i]; }
  red[li.x] = s;
  workgroupBarrier();
  var off = ${RED_WG / 2}u;
  loop {
    if (li.x < off) { red[li.x] = red[li.x] + red[li.x + off]; }
    workgroupBarrier();
    if (off == 1u) { break; }
    off = off / 2u;
  }
  if (li.x == 0u) { NORM[0] = sqrt(red[0]); }
}`;
}

/**
 * X = (flip ? Uᵀ : U) / (frob + 1e-7): move U ([m,n]) into the Newton–Schulz
 * working orientation (smaller first dim) and Frobenius-normalize, exactly as
 * the reference newtonSchulz() prologue.
 */
function srcNormalize(m: number, n: number, flip: boolean): string {
  // When flipped X is [n,m], so X[row,col] = U[col,row] = UB[col*n + row].
  const load = flip ? "UB[col * NCOLS + row]" : "UB[i]";
  return `
${bindF32(0, "UB", "read")}
${bindF32(1, "NORM", "read")}
${bindF32(2, "XB", "read_write")}
const N: u32 = ${m * n}u; const C: u32 = ${flip ? m : n}u; const NCOLS: u32 = ${n}u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * ${grid2D(m * n).roww}u + gid.x;
  if (i >= N) { return; }
  let row = i / C;
  let col = i % C;
  XB[i] = ${load} / (NORM[0] + 1e-7);
}`;
}

/** A ← b·A + c·A² (A² precomputed into AA; in place: thread i only touches i). */
function srcCombineA(n: number): string {
  return `
${bindF32(0, "AB", "read_write")}
${bindF32(1, "AAB", "read")}
const N: u32 = ${n}u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * ${grid2D(n).roww}u + gid.x;
  if (i >= N) { return; }
  AB[i] = ${f32lit(NS_B)} * AB[i] + ${f32lit(NS_C)} * AAB[i];
}`;
}

/** X ← a·X + B·X (B·X precomputed into BX). */
function srcCombineX(n: number): string {
  return `
${bindF32(0, "XB", "read_write")}
${bindF32(1, "BXB", "read")}
const N: u32 = ${n}u;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * ${grid2D(n).roww}u + gid.x;
  if (i >= N) { return; }
  XB[i] = ${f32lit(NS_A)} * XB[i] + BXB[i];
}`;
}

/**
 * W ← W − LR·scale·ortho, reading ortho straight out of X (transposing back on
 * the fly when the NS ran flipped): the reference path's final transpose + update
 * fused into one pass. The shape-static scale (sqrt(max(1, rows/cols))) is
 * baked; the learning rate comes from a 1-element buffer so a WSD schedule can
 * update it every step without rebuilding the pipeline (all Muon params share
 * one LR buffer). Compare ../train/muon.ts step(): p -= lr·ortho·scale.
 */
function srcApply(m: number, n: number, flip: boolean, scale: number): string {
  // When flipped X is [n,m], so ortho[row,col] = X[col,row] = XB[col*m + row].
  const load = flip ? "XB[col * NROWS + row]" : "XB[i]";
  return `
${bindF32(0, "WB", "read_write")}
${bindF32(1, "XB", "read")}
${bindF32(2, "LRB", "read")}
const N: u32 = ${m * n}u; const C: u32 = ${n}u; const NROWS: u32 = ${m}u;
const SCALE: f32 = ${f32lit(scale)};
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.y * ${grid2D(m * n).roww}u + gid.x;
  if (i >= N) { return; }
  let row = i / C;
  let col = i % C;
  WB[i] = WB[i] - LRB[0] * SCALE * ${load};
}`;
}

// --- Newton–Schulz recording (shared by the optimizer and the parity test) ------

interface NsBuffers {
  U: GpuBuffer; // NS input, [m,n] in the param's orientation
  X: GpuBuffer; // working matrix, [r,c] with r = min(m,n)
  A: GpuBuffer; // X·Xᵀ, then b·A + c·A² in place
  AA: GpuBuffer; // A²
  BX: GpuBuffer; // (b·A + c·A²)·X
  PART: GpuBuffer; // reduction partials
  NORM: GpuBuffer; // Frobenius norm, 1 element
}

function allocNs(gpu: WebGPUBackend, m: number, n: number, U: GpuBuffer): NsBuffers {
  const size = m * n;
  const r = Math.min(m, n);
  return {
    U,
    X: gpu.createStateBuffer(size * 4),
    A: gpu.createStateBuffer(r * r * 4),
    AA: gpu.createStateBuffer(r * r * 4),
    BX: gpu.createStateBuffer(size * 4),
    PART: gpu.createStateBuffer(reduceGroups(size) * 4),
    NORM: gpu.createStateBuffer(4),
  };
}

/**
 * Build the dispatch closures for the quintic Newton–Schulz on ns.U ([m,n]);
 * running them leaves the result in ns.X. Closures instead of immediate
 * recording because the optimizer replays the identical dispatch sequence
 * every step: see prepareDispatch in webgpu.ts.
 */
function buildNewtonSchulz(
  gpu: WebGPUBackend,
  ns: NsBuffers,
  m: number,
  n: number,
  steps: number,
): (() => void)[] {
  const size = m * n;
  const flip = m > n;
  const r = flip ? n : m;
  const c = flip ? m : n;
  const groups = reduceGroups(size);
  const L = "muon"; // profiling label for every Newton–Schulz dispatch
  const ops = [
    gpu.prepareDispatch(srcSumSqPartial(size, groups), [ns.U, ns.PART], groups, 1, L),
    gpu.prepareDispatch(srcSumSqFinal(groups), [ns.PART, ns.NORM], 1, 1, L),
    gpu.prepareDispatch(srcNormalize(m, n, flip), [ns.U, ns.NORM, ns.X], ceilDiv(size, 256), 1, L),
  ];
  for (let s = 0; s < steps; s++) {
    ops.push(
      gpu.prepareGemm("NT", false, r, r, c, ns.X, ns.X, ns.A, L), // A = X·Xᵀ
      gpu.prepareGemm("NN", false, r, r, r, ns.A, ns.A, ns.AA, L), // AA = A²
      gpu.prepareDispatch(srcCombineA(r * r), [ns.A, ns.AA], ceilDiv(r * r, 256), 1, L),
      gpu.prepareGemm("NN", false, r, c, r, ns.A, ns.X, ns.BX, L), // BX = B·X
      gpu.prepareDispatch(srcCombineX(size), [ns.X, ns.BX], ceilDiv(size, 256), 1, L),
    );
  }
  return ops;
}

/**
 * Test support: GPU newtonSchulz() on raw row-major data, through the same
 * kernels and the same transpose-back store path the optimizer uses (apply
 * with factor −1 into a zeroed tensor yields +ortho).
 */
export async function newtonSchulzGpu(
  gpu: WebGPUBackend,
  g: Float32Array,
  m: number,
  n: number,
  steps: number,
): Promise<Float32Array> {
  const src = new Tensor(Float32Array.from(g), [m, n]);
  const out = Tensor.zeros([m, n]);
  const ns = allocNs(gpu, m, n, gpu.buffersFor(src).data);
  for (const op of buildNewtonSchulz(gpu, ns, m, n, steps)) op();
  // scale=1 (no rows/cols factor here: return raw orthogonalization to match
  // the reference newtonSchulz output), lr=-1 so W(=0) − lr·ortho = +ortho.
  const lr = gpu.createStateBuffer(4);
  gpu.writeStateBuffer(lr, Float32Array.of(-1));
  gpu.prepareDispatch(
    srcApply(m, n, m > n, 1),
    [gpu.buffersFor(out).data, ns.X, lr],
    ceilDiv(m * n, 256),
  )();
  await gpu.sync([out]);
  return out.data;
}

// --- The optimizer ---------------------------------------------------------------

/** Serializable optimizer state: Muon momentum per muon param + Adam moments. */
export interface OptState {
  muonMomentum: Float32Array[];
  adamM: Float32Array[];
  adamV: Float32Array[];
  adamT: number;
  /**
   * The run's global step, which pairs the sidecar with the GGUF recording the
   * same step (adamT restarts at every cold start, so it cannot). Absent only
   * when read from an OPT1 file; writing requires it.
   */
  step?: number;
}

const OPT_MAGIC = 0x4f505432; // "OPT2": OPT1 with the global step after adamT
const OPT1_MAGIC = 0x4f505431; // "OPT1": still read, with no step

/** Pack OptState into bytes: header (magic, adamT, step, per-array lengths) + f32
 * data in order muonMomentum, adamM, adamV. The in-memory form, kept as the reference
 * the streaming writer is tested against: a 293M qwen3's state is 4495 MB, past
 * the 2^32-byte typed-array ceiling under Bun, so checkpoints use
 * writeOptStateFile. */
export function serializeOptState(s: OptState): Uint8Array {
  const header = optStateHeader(s);
  const totalF32 = [...s.muonMomentum, ...s.adamM, ...s.adamV].reduce((n, a) => n + a.length, 0);
  const bytes = new Uint8Array(header.length + totalF32 * 4);
  bytes.set(header);
  const f32 = new Float32Array(bytes.buffer, header.length);
  let fo = 0;
  for (const arr of [...s.muonMomentum, ...s.adamM, ...s.adamV]) {
    f32.set(arr, fo);
    fo += arr.length;
  }
  return bytes;
}

/** Inverse of serializeOptState. In-memory, like it; files use readOptStateFile. */
export function deserializeOptState(bytes: Uint8Array): OptState {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== OPT_MAGIC && magic !== OPT1_MAGIC) throw new Error("bad optstate magic");
  const adamT = dv.getUint32(4, true);
  const step = magic === OPT_MAGIC ? dv.getUint32(8, true) : undefined;
  let o = magic === OPT_MAGIC ? 12 : 8;
  const readLens = (): number[] => {
    const count = dv.getUint32(o, true);
    o += 4;
    const out: number[] = [];
    for (let i = 0; i < count; i++) {
      out.push(dv.getUint32(o, true));
      o += 4;
    }
    return out;
  };
  const mmLens = readLens(), amLens = readLens(), avLens = readLens();
  const f32 = new Float32Array(bytes.buffer, bytes.byteOffset + o);
  let fo = 0;
  const take = (lens: number[]): Float32Array[] =>
    lens.map((L) => {
      const a = f32.slice(fo, fo + L);
      fo += L;
      return a;
    });
  return { muonMomentum: take(mmLens), adamM: take(amLens), adamV: take(avLens), adamT, step };
}

/** The bytes serializeOptState puts before the f32 data. */
function optStateHeader(s: OptState): Uint8Array {
  if (s.step === undefined) throw new Error("optstate needs the run's global step to be written");
  const groups = [s.muonMomentum, s.adamM, s.adamV];
  const words = [OPT_MAGIC, s.adamT, s.step];
  for (const g of groups) words.push(g.length, ...g.map((a) => a.length));
  const bytes = new Uint8Array(words.length * 4);
  const dv = new DataView(bytes.buffer);
  words.forEach((w, i) => dv.setUint32(i * 4, w, true));
  return bytes;
}

/**
 * Write the sidecar serializeOptState describes, one array at a time, and
 * return the bytes written. The arrays are written as they sit in memory, as
 * serializeOptState copies them: little-endian on every host this runs on.
 */
export function writeOptStateFile(path: string, s: OptState): Promise<number> {
  function* pieces() {
    yield optStateHeader(s);
    for (const a of [...s.muonMomentum, ...s.adamM, ...s.adamV]) {
      yield new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
    }
  }
  return writeFilePieces(path, pieces());
}

/** Read a sidecar from disk, each array into its own buffer. */
export async function readOptStateFile(path: string): Promise<OptState> {
  const r = await openReader(path);
  try {
    let o = 0;
    const u32s = (n: number): number[] => {
      const dv = new DataView(r.readAt(o, n * 4).buffer);
      o += n * 4;
      return Array.from({ length: n }, (_, i) => dv.getUint32(i * 4, true));
    };
    const [magic, adamT] = u32s(2);
    if (magic !== OPT_MAGIC && magic !== OPT1_MAGIC) throw new Error(`${path}: bad optstate magic`);
    const step = magic === OPT_MAGIC ? u32s(1)[0] : undefined;
    const lens = () => u32s(u32s(1)[0]);
    const mmLens = lens(), amLens = lens(), avLens = lens();
    const take = (ls: number[]): Float32Array[] =>
      ls.map((L) => {
        const a = new Float32Array(r.readAt(o, L * 4).buffer, 0, L);
        o += L * 4;
        return a;
      });
    const state = {
      muonMomentum: take(mmLens),
      adamM: take(amLens),
      adamV: take(avLens),
      adamT,
      step,
    };
    // A short file already failed in readAt; a long one would otherwise be
    // accepted with its tail ignored, which is a sidecar for some other model.
    if (o !== r.size) throw new Error(`${path}: ${r.size} bytes, but its header describes ${o}`);
    return state;
  } finally {
    r.close();
  }
}

/**
 * The step a sidecar records, from its header alone: a resume checks the pair
 * before it asks for a GPU, and reading a multi-GB sidecar for that would be a
 * second full read. undefined for an OPT1 file.
 */
export async function readOptStateStep(path: string): Promise<number | undefined> {
  const r = await openReader(path);
  try {
    const magic = new DataView(r.readAt(0, 4).buffer).getUint32(0, true);
    if (magic === OPT1_MAGIC) return undefined;
    if (magic !== OPT_MAGIC) throw new Error(`${path}: bad optstate magic`);
    return new DataView(r.readAt(8, 4).buffer).getUint32(0, true);
  } finally {
    r.close();
  }
}

export class MuonGpu {
  /** Aux group (embeddings, head, norms); device-resident under AdamWGpu. */
  readonly auxParams: Tensor[];
  private gpu: WebGPUBackend;
  private muonParams: Tensor[];
  private aux: AdamWGpu;
  private ops: (() => void)[]; // one step's dispatches, prepared once
  private baseLr: number;
  private lrBuf: GpuBuffer; // 1-element, shared by every param's apply kernel
  private momentumBufs: GpuBuffer[] = []; // per muon param (for checkpointing)

  constructor(
    gpu: WebGPUBackend,
    muonParams: Tensor[],
    auxParams: Tensor[],
    opts: MuonGpuOpts,
  ) {
    this.gpu = gpu;
    this.muonParams = muonParams;
    this.auxParams = auxParams;
    this.aux = new AdamWGpu(gpu, auxParams, opts.aux);
    this.baseLr = opts.lr;
    // Learning rate lives in a device buffer, not a baked WGSL constant, so a
    // WSD schedule can update it each step without recompiling the pipelines.
    this.lrBuf = gpu.createStateBuffer(4);
    gpu.writeStateBuffer(this.lrBuf, Float32Array.of(opts.lr));
    const momentum = opts.momentum ?? 0.95;
    const nesterov = opts.nesterov ?? true;
    const nsSteps = opts.nsSteps ?? 5;
    this.ops = [];
    for (const p of muonParams) {
      if (p.shape.length !== 2) throw new Error("Muon param must be 2-D");
      const [m, n] = p.shape;
      // buffersFor uploads the current host weights once: the single warm-up
      // upload; from here on the device copy is authoritative.
      const bufs = gpu.buffersFor(p);
      gpu.keepGradOnDevice(p);
      const buf = gpu.createStateBuffer(p.size * 4); // momentum, zero at start
      this.momentumBufs.push(buf);
      const ns = allocNs(gpu, m, n, gpu.createStateBuffer(p.size * 4));
      const scale = Math.sqrt(Math.max(1, m / n)); // shape-static; lr is dynamic
      this.ops.push(
        gpu.prepareDispatch(
          srcMomentum(p.size, momentum, nesterov),
          [bufs.grad, buf, ns.U],
          ceilDiv(p.size, 256),
          1,
          "muon",
        ),
        ...buildNewtonSchulz(gpu, ns, m, n, nsSteps),
        gpu.prepareDispatch(
          srcApply(m, n, m > n, scale),
          [bufs.data, ns.X, this.lrBuf],
          ceilDiv(p.size, 256),
          1,
          "muon",
        ),
      );
    }
  }

  /**
   * Scale both groups' lr by `scale` × their base lr (WSD schedule). Both writes
   * land before the next optimizer submit (queue ordering), so the Muon apply
   * kernels and the aux AdamW read the fresh value.
   */
  setLrScale(scale: number) {
    this.gpu.writeStateBuffer(this.lrBuf, Float32Array.of(this.baseLr * scale));
    this.aux.setLrScale(scale);
  }

  /** No-op: both groups are device-resident and the backend clears their grads
   * before each backward pass. */
  zeroGrad() {
    this.aux.zeroGrad();
  }

  /**
   * Record this step's optimizer dispatches: Muon on the hidden matmuls, AdamW
   * on the aux group. Call after every backward() of the step (grads complete
   * in queue order, deferred clears fire at the next backward) and before the
   * next forward.
   */
  recordStep() {
    for (const op of this.ops) op();
    this.aux.recordStep();
  }

  /** The aux group's pre-clip grad norm at the last step: see AdamWGpu.gradNorm. */
  auxGradNorm(): Promise<number | null> {
    return this.aux.gradNorm();
  }

  /** Copy device-resident Muon + aux weights back to host (sampling/export). */
  async syncWeightsToHost(): Promise<void> {
    await this.gpu.sync([...this.muonParams, ...this.auxParams]);
  }

  /** Read all optimizer state (Muon momentum + Adam moments + step) to the host,
   * so a long run can resume with a warm optimizer instead of cold-starting. */
  async exportState(): Promise<OptState> {
    const muonMomentum: Float32Array[] = [];
    for (let i = 0; i < this.momentumBufs.length; i++) {
      muonMomentum.push(
        await this.gpu.readStateBuffer(this.momentumBufs[i], this.muonParams[i].size),
      );
    }
    const adam = await this.aux.exportState();
    return { muonMomentum, adamM: adam.m, adamV: adam.v, adamT: adam.t };
  }

  /** Restore optimizer state from a checkpoint (call after construction, before
   * training). Shapes must match the constructed param groups. */
  importState(s: OptState): void {
    if (s.muonMomentum.length !== this.momentumBufs.length) {
      throw new Error(
        `muon momentum count mismatch: ${s.muonMomentum.length} vs ${this.momentumBufs.length}`,
      );
    }
    for (let i = 0; i < this.momentumBufs.length; i++) {
      this.gpu.writeStateBuffer(this.momentumBufs[i], s.muonMomentum[i]);
    }
    this.aux.importState({ m: s.adamM, v: s.adamV, t: s.adamT });
  }
}
