// WebGPU backend: the reference op set from ../model/autograd.ts as WGSL compute
// shaders, forward AND backward, behind the same Tensor interface.
//
// How it plugs in: WebGPUBackend implements OpsBackend and registers itself via
// setOpsBackend() (install()/uninstall()). ../model/gemma3.ts and the autograd
// backward() walk run unchanged: op calls route here, return ordinary Tensor
// objects, and _backward closures encode GPU dispatches instead of host loops.
//
// Execution model: ops record dispatches into a shared command encoder and
// return immediately; tensor data lives in GPU buffers tracked in a side
// table. Host `data`/`grad` arrays are STALE until `await sync()`, the one
// unavoidable async point (WebGPU readback is async-only). A training step is:
// uploadParams -> forwards/backwards (sync code) -> await sync() -> optimizer
// step on host arrays. See train-gpu.ts.
//
// Why shapes are baked into WGSL source instead of uniform buffers: training
// shapes are static, so every kernel compiles exactly once (pipelines cached
// by source string) and bind groups stay trivial. Generation compiles one
// variant per sequence length: acceptable at demo scale.
//
// Gradient kernels avoid atomics entirely: every backward pass is expressed so
// one thread owns one gradient element and reduces over the other axis (GEMM
// transpose flavors for linear; vocab-row scan for embedding; key-axis
// reductions for attention). Accumulation across graph fan-out and across
// batch micro-steps happens by `+=` into a gradient buffer that is zeroed
// once per step, matching the reference semantics.

import { freemem, totalmem } from "node:os";
import {
  getLinearForwardHook,
  projectedGradFor,
  setOpsBackend,
  Tensor,
} from "../model/autograd.ts";
import type { OpsBackend } from "../model/autograd.ts";
import {
  bindF32,
  ceilDiv,
  f32lit,
  GEMM_BM,
  GEMM_BN,
  grid2D,
  gridRows,
  MAX_WG,
  srcAttnBwdD,
  srcAttnBwdDkv,
  srcAttnBwdDq,
  srcAttnDkv,
  srcAttnDq,
  srcAttnDScore,
  srcAttnFwd,
  srcAttnOut,
  srcAttnProbs,
  srcCeBwd,
  srcCeBwdWeighted,
  srcCeChunkGrad,
  srcCeChunkGradWeighted,
  srcCeChunkStats,
  srcCeFwd,
  srcCeLogProbs,
  srcCeLogProbsFromStats,
  srcCeLossFromStats,
  srcCeReduce,
  srcCeReduceWeighted,
  srcElementwise,
  srcEmbeddingBwd,
  srcEmbeddingFwd,
  srcGemm,
  srcRmsNormBwdW,
  srcRmsNormBwdX,
  srcRmsNormFwd,
  srcRope,
  srcSoftCeBwdP,
  srcSoftCeBwdQ,
  srcSoftCeFwd,
  TANH_PARTS,
} from "./wgsl.ts";
import type { AttnDims } from "./wgsl.ts";
import { noteAdapter } from "../train/manifest.ts";

// --- Minimal structural WebGPU types -----------------------------------------
// Deliberately local: TypeScript's WebGPU declarations vary across runtimes and
// lib configs, and this file must merely type-check everywhere (it only *runs*
// where navigator.gpu exists). Numeric usage flags are fixed by the WebGPU spec.

const USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  STORAGE: 0x0080,
  QUERY_RESOLVE: 0x0200,
} as const;
const MAP_MODE_READ = 0x0001;

export interface GpuBuffer {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
interface GpuPipeline {
  getBindGroupLayout(index: number): unknown;
}
/** A compiled pipeline plus, per binding index, whether its WGSL declares it read_write. */
interface CachedPipeline {
  p: GpuPipeline;
  writable: boolean[];
}

/**
 * One buffer bound twice in one dispatch, with either binding writable.
 *
 * WebGPU forbids it: "Encoder bind groups alias a writable resource" (section
 * 14.1, https://www.w3.org/TR/webgpu/#abstract-opdef-encoder-bind-groups-alias-a-writable-resource)
 * holds whenever a writable buffer binding range overlaps any other binding
 * range of the same buffer. Dawn enforces it and wgpu does not, so a kernel that
 * aliases passes every test on Deno and fails on the first stricter runtime.
 * Thrown on the host, before anything is recorded, so it fires on both.
 */
export class WritableBindingAliasError extends Error {
  override name = "WritableBindingAliasError";
}

/**
 * A dispatch binds a slot whose access mode was not parsed from its WGSL.
 *
 * The alias check can only clear a duplicate it knows is read-only, so an
 * unknown mode is refused rather than assumed read-only: a binding the parser
 * misses would otherwise make the check silently pass a writable alias.
 */
export class UnparsedBindingError extends Error {
  override name = "UnparsedBindingError";
}

/** The access mode of every `@binding(N) var<...>` the source declares. */
function parseWritableBindings(code: string): boolean[] {
  const writable: boolean[] = [];
  for (const m of code.matchAll(/@binding\((\d+)\)\s*var<([^>]*)>/g)) {
    writable[Number(m[1])] = /\bread_write\b/.test(m[2]);
  }
  return writable;
}

function assertNoWritableAlias(writable: boolean[], buffers: GpuBuffer[], label: string) {
  for (let i = 0; i < buffers.length; i++) {
    if (writable[i] === undefined) {
      throw new UnparsedBindingError(
        `${label || "dispatch"}: binding ${i} is bound but no \`@binding(${i}) var<...>\` ` +
          `declaration was parsed from its WGSL, so its access mode is unknown`,
      );
    }
    for (let j = i + 1; j < buffers.length; j++) {
      if (buffers[i] === buffers[j] && (writable[i] || writable[j])) {
        throw new WritableBindingAliasError(
          `${label || "dispatch"}: bindings ${i} and ${j} are the same buffer and ` +
            `${writable[i] ? i : j} is read_write, which WebGPU forbids (section 14.1, ` +
            `"Encoder bind groups alias a writable resource")`,
        );
      }
    }
  }
}

interface GpuComputePass {
  setPipeline(p: GpuPipeline): void;
  setBindGroup(index: number, group: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}
interface GpuQuerySet {
  destroy(): void;
}
interface TimestampWrites {
  querySet: GpuQuerySet;
  beginningOfPassWriteIndex: number;
  endOfPassWriteIndex: number;
}
interface GpuCommandEncoder {
  beginComputePass(desc?: { timestampWrites?: TimestampWrites }): GpuComputePass;
  clearBuffer(buffer: GpuBuffer): void;
  copyBufferToBuffer(
    src: GpuBuffer,
    srcOff: number,
    dst: GpuBuffer,
    dstOff: number,
    size: number,
  ): void;
  resolveQuerySet(
    querySet: GpuQuerySet,
    firstQuery: number,
    queryCount: number,
    dst: GpuBuffer,
    dstOffset: number,
  ): void;
  finish(): unknown;
}
interface GpuQueue {
  submit(buffers: unknown[]): void;
  writeBuffer(buffer: GpuBuffer, offset: number, data: ArrayBufferView): void;
  onSubmittedWorkDone(): Promise<undefined>;
}
interface GpuDevice {
  createBuffer(desc: { size: number; usage: number }): GpuBuffer;
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: unknown): GpuPipeline;
  createBindGroup(desc: unknown): unknown;
  createCommandEncoder(): GpuCommandEncoder;
  createQuerySet(desc: { type: string; count: number }): GpuQuerySet;
  queue: GpuQueue;
  limits?: { maxStorageBufferBindingSize?: number };
  features?: { has(name: string): boolean };
  lost?: Promise<{ message?: string }>;
  onuncapturederror?: ((ev: { error?: { message?: string } }) => void) | null;
}

/** WebGPU caps a query set at 4096 entries, and a profiled dispatch spends two. */
const MAX_QUERY_PAIRS = 2048;

/** One kernel's accumulated GPU time from timestamp-query profiling. */
export interface KernelTime {
  label: string;
  ms: number; // total GPU time across all dispatches in the profiled window
  count: number; // number of dispatches attributed to this label
}

/**
 * Device capabilities captured once at init, for the startup banner and the
 * allocation guard. Limits are the values the device actually granted (we
 * request the adapter's maxima; see initWebGPU). Zeroed limits mean "unknown"
 * and disable the guard: the path a backend constructed without caps takes.
 */
export interface DeviceCaps {
  vendor: string;
  architecture: string;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  f16: boolean;
}

const DEFAULT_CAPS: DeviceCaps = {
  vendor: "",
  architecture: "",
  maxBufferSize: 0,
  maxStorageBufferBindingSize: 0,
  maxComputeWorkgroupStorageSize: 0,
  maxComputeInvocationsPerWorkgroup: 0,
  f16: false,
};

const MiB = 1024 * 1024;

/**
 * Fail a GPU storage-buffer allocation that can't fit, with the lever to fix
 * it, instead of the opaque device-lost / uncaptured-error that createBuffer
 * raises past the limit. Every buffer here is bound as STORAGE, so the binding
 * limit is the true ceiling. A zero limit (unknown) skips the check.
 */
export function guardBufferSize(bytes: number, maxBinding: number) {
  if (maxBinding && bytes > maxBinding) {
    const mb = (n: number) => (n / MiB).toFixed(0);
    throw new Error(
      `GPU storage buffer of ${mb(bytes)} MiB exceeds this device's limit of ` +
        `${mb(maxBinding)} MiB (maxStorageBufferBindingSize). The likely cause is a ` +
        `seqLen×vocab logits buffer, which --loss-chunk 8192 removes (pretrain, ` +
        `finetune, eval-loss and eval-choice all take it). A vocab×hidden weight ` +
        `gradient survives that flag: lower seqLen/--maxSeq, reduce the tokenizer ` +
        `vocab, or shrink the model (hidden/layers).`,
    );
  }
}

interface Entry {
  data: GpuBuffer;
  grad: GpuBuffer;
  bytes: number;
  external: boolean; // created outside backend ops (params, test inputs)
  gradNeedsClear: boolean;
}

// --- Buffer pool --------------------------------------------------------------
// Storage buffers keyed by 256-byte-aligned size. Training reuses identical
// shapes every step, so after step one this is pure recycling. Buffers come
// back DIRTY: anything that needs zeros (gradient accumulators) is clearBuffer'd
// explicitly before backward runs.

class BufferPool {
  private free = new Map<number, GpuBuffer[]>();
  private device: GpuDevice;
  private maxBinding: number;
  // Bytes ever created (never decremented: released buffers return to the free
  // list, not to the driver). The pool only grows, so this IS the peak resident
  // storage-buffer footprint of the training graph.
  private allocated = 0;

  constructor(device: GpuDevice, maxBinding = 0) {
    this.device = device;
    this.maxBinding = maxBinding;
  }

  bytesAllocated(): number {
    return this.allocated;
  }

  /** The bucket a request of `bytes` lands in; see acquire for the rounding. */
  bucketSize(bytes: number): number {
    return Math.max(256, Math.ceil(bytes / 256) * 256);
  }

  acquire(bytes: number): { buf: GpuBuffer; size: number } {
    // The 256-byte rounding is load-bearing beyond pooling: bind groups pass no
    // offset or size, so a pooled buffer is always bound whole, and the flash
    // attention kernels bind these same buffers as array<vec4<f32>>, which needs
    // the bound size to be a multiple of 16. Do not round this down.
    const size = this.bucketSize(bytes);
    const list = this.free.get(size);
    if (list && list.length > 0) return { buf: list.pop()!, size };
    guardBufferSize(size, this.maxBinding);
    const buf = this.device.createBuffer({
      size,
      // No MAP_READ or MAP_WRITE, and that is load-bearing beyond convenience:
      // sync() recycles these while the GPU is still reading them, on the
      // argument that every access to a pooled buffer is a queue-timeline
      // command. A mappable pool buffer would let the host reach one out of
      // turn and break it. Readback goes through copyToStaging instead.
      usage: USAGE.STORAGE | USAGE.COPY_SRC | USAGE.COPY_DST,
    });
    this.allocated += size;
    return { buf, size };
  }

  release(size: number, buf: GpuBuffer) {
    let list = this.free.get(size);
    if (!list) {
      list = [];
      this.free.set(size, list);
    }
    list.push(buf);
  }

  destroyAll() {
    for (const list of this.free.values()) for (const b of list) b.destroy();
    this.free.clear();
  }
}

// --- The backend ---------------------------------------------------------------

// timestamp-query profiling state. When active, each dispatch runs in its own
// compute pass with a begin/end timestamp pair; ms accumulate per curLabel.
interface Profiler {
  qs: GpuQuerySet;
  resolve: GpuBuffer; // QUERY_RESOLVE | COPY_SRC
  read: GpuBuffer; // COPY_DST | MAP_READ
  capPairs: number; // max (begin,end) pairs = querySet.count / 2
  idx: number; // next free timestamp slot (2 per profiled dispatch)
  labels: string[]; // label per recorded pair, in slot order
  totals: Map<string, { ms: number; count: number }>;
  overflow: boolean; // ran out of query slots this window (reported, not silent)
}

export class WebGPUBackend implements OpsBackend {
  readonly adapterName: string;
  /** Device capabilities captured at init (banner + allocation guard). */
  readonly caps: DeviceCaps;
  /** Whether the device granted the timestamp-query feature (see startProfile). */
  readonly timestampSupported: boolean;
  /**
   * Context-length threshold for the flash-style attention kernels. Below this
   * T, the materialized [Hq,T,T] kernels win because flash's one-thread-per-row
   * structure underoccupies the GPU when T is small (measured crossover
   * M1 Max: flash is 1.4–2x slower below T~1536 and only wins from ~T=2048).
   * Above this threshold flash removes the O(T²) buffer and improves bandwidth.
   * The large-T tests require flash; small-T parity (T=67/130/193) uses the
   * materialized path and must also pass: attention() routes automatically.
   */
  attnFlashMinT = 2048;
  /** Bytes staged back to the host by the most recent sync() (profiling). */
  lastSyncReadbackBytes = 0;
  /**
   * Gradient buffers cleared since this backend was created. Cumulative because
   * the queue drains in two places, sync() and ensureBackwardBegun(); take a
   * delta around the window you care about. Pure waste has no other symptom, so
   * this is the only way a test can see it.
   */
  gradClearsIssued = 0;
  private device: GpuDevice;
  private queue: GpuQueue;
  private pool: BufferPool;
  // Bytes of optimizer/state buffers (allocated outside the pool, never freed
  // until destroy). Added to the pool footprint for the peak-memory readout.
  private stateAllocated = 0;
  private pipelines = new Map<string, CachedPipeline>();
  private entries = new WeakMap<Tensor, Entry>();
  private touchedExternals = new Set<Tensor>();
  private gradKeptOnDevice = new WeakSet<Tensor>();
  private transients: { buf: GpuBuffer; size: number }[] = [];
  private pendingClears: GpuBuffer[] = [];
  // Set when a sync() discarded a queued clear for a GRAPH buffer because no
  // backward had begun. Cleared by the next forward op, i.e. by the next graph.
  private droppedClearsForGraph = false;
  // Whether any makeOut clear has been queued since the last drain. Not "is in
  // pendingClears": endRegion can filter one out without emptying the array, and
  // that buffer reaches the pool through regionFree instead, so the flag staying
  // set still describes a graph buffer recycled dirty.
  //
  // entryFor's accumulators are persistent, never reach the pool, and are
  // re-armed on the drop path, so dropping theirs is free and must not arm the
  // throw: an optimizer constructor queues one per parameter.
  private pendingGraphClears = false;
  /**
   * Buffers released by endRegion, reusable ONLY by makeOut.
   *
   * Deliberately not returned to the pool, though after endRegion's submit that
   * would also be correct. The pool feeds `entryFor`, `uploadU32` and
   * `uploadF32`, whose `queue.writeBuffer` calls carry a comment justifying
   * themselves by the buffer having been "free in the pool until this call".
   * Recycling mid-graph buffers through the pool would not break them, but it
   * would make every one of those call sites depend on the submit happening,
   * which is a thing a future change can quietly remove. A private list only
   * `makeOut` draws from keeps those three off the argument.
   *
   * It does not put `makeOut` itself off it, which the payoff line above used
   * to imply: the loss backwards write their seed into an eo.grad that comes
   * from here under --recompute (measured, see endRegion), so one writeBuffer
   * site does depend on a submit having happened, and ensureBackwardBegun is
   * what supplies it. See endRegion.
   */
  private regionFree: { buf: GpuBuffer; size: number }[] = [];
  private regionsOpened = 0;
  private frozenStub: GpuBuffer | null = null;
  private enc: GpuCommandEncoder | null = null;
  private pass: GpuComputePass | null = null;
  private backwardBegun = false;
  private deviceError: string | null = null;
  /** Label attributed to dispatches recorded via dispatch() (profiling only). */
  private curLabel = "";
  private prof: Profiler | null = null;

  constructor(
    device: GpuDevice,
    adapterName: string,
    timestampSupported = false,
    caps: DeviceCaps = DEFAULT_CAPS,
  ) {
    this.device = device;
    this.queue = device.queue;
    this.caps = caps;
    this.pool = new BufferPool(device, caps.maxStorageBufferBindingSize);
    this.adapterName = adapterName;
    this.timestampSupported = timestampSupported;
    device.lost?.then((info) => {
      this.deviceError = `WebGPU device lost: ${info?.message ?? "unknown"}`;
    });
    try {
      device.onuncapturederror = (ev) => {
        this.deviceError = `WebGPU error: ${ev?.error?.message ?? "unknown"}`;
      };
    } catch {
      // Runtime without onuncapturederror support; sync() still surfaces device loss.
    }
  }

  /** Route the autograd op set through this backend. */
  install() {
    setOpsBackend(this);
  }

  uninstall() {
    setOpsBackend(null);
  }

  /**
   * Push current host data of these tensors to the GPU. Must be called after
   * anything mutates tensor.data on the host (e.g. an optimizer step) and
   * before the next forward. First use of a tensor uploads automatically.
   */
  uploadParams(tensors: Tensor[]) {
    for (const t of tensors) {
      const e = this.entryFor(t);
      this.queue.writeBuffer(e.data, 0, t.data);
    }
  }

  /**
   * Flush all recorded GPU work, then read back: the listed tensors' data and
   * the accumulated gradients of every external tensor (with requiresGrad)
   * touched since the last sync. After this resolves, those host arrays are
   * valid and all transient buffers are recycled.
   */
  async sync(reads: Tensor[] = [], grads: Tensor[] = []): Promise<void> {
    this.endPass();
    if (!this.enc) this.enc = this.device.createCommandEncoder();
    // Only if a backward actually began. makeOut queues every intermediate's
    // gradient buffer at creation, because a backward accumulates into it with
    // += and a pooled buffer arrives dirty. A forward-only window never runs
    // one, so those clears zero buffers nobody reads: 139 per forward-only window
    // on the toy model in forwardOnlyClearGate, 85 intermediates and 54
    // accumulators.
    //
    // The 54 carry a semantic change worth knowing. Their clear ran BEFORE this
    // sync's grad staging, so a forward-only window used to leave zeros in the
    // host grad arrays; it now leaves whatever the last backward put there. No
    // caller reads them: eval and generate freeze, and training keeps grads on
    // device.
    //
    // Dropping rather than deferring is what the recycling below forces: these
    // buffers return to the pool at the end of this sync, so a clear held over
    // would land on whatever reacquires them. The invariant that makes it safe
    // is the same one recycling already needs, that no backward may begin for a
    // graph built before this sync, and ensureBackwardBegun throws if one tries.
    //
    // The drain itself is a safety net rather than a live path: measured by
    // deleting it, every clear today is issued by ensureBackwardBegun and no
    // count moves. What it covers is a clear queued after the backward began,
    // i.e. an external first materialized mid-backward. A second backward over
    // one graph would not need it: ensureBackwardBegun early-returns and makeOut
    // is not called again, so nothing is queued.
    if (this.backwardBegun) {
      for (const b of this.pendingClears) this.enc.clearBuffer(b);
      this.gradClearsIssued += this.pendingClears.length;
    } else if (this.pendingGraphClears) {
      this.droppedClearsForGraph = true;
    }
    this.pendingClears = [];
    this.pendingGraphClears = false;

    const stagings: { stage: GpuBuffer; dst: Float32Array }[] = [];
    const readSet = new Set(reads);
    for (const t of readSet) {
      const e = this.entries.get(t);
      if (!e) continue; // never materialized on GPU: host copy is already authoritative
      stagings.push({ stage: this.copyToStaging(e.data, t.size * 4), dst: t.data });
    }
    const stagedGrads = new Set<Tensor>();
    for (const t of this.touchedExternals) {
      const e = this.entries.get(t)!;
      if (t.requiresGrad && !this.gradKeptOnDevice.has(t)) {
        stagings.push({ stage: this.copyToStaging(e.grad, t.size * 4), dst: t.grad });
        stagedGrads.add(t);
      }
      // Only a real accumulator needs zeroing. A frozen external shares the
      // 256-byte stub, which nothing ever writes, so re-arming it queued one
      // no-op clearBuffer per frozen parameter per window: a few hundred on a
      // 293M model, on every eval window and every LoRA step.
      //
      // The predicate is the buffer, not `t.requiresGrad`. They agree wherever
      // the freeze came before the first entryFor, which is every caller today.
      // They differ when a parameter is frozen mid-window, after this window's
      // entryFor and before this sync: keying on the flag would leave that
      // window's gradients in a full-size accumulator that nothing clears again,
      // and a later thaw would accumulate on top of them. Measured at exactly
      // 2x. Keying on the buffer cannot go stale in any ordering, and it still
      // drops every clear that was measurably waste.
      //
      // Identity comparison is sound because the stub comes from
      // acquirePersistent and never returns to the pool: only `transients` and
      // `regionFree` reach pool.release, so no real accumulator can alias it.
      // Make parameter gradients poolable and this breaks silently.
      e.gradNeedsClear = e.grad !== this.frozenStub;
    }
    // GRPO reads the accumulated parameter gradients for its norm before the
    // optimizer consumes them. Those gradients normally stay on the device, so
    // an explicit extra list stages them too, without changing clear state.
    const stagedExtra = new Set<Tensor>();
    for (const t of new Set(grads)) {
      if (stagedGrads.has(t) || stagedExtra.has(t)) continue;
      const e = this.entries.get(t);
      if (!e || !t.requiresGrad) continue;
      stagings.push({ stage: this.copyToStaging(e.grad, t.size * 4), dst: t.grad });
      stagedExtra.add(t);
    }
    this.lastSyncReadbackBytes = stagings.reduce((a, s) => a + s.dst.length * 4, 0);

    // Resolve any profiling timestamps recorded this window into a mappable
    // buffer, ordered after all timed passes in this same encoder.
    const profTs = this.prof ? this.prof.idx : 0;
    if (this.prof && profTs > 0) {
      this.enc.resolveQuerySet(this.prof.qs, 0, profTs, this.prof.resolve, 0);
      this.enc.copyBufferToBuffer(this.prof.resolve, 0, this.prof.read, 0, profTs * 8);
    }

    this.submit();
    await Promise.all(stagings.map((s) => s.stage.mapAsync(MAP_MODE_READ)));
    for (const s of stagings) {
      s.dst.set(new Float32Array(s.stage.getMappedRange(), 0, s.dst.length));
      s.stage.unmap();
      s.stage.destroy();
    }
    if (this.prof && profTs > 0) await this.readProfile(profTs);

    // What makes this recycle safe is queue ordering, not a fence. The mapAsync
    // completions above look like the fence, and they are not one: they only
    // exist when something staged. With both parameter groups kept on device and
    // clipping off, neither `reads` nor `touchedExternals` produces a staging,
    // `stagings` is empty, and this method awaits nothing between submit() and the
    // release below. How far behind the GPU can be at that point: an
    // onSubmittedWorkDone() inserted here waited a median of 783 ms on a
    // 6-layer 512-hidden step.
    //
    // No shipped path releases a live transient that way today. train-gpu takes
    // the empty-staging path at every optimizer flush, but `transients` is
    // already empty there, because the loss sync a few lines earlier drained it
    // and recordStep allocates only optimizer state, which is not pooled; measured
    // over four steps, all four empty-staging syncs released nothing. It is the
    // public `sync()` that reaches this with work outstanding, which is what
    // recycleReuseGate exercises, and it goes live in the trainer the day
    // something keeps its gradients on device and syncs with transients up.
    //
    // Sound for three reasons that have nothing to do with waiting:
    //
    //   0. Everything that could touch a released buffer is already on the
    //      queue. this.submit() above finished the encoder and nulled this.enc,
    //      so no recorded-but-unsubmitted pass can still be holding one. This is
    //      the premise the other two rest on, and the one a later edit would
    //      break silently: a release path that does not submit first, this loop
    //      hoisted above the submit, or work recorded between the two, would let
    //      a writeBuffer issued after the release run ahead of a reader that had
    //      not reached the queue yet. The third is only a window when something
    //      stages or profiles, since those are the awaits, and no in-tree caller
    //      records ops during one: the ops are synchronous, the same assumption
    //      checkRegionMark's docstring flags.
    //   1. A pooled buffer can only be touched on the queue timeline. The pool
    //      creates them STORAGE | COPY_SRC | COPY_DST and nothing else (see
    //      BufferPool.acquire), so no mapAsync can hand one to the host behind
    //      the queue's back. Every read and every write of one is a dispatch, a
    //      copy or clearBuffer command, or a queue.writeBuffer. Give pooled
    //      buffers a MAP usage and this leg is gone.
    //   2. Queue operations run in the order they were issued, and everything
    //      that can touch a recycled buffer is one. A dispatch or copy is
    //      recorded into a later encoder and reaches the queue in a later
    //      submit, whose queue-timeline steps are "for each commandBuffer in
    //      commandBuffers: execute each command in commandBuffer.[[command_list]]"
    //      [1]. A host write is a queue.writeBuffer issued after the submit()
    //      above, which is the case that matters most here: uploadU32 and
    //      uploadF32 acquire a transient and write it immediately, so embedding
    //      and fusedCrossEntropy do exactly this on every micro-batch. Neither
    //      can overtake work submitted before it, which is the only hazard
    //      recycling could introduce.
    //
    // Leg 2 is also why reusing a buffer across submits without a host fence is
    // the ordinary way to drive WebGPU rather than a trick: every renderer
    // rewrites its vertex and uniform buffers each frame and fences nothing.
    // gpuweb#3809 asks for the ordering to be stated outright; what the spec
    // writes down today is the ordered execution quoted above.
    //
    // [1] https://www.w3.org/TR/webgpu/#dom-gpuqueue-submit
    for (const tr of this.transients) this.pool.release(tr.size, tr.buf);
    this.transients = [];
    // Region buffers left unclaimed by a recompute are not in `transients`, so
    // only an explicit drain returns them to the pool. This is the one that runs
    // with --reclaim off; reclaimStepTransients has the same drain for the
    // micro-batch boundary. Without both, they strand and the next step
    // allocates fresh ones on top.
    for (const tr of this.regionFree) this.pool.release(tr.size, tr.buf);
    this.regionFree = [];
    this.touchedExternals.clear();
    this.backwardBegun = false;

    if (this.deviceError) throw new Error(this.deviceError);
  }

  /**
   * Recycle this step's transient buffers mid-step, WITHOUT the full sync()
   * readback, so a multi-micro-batch step doesn't pile every micro-batch's
   * activations into peak memory at once. Call it at a micro-batch boundary
   * (after that micro-batch's backward has been recorded, before the next
   * forward). Turns peak transient memory from batchPerStep x per-micro-batch
   * down to ~one micro-batch, which is what lets batch>=2 fit at long context.
   *
   * Correctness (this is why it is safe to free buffers the running loop has not
   * synced): parameter gradient accumulators are acquirePersistent buffers, NOT
   * transients, so they are never in `this.transients` and this cannot touch
   * them; grads keep accumulating across micro-batches exactly as before. We
   * leave `touchedExternals`, `gradNeedsClear`, `pendingClears` and the two flags
   * beside it untouched (pendingClears is already empty at a micro-batch
   * boundary: ensureBackwardBegun flushed it, which also leaves
   * pendingGraphClears false, and droppedClearsForGraph would already have
   * thrown), so the deferred grad-clear timing and kernel parity are
   * unchanged. The onSubmittedWorkDone below is NOT what makes releasing these
   * safe; sync() releases the same buffers with no fence at all, on the queue
   * ordering argument written out there, and this drain rests on it too. It is
   * kept because removing it measured no win: at batch 4 on a 6-layer
   * 512-hidden step it waits a median of 1113 ms per micro-batch boundary, and
   * deleting it moved the step from 5111 ms to 4942 ms, 3.3% inside a 1007 ms
   * within-arm spread that is 20% of the median. Do not read the wait as the
   * saving: the CPU is waiting for work the GPU has to do either way. Nor is
   * this a bet the repo has not already taken. endRegion releases live,
   * in-flight transients onto regionFree with no fence at all and acquireRecycled
   * hands them to the next makeOut, at every layer boundary of every --recompute
   * run, gated by recomputeModelParity. The ordering argument is load-bearing in
   * shipped code today; this drain is not what stands between the trainer and
   * it. `keep` names tensors whose DATA buffer must survive to the end-of-step
   * sync() readback (the per-micro-batch loss scalars); their buffers are
   * retained in `this.transients` and released by that later sync().
   */
  async reclaimStepTransients(keep: Tensor[] = []): Promise<void> {
    this.endPass();
    this.submit();
    await this.queue.onSubmittedWorkDone();
    const keepBufs = new Set<GpuBuffer>();
    for (const t of keep) {
      const e = this.entries.get(t);
      if (e) keepBufs.add(e.data);
    }
    const retained: { buf: GpuBuffer; size: number }[] = [];
    for (const tr of this.transients) {
      if (keepBufs.has(tr.buf)) retained.push(tr);
      else this.pool.release(tr.size, tr.buf);
    }
    this.transients = retained;
    // Same reasoning as in sync(): anything the micro-batch's recompute regions
    // left behind can go back to the pool rather than stranding until the end of
    // the step.
    for (const tr of this.regionFree) this.pool.release(tr.size, tr.buf);
    this.regionFree = [];
    if (this.deviceError) throw new Error(this.deviceError);
  }

  /**
   * Open a recompute region. Everything makeOut allocates from here until the
   * matching endRegion is a candidate for reuse inside the next region.
   */
  beginRegion(): number {
    this.regionsOpened++;
    return this.transients.length;
  }

  /** How many recompute regions have been opened; 0 after a forward means no
   * architecture on this path called `checkpoint`. */
  regionCount(): number {
    return this.regionsOpened;
  }

  /**
   * Guard for the mark `beginRegion` returns: it indexes `transients`, which
   * `sync()` and `reclaimStepTransients()` truncate. Nothing can interleave
   * today, since `checkpoint` and `backward` are both fully synchronous, but
   * that is invisible from the call site. One-sided on purpose: it catches a
   * truncation, not a truncation that also pushed enough new transients to land
   * back above the mark. That case is unreachable for the same reason, and
   * detecting it would mean tagging every entry.
   */
  private checkRegionMark(mark: number): void {
    if (mark > this.transients.length) {
      throw new Error(
        `endRegion: mark ${mark} is past the ${this.transients.length} live transients; ` +
          `a sync() or reclaim ran inside the region`,
      );
    }
  }

  /**
   * Close the region opened at `mark`: every transient allocated since, except
   * the buffers behind `keep`, becomes reusable by makeOut.
   *
   * No fence, and none is needed. Recycling is correct because the queue orders
   * the accesses: dispatches within one compute pass are ordered against each
   * other, and passes within a command buffer execute in order (the shape the
   * profiling path produces, one pass per dispatch). The dense path has always
   * depended on the first of those, since every op reads the previous op's
   * output out of the same pass. Neither covers this method, which submits at
   * every boundary, so a recycled buffer's previous readers sit in an EARLIER
   * command buffer than its next writers; what covers that is submission order,
   * written out as leg 2 at the release loop in sync(). Nothing is destroyed here; this only moves
   * entries between JS-side lists and the driver keeps every buffer alive.
   *
   * `submit()` is NOT what makes it safe, and it is not redundant either. What
   * saves a regionFree buffer that does reach a queue.writeBuffer is that the
   * write is issued after a submit, so it cannot run ahead of a reader: every
   * loss backward seeds its eo.grad that way, and seedGradFromHost does the
   * same, on a buffer makeOut does draw from regionFree under --recompute, and
   * ensureBackwardBegun submits immediately before it. Measured rather than
   * argued: instrumenting acquireRecycled on a tiny gemma3 forward with
   * checkpointing on, 44 buffers came off regionFree and the loss's grad buffer
   * was one of them. The form that survives ensureBackwardBegun's early return
   * is that a submit has happened since the buffer's last reader was recorded.
   * That is a property of today's callers rather than something enforced:
   * record a dispatch reading t.grad and then call seedGradFromHost(t) in the
   * same backward, and the early return means no submit intervenes. (This
   * comment used to claim no regionFree buffer reaches a writeBuffer at all,
   * which is false: the loss backwards write their seed into an eo.grad that
   * makeOut does draw from regionFree.) What submit() does is hand the recorded
   * work to the GPU at every layer boundary instead of accumulating a whole
   * micro-batch into one pass, and that overlap is what docs/performance.md
   * credits for the throughput. Remove it and every test still passes while the headline
   * number quietly goes away.
   *
   * Released grad buffers are purged from pendingClears: a buffer handed on as
   * some later tensor's DATA must not be zeroed by a clear queued when it was a
   * gradient.
   */
  endRegion(mark: number, keep: Tensor[]): void {
    this.checkRegionMark(mark);
    this.endPass();
    this.submit();
    const keepBufs = new Set<GpuBuffer>();
    for (const t of keep) {
      const e = this.entries.get(t);
      if (e) {
        keepBufs.add(e.data);
        keepBufs.add(e.grad);
      }
    }
    const retained = this.transients.slice(0, mark);
    const released = new Set<GpuBuffer>();
    for (const tr of this.transients.slice(mark)) {
      if (keepBufs.has(tr.buf)) retained.push(tr);
      else {
        this.regionFree.push(tr);
        released.add(tr.buf);
      }
    }
    this.transients = retained;
    if (released.size > 0) {
      this.pendingClears = this.pendingClears.filter((b) => !released.has(b));
    }
  }

  /**
   * Copy one tensor's gradient buffer into another's, on the device. The
   * recompute in a checkpoint's backward produces a fresh output tensor that
   * needs the gradient already accumulated on the original. Flushes the clears
   * first, or the copy would be zeroed by the recomputed tensor's own pending
   * clear.
   */
  seedGradFrom(dst: Tensor, src: Tensor): void {
    // Ordering, not contents: copyBufferToBuffer overwrites the whole range, so
    // what matters is that it happens AFTER the pending clear on the replay's
    // own grad buffer, which would otherwise wipe the seed. That flush is this
    // ensureBackwardBegun, and it only fires because the replay reset
    // `backwardBegun` (its first forward op called beginForwardOp). The same
    // flush is what zeroes the replay's INTERIOR grad buffers; if
    // ensureBackwardBegun ever became idempotent across a replay they would
    // never flush at all (endRegion purges them on the way out) and every
    // interior gradient would start from pool garbage.
    this.ensureBackwardBegun();
    const ed = this.entries.get(dst), es = this.entries.get(src);
    if (!ed || !es) throw new Error("seedGradFrom: tensor has no GPU buffers");
    if (dst.size !== src.size) {
      throw new Error(`seedGradFrom: size mismatch ${dst.size} vs ${src.size}`);
    }
    if (!this.enc) this.enc = this.device.createCommandEncoder();
    this.endPass();
    this.enc.copyBufferToBuffer(es.grad, 0, ed.grad, 0, src.size * 4);
  }

  /** Free every pooled GPU buffer. The backend is unusable afterwards. */
  destroy() {
    this.uninstall();
    this.pool.destroyAll();
  }

  /**
   * Peak resident GPU storage-buffer memory, split into the activation/gradient
   * pool and optimizer state. Both counters only grow (the pool recycles rather
   * than frees; state lives for the run), so these ARE the peak, not a snapshot.
   */
  residentBytes(): { pool: number; state: number; total: number } {
    const pool = this.pool.bytesAllocated();
    return { pool, state: this.stateAllocated, total: pool + this.stateAllocated };
  }

  /**
   * Startup-banner lines describing the resolved device: adapter identity, the
   * granted limits, optional features, and the system-memory
   * pool (on a unified-memory APU this is the shared GPU/CPU pool). Printed once
   * so a headless run has a visible record of what it actually bound to, instead
   * of silently probing capabilities.
   */
  describeDevice(): string[] {
    const c = this.caps;
    const mib = (n: number) => (n / MiB).toFixed(0);
    // Some backends report vendor/arch as "" or the placeholder "0" (Metal):
    // show those as "?" rather than a misleading literal zero.
    const id = (s: string) => (s && s !== "0" ? s : "");
    const vendor = id(c.vendor), arch = id(c.architecture);
    const lines = [
      `  adapter    : ${this.adapterName}` +
      (vendor || arch ? ` (vendor ${vendor || "?"}, arch ${arch || "?"})` : ""),
      `  limits     : maxBuffer ${mib(c.maxBufferSize)} MiB, maxStorageBinding ${
        mib(c.maxStorageBufferBindingSize)
      } MiB, workgroupStorage ${(c.maxComputeWorkgroupStorageSize / 1024).toFixed(0)} KiB, ` +
      `invocations/wg ${c.maxComputeInvocationsPerWorkgroup}`,
      `  features   : timestamp-query ${this.timestampSupported ? "yes" : "no"}, ` +
      `shader-f16 ${c.f16 ? "yes" : "no"}`,
    ];
    const gib = (n: number) => (n / (1024 * 1024 * 1024)).toFixed(1);
    lines.push(`  system mem : ${gib(freemem())} GiB free / ${gib(totalmem())} GiB (unified pool)`);
    return lines;
  }

  // --- timestamp-query profiling -------------------------------------------------

  /**
   * Begin per-kernel GPU-time profiling: until stopProfile(), each dispatch runs
   * in its own compute pass with a begin/end timestamp pair, attributed to its
   * op label, and the deltas accumulate across every sync() window. Numerically
   * a no-op (same kernels, buffers, and order: only pass batching changes).
   * Requires the device to have granted timestamp-query (see initWebGPU).
   * `capDispatches` bounds how many dispatches a single sync() window can time;
   * running past it sets the overflow flag stopProfile() returns (never silent).
   * It is capped at MAX_QUERY_PAIRS: WGPU rejects a query set larger than 4096
   * entries, and one dispatch costs two.
   */
  startProfile(capDispatches = MAX_QUERY_PAIRS) {
    if (!this.timestampSupported) throw new Error("timestamp-query not available on this device");
    if (this.prof) return;
    capDispatches = Math.max(1, Math.min(capDispatches, MAX_QUERY_PAIRS));
    const bytes = capDispatches * 2 * 8;
    this.prof = {
      qs: this.device.createQuerySet({ type: "timestamp", count: capDispatches * 2 }),
      resolve: this.device.createBuffer({
        size: bytes,
        usage: USAGE.QUERY_RESOLVE | USAGE.COPY_SRC,
      }),
      read: this.device.createBuffer({ size: bytes, usage: USAGE.COPY_DST | USAGE.MAP_READ }),
      capPairs: capDispatches,
      idx: 0,
      labels: [],
      totals: new Map(),
      overflow: false,
    };
  }

  /** End profiling and return per-label GPU time (ms), largest first. */
  stopProfile(): { kernels: KernelTime[]; overflow: boolean } {
    const pr = this.prof;
    if (!pr) return { kernels: [], overflow: false };
    this.prof = null;
    const kernels = [...pr.totals]
      .map(([label, v]) => ({ label, ms: v.ms, count: v.count }))
      .sort((a, b) => b.ms - a.ms);
    pr.qs.destroy();
    pr.resolve.destroy();
    pr.read.destroy();
    return { kernels, overflow: pr.overflow };
  }

  /** Drain the timestamps resolved this sync() into per-label totals. */
  private async readProfile(count: number) {
    const pr = this.prof!;
    await pr.read.mapAsync(MAP_MODE_READ);
    const ts = new BigUint64Array(pr.read.getMappedRange(), 0, count);
    const pairs = count >> 1;
    for (let i = 0; i < pairs; i++) {
      const label = pr.labels[i] ?? "?";
      const t = pr.totals.get(label) ?? { ms: 0, count: 0 };
      if (ts[i * 2 + 1] > ts[i * 2]) t.ms += Number(ts[i * 2 + 1] - ts[i * 2]) / 1e6;
      t.count += 1;
      pr.totals.set(label, t);
    }
    pr.read.unmap();
    pr.idx = 0;
    pr.labels = [];
  }

  // --- ops (OpsBackend) ---------------------------------------------------------

  linear(x: Tensor, w: Tensor): Tensor {
    this.beginForwardOp();
    this.curLabel = "linear";
    const [T, inDim] = x.shape;
    const [outDim] = w.shape;
    const ex = this.entryFor(x);
    const ew = this.entryFor(w);
    getLinearForwardHook()?.(w, x, ex.data);
    const { t: out, e: eo } = this.makeOut([T, outDim], [x, w]);
    this.gemm("NT", false, T, outDim, inDim, ex.data, ew.data, eo.data);
    const pg = projectedGradFor(w);
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "linear";
      this.gemm("NN", true, T, inDim, outDim, eo.grad, ew.data, ex.grad);
      // A frozen weight (LoRA base, projected weight) has no dense gradient to
      // accumulate, so its [out,in] accumulator is the shared stub and the dW
      // product is skipped; a projected weight gets G via its device callback.
      if (w.requiresGrad && !pg) {
        this.gemm("TN", true, outDim, inDim, T, eo.grad, ex.data, ew.grad);
      } else if (pg) {
        if (!pg.device) {
          throw new Error("linear: projected weight has no device backward callback");
        }
        pg.device.backward(ex.data, eo.grad, T);
      }
    };
    return out;
  }

  add(a: Tensor, b: Tensor): Tensor {
    this.beginForwardOp();
    this.curLabel = "add";
    const ea = this.entryFor(a);
    const eb = this.entryFor(b);
    const { t: out, e: eo } = this.makeOut(a.shape, [a, b]);
    const n = out.size;
    this.dispatch(
      srcElementwise(
        [bindF32(0, "AB", "read"), bindF32(1, "BB", "read"), bindF32(2, "YB", "read_write")],
        n,
        "YB[i] = AB[i] + BB[i];",
      ),
      [ea.data, eb.data, eo.data],
      ceilDiv(n, 256),
    );
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "add";
      const wa = this.wantsGrad(a, ea);
      const wb = this.wantsGrad(b, eb);
      if (wa && wb && ea.grad === eb.grad) {
        // add(t, t): one accumulator, so it is bound once (see WritableBindingAliasError).
        this.dispatch(
          srcElementwise(
            [bindF32(0, "GB", "read"), bindF32(1, "DA", "read_write")],
            n,
            "DA[i] = DA[i] + 2.0 * GB[i];",
          ),
          [eo.grad, ea.grad],
          ceilDiv(n, 256),
        );
      } else if (wa && wb) {
        this.dispatch(
          srcElementwise(
            [
              bindF32(0, "GB", "read"),
              bindF32(1, "DA", "read_write"),
              bindF32(2, "DB", "read_write"),
            ],
            n,
            "DA[i] = DA[i] + GB[i]; DB[i] = DB[i] + GB[i];",
          ),
          [eo.grad, ea.grad, eb.grad],
          ceilDiv(n, 256),
        );
      } else if (wa || wb) {
        this.dispatch(
          srcElementwise(
            [bindF32(0, "GB", "read"), bindF32(1, "DA", "read_write")],
            n,
            "DA[i] = DA[i] + GB[i];",
          ),
          [eo.grad, wa ? ea.grad : eb.grad],
          ceilDiv(n, 256),
        );
      }
    };
    return out;
  }

  mul(a: Tensor, b: Tensor): Tensor {
    this.beginForwardOp();
    this.curLabel = "mul";
    const ea = this.entryFor(a);
    const eb = this.entryFor(b);
    const { t: out, e: eo } = this.makeOut(a.shape, [a, b]);
    const n = out.size;
    this.dispatch(
      srcElementwise(
        [bindF32(0, "AB", "read"), bindF32(1, "BB", "read"), bindF32(2, "YB", "read_write")],
        n,
        "YB[i] = AB[i] * BB[i];",
      ),
      [ea.data, eb.data, eo.data],
      ceilDiv(n, 256),
    );
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "mul";
      const wa = this.wantsGrad(a, ea);
      const wb = this.wantsGrad(b, eb);
      if (wa && wb && ea.grad === eb.grad) {
        // mul(t, t): one accumulator, so it is bound once (see WritableBindingAliasError).
        this.dispatch(
          srcElementwise(
            [bindF32(0, "GB", "read"), bindF32(1, "AB", "read"), bindF32(2, "DA", "read_write")],
            n,
            "DA[i] = DA[i] + 2.0 * GB[i] * AB[i];",
          ),
          [eo.grad, ea.data, ea.grad],
          ceilDiv(n, 256),
        );
      } else if (wa && wb) {
        this.dispatch(
          srcElementwise(
            [
              bindF32(0, "GB", "read"),
              bindF32(1, "AB", "read"),
              bindF32(2, "BB", "read"),
              bindF32(3, "DA", "read_write"),
              bindF32(4, "DB", "read_write"),
            ],
            n,
            "DA[i] = DA[i] + GB[i] * BB[i]; DB[i] = DB[i] + GB[i] * AB[i];",
          ),
          [eo.grad, ea.data, eb.data, ea.grad, eb.grad],
          ceilDiv(n, 256),
        );
      } else if (wa || wb) {
        // The written side's gradient scales by the OTHER side's data.
        this.dispatch(
          srcElementwise(
            [bindF32(0, "GB", "read"), bindF32(1, "XB", "read"), bindF32(2, "DA", "read_write")],
            n,
            "DA[i] = DA[i] + GB[i] * XB[i];",
          ),
          [eo.grad, wa ? eb.data : ea.data, wa ? ea.grad : eb.grad],
          ceilDiv(n, 256),
        );
      }
    };
    return out;
  }

  silu(x: Tensor): Tensor {
    this.beginForwardOp();
    this.curLabel = "silu";
    const ex = this.entryFor(x);
    const { t: out, e: eo } = this.makeOut(x.shape, [x]);
    const n = out.size;
    this.dispatch(
      srcElementwise(
        [bindF32(0, "XB", "read"), bindF32(1, "YB", "read_write")],
        n,
        "let s = 1.0 / (1.0 + exp(-XB[i])); YB[i] = XB[i] * s;",
      ),
      [ex.data, eo.data],
      ceilDiv(n, 256),
    );
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "silu";
      // Recompute sigmoid from the saved input instead of stashing it, one
      // fewer buffer, and the input is alive in the graph anyway.
      this.dispatch(
        srcElementwise(
          [bindF32(0, "GB", "read"), bindF32(1, "XB", "read"), bindF32(2, "DX", "read_write")],
          n,
          "let s = 1.0 / (1.0 + exp(-XB[i])); DX[i] = DX[i] + GB[i] * (s + XB[i] * s * (1.0 - s));",
        ),
        [eo.grad, ex.data, ex.grad],
        ceilDiv(n, 256),
      );
    };
    return out;
  }

  gelu(x: Tensor): Tensor {
    this.beginForwardOp();
    this.curLabel = "gelu";
    const ex = this.entryFor(x);
    const { t: out, e: eo } = this.makeOut(x.shape, [x]);
    const n = out.size;
    // tanh-approx GELU (ggml GGML_UNARY_OP_GELU): 0.5·x·(1+tanh(K·(x+A·x³))),
    // written with p = (1+tanh u)/2 and q = (1-tanh² u)/4 from TANH_PARTS:
    // gelu = x·p, and its derivative 0.5(1+tanh) + 0.5x(1-tanh²)u' = p + 2x·q·u'.
    this.dispatch(
      srcElementwise(
        [bindF32(0, "XB", "read"), bindF32(1, "YB", "read_write")],
        n,
        "let x = XB[i]; let u = 0.7978845608028654 * (x + 0.044715 * x*x*x);" +
          ` ${TANH_PARTS} YB[i] = x * p;`,
      ),
      [ex.data, eo.data],
      ceilDiv(n, 256),
    );
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "gelu";
      this.dispatch(
        srcElementwise(
          [bindF32(0, "GB", "read"), bindF32(1, "XB", "read"), bindF32(2, "DX", "read_write")],
          n,
          "let x = XB[i]; let x2 = x*x; let u = 0.7978845608028654 * (x + 0.044715 * x*x2);" +
            ` ${TANH_PARTS} let dudx = 0.7978845608028654 * (1.0 + 0.134145 * x2);` +
            " let g = p + 2.0 * x * q * dudx;" +
            " DX[i] = DX[i] + GB[i] * g;",
        ),
        [eo.grad, ex.data, ex.grad],
        ceilDiv(n, 256),
      );
    };
    return out;
  }

  scale(x: Tensor, c: number): Tensor {
    this.beginForwardOp();
    this.curLabel = "scale";
    const ex = this.entryFor(x);
    const { t: out, e: eo } = this.makeOut(x.shape, [x]);
    const n = out.size;
    const cl = f32lit(c);
    this.dispatch(
      srcElementwise(
        [bindF32(0, "XB", "read"), bindF32(1, "YB", "read_write")],
        n,
        `YB[i] = XB[i] * ${cl};`,
      ),
      [ex.data, eo.data],
      ceilDiv(n, 256),
    );
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "scale";
      this.dispatch(
        srcElementwise(
          [bindF32(0, "GB", "read"), bindF32(1, "DX", "read_write")],
          n,
          `DX[i] = DX[i] + GB[i] * ${cl};`,
        ),
        [eo.grad, ex.grad],
        ceilDiv(n, 256),
      );
    };
    return out;
  }

  rmsNorm(x: Tensor, weight: Tensor, eps: number): Tensor {
    const [T, d] = x.shape;
    return this.rmsNormRows(x, weight, T, d, eps, [T, d]);
  }

  rmsNormHeads(x: Tensor, weight: Tensor, T: number, H: number, hd: number, eps: number): Tensor {
    // Per-(token, head) rows are contiguous, so this is rmsNorm on [T*H, hd].
    return this.rmsNormRows(x, weight, T * H, hd, eps, [T, H * hd]);
  }

  embedding(weight: Tensor, ids: number[]): Tensor {
    this.beginForwardOp();
    this.curLabel = "embedding";
    const [V, d] = weight.shape;
    const T = ids.length;
    const ew = this.entryFor(weight);
    const idsBuf = this.uploadU32(ids);
    const { t: out, e: eo } = this.makeOut([T, d], [weight]);
    this.dispatch(srcEmbeddingFwd(T, d), [ew.data, idsBuf, eo.data], ceilDiv(T * d, 256));
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "embedding";
      // Frozen (LoRA base): no accumulator to write, and this dispatch is V*d.
      if (weight.requiresGrad) {
        this.dispatch(srcEmbeddingBwd(T, d, V), [idsBuf, eo.grad, ew.grad], ceilDiv(V * d, 256));
      }
    };
    return out;
  }

  rope(x: Tensor, T: number, H: number, hd: number, base: number, posOffset: number): Tensor {
    this.beginForwardOp();
    this.curLabel = "rope";
    const ex = this.entryFor(x);
    const { t: out, e: eo } = this.makeOut([T, H * hd], [x]);
    const n = T * H * (hd / 2);
    this.dispatch(srcRope(T, H, hd, base, posOffset, false), [ex.data, eo.data], ceilDiv(n, 256));
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "rope";
      this.dispatch(srcRope(T, H, hd, base, posOffset, true), [eo.grad, ex.grad], ceilDiv(n, 256));
    };
    return out;
  }

  attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    T: number,
    Hq: number,
    Hkv: number,
    hd: number,
    window = 0,
  ): Tensor {
    this.beginForwardOp();
    this.curLabel = "attention";
    const a: AttnDims = { T, Hq, Hkv, hd, window };
    const eq = this.entryFor(q);
    const ek = this.entryFor(k);
    const ev = this.entryFor(v);
    const { t: out, e: eo } = this.makeOut([T, Hq * hd], [q, k, v]);
    if (T >= this.attnFlashMinT) {
      // Flash path: per-row logsumexp (O(Hq·T)) is the only side buffer,
      // no [Hq,T,T] allocation, so context length is no longer capped by
      // maxStorageBufferBindingSize.
      const lse = this.acquireTransient(Hq * T * 4);
      // Sub-labelled per kernel: the flash path's three backward kernels have
      // very different costs, and a single "attention" total hides which one a
      // change moved (see `bench`).
      this.curLabel = "attention.fwd";
      this.dispatch(
        srcAttnFwd(a),
        [eq.data, ek.data, ev.data, eo.data, lse],
        ceilDiv(Hq * T, 64),
      );
      out._backward = () => {
        this.ensureBackwardBegun();
        const dRow = this.acquireTransient(Hq * T * 4);
        this.curLabel = "attention.bwdD";
        this.dispatch(srcAttnBwdD(a), [eo.grad, eo.data, dRow], ceilDiv(Hq * T, 64));
        this.curLabel = "attention.bwdDq";
        this.dispatch(
          srcAttnBwdDq(a),
          [eq.data, ek.data, ev.data, eo.grad, lse, dRow, eq.grad],
          ceilDiv(Hq * T, 64),
        );
        this.curLabel = "attention.bwdDkv";
        // k and v sharing one accumulator (attention(q, k, k)) cannot bind it as
        // both DK and DV, so that variant sums the two into a single binding.
        const kvShared = ek.grad === ev.grad;
        this.dispatch(
          srcAttnBwdDkv(a, kvShared),
          kvShared
            ? [eq.data, ek.data, ev.data, eo.grad, lse, dRow, ek.grad]
            : [eq.data, ek.data, ev.data, eo.grad, lse, dRow, ek.grad, ev.grad],
          ceilDiv(T, 64),
          Hkv,
        );
      };
    } else {
      // Materialized path: [Hq,T,T] probability buffer, faster at small T
      // where flash's one-thread-per-row layout underoccupies the GPU.
      const probs = this.acquireTransient(Hq * T * T * 4);
      this.dispatch(srcAttnProbs(a), [eq.data, ek.data, probs], ceilDiv(Hq * T, 64));
      this.dispatch(srcAttnOut(a), [probs, ev.data, eo.data], ceilDiv(T * Hq * hd, 64));
      out._backward = () => {
        this.ensureBackwardBegun();
        this.curLabel = "attention";
        const dScore = this.acquireTransient(Hq * T * T * 4);
        this.dispatch(srcAttnDScore(a), [eo.grad, ev.data, probs, dScore], ceilDiv(Hq * T, 64));
        this.dispatch(srcAttnDq(a), [dScore, ek.data, eq.grad], ceilDiv(T * Hq * hd, 64));
        this.dispatch(srcAttnDkv(a, false), [dScore, eq.data, ek.grad], ceilDiv(T * Hkv * hd, 64));
        this.dispatch(srcAttnDkv(a, true), [probs, eo.grad, ev.grad], ceilDiv(T * Hkv * hd, 64));
      };
    }
    return out;
  }

  /**
   * Readout matmul fused into cross-entropy, streaming the vocab in chunks.
   *
   * The dense path keeps three [T, vocab] buffers live (the readout's data and
   * grad from `linear`, plus `probs` in `crossEntropy`). At vocab 151936 one of
   * them is 1.16 GiB at T=2048 and 2.32 GiB at T=4096, so the binding limit,
   * not free memory, is what ends long-context training. Here the widest live
   * buffer is [T, chunk] and backward recomputes each chunk's logits.
   *
   * The softmax statistics and the chunk scratch are transients held from
   * forward until backward reads them, so backward must run before the next
   * sync() or reclaimStepTransients(). That is the same contract crossEntropy
   * already has for its probs/rowInv, and the training loops satisfy it by
   * calling backward() immediately; this op just holds more across the boundary.
   *
   * Targets are validated by the wrapper in autograd.ts, above the dispatch,
   * which hands down the kept-row count. This used to call keptRowsInVocab
   * itself, one of the two guards that lived under a dispatch and so had to be
   * repeated per implementation.
   */
  fusedCrossEntropy(
    hidden: Tensor,
    w: Tensor,
    targets: number[],
    chunk: number,
    kept: number,
    weights?: number[],
  ): Tensor {
    this.beginForwardOp();
    this.curLabel = "fusedCe";
    const [T, H] = hidden.shape;
    const [V] = w.shape;
    const eh = this.entryFor(hidden);
    const ew = this.entryFor(w);
    const tgtBuf = this.uploadU32(targets); // a target of -1 uploads as 0xffffffff (ignore)
    const divBuf = this.uploadF32([kept > 0 ? kept : 1]);
    const weightBuf = weights === undefined ? null : this.uploadF32(weights);

    // Seeded by upload rather than by a clear: pooled buffers arrive dirty, and
    // the running maximum has to start below every real logit. -3.0e38 matches
    // the sentinel the chunk kernel rescales against.
    const mxBuf = this.uploadF32(new Array(T).fill(-3.0e38));
    const sumBuf = this.uploadF32(new Array(T).fill(0));
    const tlBuf = this.uploadF32(new Array(T).fill(0));
    const ltBuf = this.acquireTransient(T * 4);

    // One scratch buffer, reused by every chunk in both directions. Sized for
    // the widest chunk; a ragged last chunk simply uses less of it.
    const chunkBuf = this.acquireTransient(T * Math.min(chunk, V) * 4);
    const spans: { v0: number; vc: number }[] = [];
    for (let v0 = 0; v0 < V; v0 += chunk) spans.push({ v0, vc: Math.min(chunk, V - v0) });

    for (const { v0, vc } of spans) {
      this.gemm("NT", false, T, vc, H, eh.data, ew.data, chunkBuf, v0);
      this.dispatch(
        srcCeChunkStats(T, vc, v0),
        [chunkBuf, tgtBuf, mxBuf, sumBuf, tlBuf],
        gridRows(T).x,
        gridRows(T).y,
      );
    }
    this.dispatch(srcCeLossFromStats(T), [mxBuf, sumBuf, tlBuf, tgtBuf, ltBuf], ceilDiv(T, 256));

    const { t: loss, e: eo } = this.makeOut([1], [hidden, w]);
    if (weightBuf) this.dispatch(srcCeReduceWeighted(T), [ltBuf, weightBuf, eo.data], 1);
    else this.dispatch(srcCeReduce(T), [ltBuf, divBuf, eo.data], 1);

    loss._backward = () => {
      // backward(loss, seed) wrote the seed into the HOST grad array; push it to
      // the device after the grad clears are flushed, as the dense path does.
      this.ensureBackwardBegun();
      this.curLabel = "fusedCe";
      this.queue.writeBuffer(eo.grad, 0, loss.grad);
      for (const { v0, vc } of spans) {
        this.gemm("NT", false, T, vc, H, eh.data, ew.data, chunkBuf, v0);
        const g = grid2D(T * vc);
        if (weightBuf) {
          this.dispatch(
            srcCeChunkGradWeighted(T, vc, v0),
            [chunkBuf, tgtBuf, mxBuf, sumBuf, eo.grad, weightBuf],
            g.x,
            g.y,
          );
        } else {
          this.dispatch(
            srcCeChunkGrad(T, vc, v0),
            [chunkBuf, tgtBuf, mxBuf, sumBuf, eo.grad, divBuf],
            g.x,
            g.y,
          );
        }
        this.gemm("NN", true, T, H, vc, chunkBuf, ew.data, eh.grad, v0);
        if (w.requiresGrad) this.gemm("TN", true, vc, H, T, chunkBuf, eh.data, ew.grad, v0);
      }
    };
    return loss;
  }

  /**
   * As fusedCrossEntropy: validated above the dispatch, `kept` passed down.
   *
   * No kernel could make this check, wherever it is called from. The logits
   * buffer is bound whole, so LOG[t * V + tgt] with tgt >= V is an in-bounds
   * read of the next row, measured identical to the reference's wrong value rather
   * than trapping.
   *
   * Validating in the wrapper also made a claim true that the old comment here
   * asserted and did not deliver: a refusal now leaves no pool state behind.
   * The check used to sit after entryFor(logits), which for a first-seen
   * trainable host tensor takes two persistent buffers, writes the upload,
   * registers an entry and queues a clear. (A frozen one takes one buffer plus
   * the shared stub and queues nothing, but every caller here is trainable.)
   */
  crossEntropy(logits: Tensor, targets: number[], kept: number, weights?: number[]): Tensor {
    this.beginForwardOp();
    this.curLabel = "crossEntropy";
    const [T, V] = logits.shape;
    const el = this.entryFor(logits);
    const tgtBuf = this.uploadU32(targets); // a target of -1 uploads as 0xffffffff (ignore)
    const divBuf = this.uploadF32([kept > 0 ? kept : 1]); // mean over kept rows (== T unmasked)
    const weightBuf = weights === undefined ? null : this.uploadF32(weights);
    // probs holds unnormalized exp(z-max); rowInv holds each row's 1/Σ, which
    // the backward applies (srcCeFwd).
    const probs = this.acquireTransient(T * V * 4);
    const perRow = this.acquireTransient(T * 4);
    const rowInv = this.acquireTransient(T * 4);
    const { t: loss, e: eo } = this.makeOut([1], [logits]);
    const gRows = gridRows(T);
    this.dispatch(
      srcCeFwd(T, V),
      [el.data, tgtBuf, probs, perRow, rowInv],
      gRows.x,
      gRows.y,
    );
    if (weightBuf) this.dispatch(srcCeReduceWeighted(T), [perRow, weightBuf, eo.data], 1);
    else this.dispatch(srcCeReduce(T), [perRow, divBuf, eo.data], 1);
    loss._backward = () => {
      // backward(loss, seed) already wrote the seed into the HOST grad array;
      // push it into the GPU-side loss grad after the grad clears are flushed.
      this.ensureBackwardBegun();
      this.curLabel = "crossEntropy";
      this.queue.writeBuffer(eo.grad, 0, loss.grad);
      if (weightBuf) {
        this.dispatch(
          srcCeBwdWeighted(T, V),
          [probs, tgtBuf, eo.grad, weightBuf, el.grad, rowInv],
          ceilDiv(T * V, 256),
        );
      } else {
        this.dispatch(
          srcCeBwd(T, V),
          [probs, tgtBuf, eo.grad, divBuf, el.grad, rowInv],
          ceilDiv(T * V, 256),
        );
      }
    };
    return loss;
  }

  /** Forward-only per-row log probabilities for the GRPO parity check. */
  tokenLogProbs(logits: Tensor, targets: number[]): Tensor {
    this.beginForwardOp();
    this.curLabel = "tokenLogProbs";
    const [T, V] = logits.shape;
    const el = this.entryFor(logits);
    const tgtBuf = this.uploadU32(targets);
    const { t: out, e: eo } = this.makeOut([T], []);
    const gRows = gridRows(T);
    this.dispatch(srcCeLogProbs(T, V), [el.data, tgtBuf, eo.data], gRows.x, gRows.y);
    return out;
  }

  /** Chunked-readout form of tokenLogProbs. */
  fusedTokenLogProbs(
    hidden: Tensor,
    w: Tensor,
    targets: number[],
    chunk: number,
  ): Tensor {
    this.beginForwardOp();
    this.curLabel = "fusedTokenLogProbs";
    const [T, H] = hidden.shape;
    const [V] = w.shape;
    const eh = this.entryFor(hidden);
    const ew = this.entryFor(w);
    const tgtBuf = this.uploadU32(targets);
    const mxBuf = this.uploadF32(new Array(T).fill(-3.0e38));
    const sumBuf = this.uploadF32(new Array(T).fill(0));
    const tlBuf = this.acquireTransient(T * 4);
    const chunkBuf = this.acquireTransient(T * Math.min(chunk, V) * 4);
    const spans: { v0: number; vc: number }[] = [];
    for (let v0 = 0; v0 < V; v0 += chunk) spans.push({ v0, vc: Math.min(chunk, V - v0) });
    for (const { v0, vc } of spans) {
      this.gemm("NT", false, T, vc, H, eh.data, ew.data, chunkBuf, v0);
      this.dispatch(
        srcCeChunkStats(T, vc, v0),
        [chunkBuf, tgtBuf, mxBuf, sumBuf, tlBuf],
        gridRows(T).x,
        gridRows(T).y,
      );
    }
    const { t: out, e: eo } = this.makeOut([T], []);
    this.dispatch(
      srcCeLogProbsFromStats(T),
      [mxBuf, sumBuf, tlBuf, tgtBuf, eo.data],
      ceilDiv(T, 256),
    );
    return out;
  }

  softCrossEntropy(
    logits: Tensor,
    teacherIds: number[],
    teacherProbs: number[],
    k: number,
    kept: number,
  ): Tensor {
    this.beginForwardOp();
    this.curLabel = "softCrossEntropy";
    // Shapes, teacher ids and the kept-row count all come from the
    // softCrossEntropy wrapper, above this dispatch.
    const [T, V] = logits.shape;
    const el = this.entryFor(logits);
    const idBuf = this.uploadU32(teacherIds); // a first id of -1 uploads as 0xffffffff (ignore)
    const qBuf = this.uploadF32(teacherProbs);
    const divBuf = this.uploadF32([kept > 0 ? kept : 1]); // mean over kept rows
    const probs = this.acquireTransient(T * V * 4);
    const perRow = this.acquireTransient(T * 4);
    const rowMass = this.acquireTransient(T * 4);
    const rowInv = this.acquireTransient(T * 4);
    const { t: loss, e: eo } = this.makeOut([1], [logits]);
    const gRows = gridRows(T);
    this.dispatch(
      srcSoftCeFwd(T, V, k),
      [el.data, idBuf, qBuf, probs, perRow, rowMass, rowInv],
      gRows.x,
      gRows.y,
    );
    this.dispatch(srcCeReduce(T), [perRow, divBuf, eo.data], 1);
    loss._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "softCrossEntropy";
      this.queue.writeBuffer(eo.grad, 0, loss.grad);
      // Dense (+S·p) then sparse (−q): consecutive dispatches in a pass are
      // ordered, so the second safely read-modify-writes what the first wrote.
      this.dispatch(
        srcSoftCeBwdP(T, V, k),
        [probs, idBuf, rowMass, eo.grad, divBuf, el.grad, rowInv],
        ceilDiv(T * V, 256),
      );
      this.dispatch(
        srcSoftCeBwdQ(T, V, k),
        [idBuf, qBuf, eo.grad, divBuf, el.grad],
        ceilDiv(T, 64),
      );
    };
    return loss;
  }

  // --- shared machinery -----------------------------------------------------------

  /**
   * A forward op after a backward means a new micro-batch graph: arm the
   * clears-then-seed flush for the next backward pass.
   */
  private beginForwardOp() {
    this.backwardBegun = false;
    this.droppedClearsForGraph = false;
    if (this.deviceError) throw new Error(this.deviceError);
  }

  /**
   * First backward closure of a graph: flush the pending gradient-buffer
   * clears and submit, so a subsequent queue.writeBuffer of the loss seed
   * lands AFTER the clears in queue order.
   */
  private ensureBackwardBegun() {
    if (this.backwardBegun) return;
    // The invariant recycling already needed, made loud for the one ordering the
    // flag can see. Before the clears were conditional this was wrong but
    // survivable: the buffers went back to the pool zeroed. Now they go back
    // dirty, so a backward over a graph built before a sync would accumulate
    // into whatever reacquired them and report a believable number.
    //
    // The reset in beginForwardOp bounds what this catches to a backward with no
    // forward op in between. Forward A, sync, forward B, backward A slips
    // through, as it did before this change; the flag narrows the window, it
    // does not close it. Under --recompute that ordering is routine rather than
    // exotic, a checkpoint replay's own forward being that forward B, and it
    // still throws on a real model only because the loss and readout backwards
    // run before any checkpoint block.
    if (this.droppedClearsForGraph) {
      throw new Error(
        "backward over a graph built before a sync(): that sync recycled the graph's " +
          "gradient buffers and discarded their clears, so this backward would " +
          "accumulate into pool garbage",
      );
    }
    this.backwardBegun = true;
    this.endPass();
    if (this.pendingClears.length > 0) {
      if (!this.enc) this.enc = this.device.createCommandEncoder();
      for (const b of this.pendingClears) this.enc.clearBuffer(b);
      this.gradClearsIssued += this.pendingClears.length;
      this.pendingClears = [];
      this.pendingGraphClears = false;
    }
    this.submit();
  }

  /** Seed an output tensor's GPU gradient from its host grad array (tests). */
  seedGradFromHost(t: Tensor) {
    this.ensureBackwardBegun();
    const e = this.entries.get(t);
    if (!e) throw new Error("seedGradFromHost: tensor has no GPU buffers");
    this.queue.writeBuffer(e.grad, 0, t.grad);
  }

  // --- raw-buffer access for GPU-side optimizers (see muon-gpu.ts) ---------------

  /**
   * The device buffers backing an external tensor, creating them (and
   * uploading the current host data) on first use. The buffers are stable for
   * the tensor's lifetime, so an optimizer can capture them once.
   */
  buffersFor(t: Tensor): { data: GpuBuffer; grad: GpuBuffer } {
    const e = this.entryFor(t);
    return { data: e.data, grad: e.grad };
  }

  /**
   * Stop sync() from reading this tensor's gradient back to the host: a GPU
   * optimizer consumes it in place. Per-step grad clearing is unaffected.
   */
  keepGradOnDevice(t: Tensor) {
    this.gradKeptOnDevice.add(t);
  }

  /**
   * A fresh zero-initialized storage buffer OUTSIDE the pool. Optimizer state
   * (momentum) must survive sync()'s transient recycling and must start at
   * exactly zero: pooled buffers come back dirty, freshly created ones are
   * guaranteed zeroed by the WebGPU spec.
   */
  createStateBuffer(bytes: number): GpuBuffer {
    const size = Math.max(4, Math.ceil(bytes / 4) * 4);
    guardBufferSize(size, this.caps.maxStorageBufferBindingSize);
    this.stateAllocated += size;
    return this.device.createBuffer({
      size,
      usage: USAGE.STORAGE | USAGE.COPY_SRC | USAGE.COPY_DST,
    });
  }

  /**
   * Overwrite a state buffer's contents from the host. Used for small
   * scalars a kernel reads each step (e.g. a scheduled learning rate held in
   * a 1-element buffer): the value updates in place, so the bind group cached
   * by prepareDispatch stays valid. Like uploadParams, the write is ordered
   * before any command buffer submitted after this call.
   */
  writeStateBuffer(buf: GpuBuffer, values: Float32Array) {
    this.queue.writeBuffer(buf, 0, values);
  }

  /**
   * Upload one refit's Omega into a pooled transient buffer. It is bound only
   * by the calibration dispatches and is recycled by the following sync; it is
   * never optimizer state or checkpoint data.
   */
  uploadTransientF32(values: Float32Array): GpuBuffer {
    if (values.length === 0) throw new Error("uploadTransientF32: empty array");
    const buf = this.acquireTransient(values.length * 4);
    this.queue.writeBuffer(buf, 0, values);
    return buf;
  }

  /**
   * Read one tensor's device data without a full sync(). This is for a
   * mid-graph value such as GRPO's per-token log-probs: the graph, its
   * transients, touchedExternals and pending gradient clears all stay live for
   * the backward that follows. The returned array is a snapshot; t.data is not
   * changed. A tensor that was never materialized is already host-authoritative.
   */
  async readValues(t: Tensor): Promise<Float32Array> {
    const e = this.entries.get(t);
    if (!e) return new Float32Array(t.data);
    this.endPass();
    if (!this.enc) this.enc = this.device.createCommandEncoder();
    const stage = this.copyToStaging(e.data, t.size * 4);
    this.submit();
    await stage.mapAsync(MAP_MODE_READ);
    const out = new Float32Array(t.size);
    out.set(new Float32Array(stage.getMappedRange(), 0, t.size));
    stage.unmap();
    stage.destroy();
    if (this.deviceError) throw new Error(this.deviceError);
    return out;
  }

  /**
   * Read a state buffer's contents back to the host, for checkpointing
   * optimizer state (momentum, Adam moments). Flushes pending encoder work,
   * copies to a mappable staging buffer, and returns `elems` f32 values. Call
   * outside the hot loop (e.g. at checkpoint time, after syncWeightsToHost).
   */
  async readStateBuffer(buf: GpuBuffer, elems: number): Promise<Float32Array> {
    this.endPass();
    if (!this.enc) this.enc = this.device.createCommandEncoder();
    const stage = this.copyToStaging(buf, elems * 4);
    this.submit();
    await stage.mapAsync(MAP_MODE_READ);
    const out = new Float32Array(elems);
    out.set(new Float32Array(stage.getMappedRange(), 0, elems));
    stage.unmap();
    stage.destroy();
    return out;
  }

  /**
   * Record one dispatch immediately, for buffers that may be pooled transients
   * (the calibration hook sees a live activation buffer, not an optimizer state
   * buffer). `prepareDispatch` is the persistent-buffer fast path; this is the
   * explicit escape hatch and rebuilds the bind group for this one dispatch.
   */
  dispatchNow(
    code: string,
    buffers: GpuBuffer[],
    x: number,
    y = 1,
    label = "",
  ): void {
    const previous = this.curLabel;
    if (label) this.curLabel = label;
    try {
      this.dispatch(code, buffers, x, y, 1);
    } finally {
      this.curLabel = previous;
    }
  }

  /**
   * Resolve pipeline + bind group once and return a closure that records the
   * dispatch. Only valid for PERSISTENT buffers (a pooled transient may be
   * recycled under the cached bind group). An optimizer re-records identical
   * dispatches every step, so this removes the dominant per-step encode cost
   * (measured: bind-group/source rebuilding was ~85% of the optimizer step).
   */
  prepareDispatch(code: string, buffers: GpuBuffer[], x: number, y = 1, label = ""): () => void {
    const { p, writable } = this.pipeline(code);
    // Checked once here rather than per call: the buffers are fixed for the
    // closure's life, so the per-step path pays nothing for it.
    assertNoWritableAlias(writable, buffers, label);
    const group = this.bindGroup(p, buffers);
    return () => this.recordDispatch(p, group, x, y, 1, label);
  }

  /** prepareDispatch for the tiled GEMM (flavors as in srcGemm). */
  prepareGemm(
    kind: "NT" | "NN" | "TN",
    accum: boolean,
    M: number,
    N: number,
    K: number,
    a: GpuBuffer,
    b: GpuBuffer,
    c: GpuBuffer,
    label = "",
  ): () => void {
    return this.prepareDispatch(
      srcGemm(kind, accum, M, N, K),
      [a, b, c],
      ceilDiv(N, GEMM_BN),
      ceilDiv(M, GEMM_BM),
      label,
    );
  }

  private entryFor(t: Tensor): Entry {
    let e = this.entries.get(t);
    if (!e) {
      // A tensor first seen as an op input was created outside the backend
      // (parameter or test input): upload its host data and give it a
      // persistent gradient accumulator.
      const bytes = t.size * 4;
      // A frozen external never has a gradient written to it (every op that
      // would guards on requiresGrad), so it shares one small stub instead of a
      // full-size accumulator. At LoRA rank 16 on a 293M model that is the
      // difference between 1.2 GB of gradient buffers and none.
      e = {
        data: this.acquirePersistent(bytes),
        grad: t.requiresGrad ? this.acquirePersistent(bytes) : this.frozenGradStub(),
        bytes,
        external: true,
        gradNeedsClear: t.requiresGrad, // pool buffers arrive dirty
      };
      this.entries.set(t, e);
      this.queue.writeBuffer(e.data, 0, t.data);
    }
    // Load-bearing for --recompute as well as for grad accumulation: a replay
    // calls entryFor on every parameter again, and re-queuing e.grad for a clear
    // would zero parameter gradients mid-backward, wiping every block already
    // processed. reclaimStepTransients deliberately leaves this set alone so the
    // guard keeps holding across micro-batches.
    if (e.external && !this.touchedExternals.has(t)) {
      this.touchedExternals.add(t);
      if (e.gradNeedsClear) {
        this.pendingClears.push(e.grad);
        e.gradNeedsClear = false;
      }
    }
    return e;
  }

  private makeOut(shape: number[], prev: Tensor[]): { t: Tensor; e: Entry } {
    const t = Tensor.zeros(shape);
    t._prev = prev;
    const bytes = t.size * 4;
    const e: Entry = {
      data: this.acquireRecycled(bytes),
      grad: this.acquireRecycled(bytes),
      bytes,
      external: false,
      gradNeedsClear: false,
    };
    // Gradients accumulate with +=, so the (possibly recycled) buffer must be
    // zeroed before this graph's backward pass runs, if one runs at all: sync()
    // drops the queue when none began.
    this.pendingClears.push(e.grad);
    this.pendingGraphClears = true;
    this.entries.set(t, e);
    return { t, e };
  }

  /**
   * One shared, never-read gradient buffer for frozen externals. Bound where an
   * `Entry.grad` is structurally required but nothing writes it; sharing is safe
   * precisely because nothing writes it.
   */
  private frozenGradStub(): GpuBuffer {
    if (!this.frozenStub) this.frozenStub = this.acquirePersistent(256);
    return this.frozenStub;
  }

  /**
   * Whether backward should accumulate into `t`'s gradient. Not bare
   * `requiresGrad`: graph outputs are built with it false and still carry the
   * gradient backward. Only a frozen external has nothing to accumulate, and its
   * grad may be the shared stub, which two frozen inputs would then both bind.
   */
  private wantsGrad(t: Tensor, e: Entry): boolean {
    return !e.external || t.requiresGrad;
  }

  private acquirePersistent(bytes: number): GpuBuffer {
    return this.pool.acquire(bytes).buf;
  }

  /**
   * The smallest region-released buffer that fits, else a fresh pool
   * acquisition. Best fit rather than exact: `acquire` already hands out a
   * rounded-up bucket, so binding a buffer wider than the request is what
   * every op already does, and accepting one here is the difference between
   * reusing a block and allocating beside it. Only makeOut calls this (see
   * regionFree).
   */
  private acquireRecycled(bytes: number): GpuBuffer {
    const want = this.pool.bucketSize(bytes);
    let best = -1;
    for (let i = 0; i < this.regionFree.length; i++) {
      const size = this.regionFree[i].size;
      if (size >= want && (best < 0 || size < this.regionFree[best].size)) best = i;
    }
    if (best < 0) return this.acquireTransient(bytes);
    const tr = this.regionFree.splice(best, 1)[0];
    this.transients.push(tr);
    return tr.buf;
  }

  private acquireTransient(bytes: number): GpuBuffer {
    const { buf, size } = this.pool.acquire(bytes);
    this.transients.push({ buf, size });
    return buf;
  }

  private uploadU32(values: number[]): GpuBuffer {
    const buf = this.acquireTransient(values.length * 4);
    // Ordered on both sides. Forward: queue.writeBuffer executes before any
    // later-submitted encoder, and this buffer can't appear in already-encoded
    // (unsubmitted) passes, since it was free in the pool until this call.
    // Backward, which is what makes recycling in sync() safe: the write cannot
    // overtake an already-submitted pass that is still reading this buffer,
    // because both are queue operations and the queue runs them in issue order.
    this.queue.writeBuffer(buf, 0, Uint32Array.from(values));
    return buf;
  }

  private uploadF32(values: number[]): GpuBuffer {
    const buf = this.acquireTransient(values.length * 4);
    this.queue.writeBuffer(buf, 0, Float32Array.from(values));
    return buf;
  }

  private gemm(
    kind: "NT" | "NN" | "TN",
    accum: boolean,
    M: number,
    N: number,
    K: number,
    a: GpuBuffer,
    b: GpuBuffer,
    c: GpuBuffer,
    off = 0,
  ) {
    this.dispatch(
      srcGemm(kind, accum, M, N, K, off),
      [a, b, c],
      ceilDiv(N, GEMM_BN),
      ceilDiv(M, GEMM_BM),
    );
  }

  private rmsNormRows(
    x: Tensor,
    weight: Tensor,
    rows: number,
    d: number,
    eps: number,
    outShape: number[],
  ): Tensor {
    this.beginForwardOp();
    this.curLabel = "rmsnorm";
    const ex = this.entryFor(x);
    const ew = this.entryFor(weight);
    const { t: out, e: eo } = this.makeOut(outShape, [x, weight]);
    const rInv = this.acquireTransient(rows * 4);
    this.dispatch(srcRmsNormFwd(rows, d, eps), [ex.data, ew.data, eo.data, rInv], rows);
    out._backward = () => {
      this.ensureBackwardBegun();
      this.curLabel = "rmsnorm";
      this.dispatch(srcRmsNormBwdX(rows, d), [ex.data, ew.data, eo.grad, rInv, ex.grad], rows);
      if (weight.requiresGrad) {
        this.dispatch(
          srcRmsNormBwdW(rows, d),
          [ex.data, eo.grad, rInv, ew.grad],
          ceilDiv(d, 64),
        );
      }
    };
    return out;
  }

  private pipeline(code: string): CachedPipeline {
    let c = this.pipelines.get(code);
    if (!c) {
      const p = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: this.device.createShaderModule({ code }), entryPoint: "main" },
      });
      c = { p, writable: parseWritableBindings(code) };
      this.pipelines.set(code, c);
    }
    return c;
  }

  private bindGroup(p: GpuPipeline, buffers: GpuBuffer[]): unknown {
    return this.device.createBindGroup({
      layout: p.getBindGroupLayout(0),
      entries: buffers.map((buf, i) => ({ binding: i, resource: { buffer: buf } })),
    });
  }

  private dispatch(code: string, buffers: GpuBuffer[], x: number, y = 1, z = 1) {
    const { p, writable } = this.pipeline(code);
    assertNoWritableAlias(writable, buffers, this.curLabel);
    this.recordDispatch(p, this.bindGroup(p, buffers), x, y, z, this.curLabel);
  }

  /**
   * Record one dispatch into the shared encoder. Normally many dispatches share
   * one open compute pass (batched, minimal overhead). While profiling, each
   * dispatch instead runs in its own pass carrying a begin/end timestamp pair,
   * attributed to `label`; the kernels, buffers, and order are identical, so
   * results are unchanged: only the pass batching differs.
   */
  private recordDispatch(
    p: GpuPipeline,
    group: unknown,
    x: number,
    y: number,
    z: number,
    label: string,
  ) {
    if (!this.enc) this.enc = this.device.createCommandEncoder();
    // Fold an x-workgroup count over the per-dimension cap into a 2-D grid. The
    // overflow-capable kernels (elementwise, rmsNorm rows, embedding, rope,
    // cross-entropy, AdamW) bake the matching gridX via grid2D/gridRows to
    // rebuild their index as gid.y*gridX*256 + gid.x; kernels that stay under
    // the cap dispatch unchanged (gy stays 1).
    let gx = x, gy = y;
    if (x > MAX_WG) {
      if (y !== 1) throw new Error(`dispatch x=${x} exceeds the workgroup cap with y=${y}`);
      gx = MAX_WG;
      gy = ceilDiv(x, MAX_WG);
    }
    const pr = this.prof;
    if (pr) {
      this.endPass();
      let ts: TimestampWrites | undefined;
      if (pr.idx + 2 <= pr.capPairs * 2) {
        ts = {
          querySet: pr.qs,
          beginningOfPassWriteIndex: pr.idx,
          endOfPassWriteIndex: pr.idx + 1,
        };
        pr.labels.push(label || "?");
        pr.idx += 2;
      } else {
        pr.overflow = true;
      }
      const pass = this.enc.beginComputePass(ts ? { timestampWrites: ts } : undefined);
      pass.setPipeline(p);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(gx, gy, z);
      pass.end();
      return;
    }
    if (!this.pass) this.pass = this.enc.beginComputePass();
    this.pass.setPipeline(p);
    this.pass.setBindGroup(0, group);
    this.pass.dispatchWorkgroups(gx, gy, z);
  }

  private endPass() {
    if (this.pass) {
      this.pass.end();
      this.pass = null;
    }
  }

  private submit() {
    this.endPass();
    if (this.enc) {
      this.queue.submit([this.enc.finish()]);
      this.enc = null;
    }
  }

  private copyToStaging(src: GpuBuffer, bytes: number): GpuBuffer {
    const stage = this.device.createBuffer({
      size: Math.ceil(bytes / 4) * 4,
      usage: USAGE.MAP_READ | USAGE.COPY_DST,
    });
    this.enc!.copyBufferToBuffer(src, 0, stage, 0, bytes);
    return stage;
  }
}

/**
 * The device, or a clear stop. Every command that computes needs one: there is
 * no CPU execution path, so a null adapter is the end of the road rather than a
 * slower route to the same answer.
 */
export async function requireGPU(purpose: string): Promise<WebGPUBackend> {
  const gpu = await initWebGPU();
  if (!gpu) throw new Error(`no GPU adapter found, and ${purpose} needs one`);
  return gpu;
}

/**
 * Probe for a WebGPU device, null when the machine has no usable adapter.
 * `requireGPU` is what commands call; this stays exported for the parity suite,
 * which skips rather than fails where there is no device.
 */
export async function initWebGPU(): Promise<WebGPUBackend | null> {
  // oxlint-disable-next-line typescript/no-explicit-any
  const nav: any = (globalThis as any).navigator;
  // try/catch rather than `.catch`: a partial navigator.gpu polyfill can reject,
  // throw synchronously, be absent, or return a non-promise, and only the first
  // of those is a rejection. All four have to reach the "no adapter" message
  // rather than a stack trace.
  // oxlint-disable-next-line typescript/no-explicit-any
  let adapter: any = null;
  try {
    adapter = await nav.gpu.requestAdapter();
  } catch {
    adapter = null;
  }
  if (!adapter) return null;
  // Request the adapter's own maximum buffer limits instead of the WebGPU
  // spec's conservative default (128 MiB per storage buffer binding).
  // Attention is flash-tiled and no longer binds a [heads,T,T] buffer, but
  // other single buffers still grow with model/context size (logits [T,V]
  // and their gradients, embedding-weight gradients), so headroom stays
  // useful. Asking for exactly the adapter's reported ceiling can never
  // exceed what it supports; fall back to the default-limits device on the
  // rare adapter that still rejects it, so WebGPU availability itself never
  // regresses.
  // Opt into timestamp-query when the adapter offers it, so per-kernel GPU-time
  // profiling (startProfile) is available; absence just disables profiling.
  // Opt into optional features when offered: timestamp-query enables per-kernel
  // profiling (startProfile).
  const feats: string[] = [];
  if (adapter.features?.has?.("timestamp-query")) feats.push("timestamp-query");
  let device: GpuDevice;
  try {
    device = await adapter.requestDevice({
      requiredLimits: {
        maxBufferSize: adapter.limits.maxBufferSize,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      },
      requiredFeatures: feats,
    });
  } catch {
    device = await adapter.requestDevice();
  }
  const name = adapter.info?.description || adapter.info?.vendor || "unknown adapter";
  // Capture the GRANTED limits (device.limits), falling back to the adapter's
  // reported maxima, we request exactly those, so they normally coincide. Both
  // are read untyped: the structural GpuDevice type declares only one limit.
  // oxlint-disable-next-line typescript/no-explicit-any
  const dl: any = (device as any).limits ?? {};
  const al = adapter.limits ?? {};
  const num = (k: string) => Number(dl[k] ?? al[k] ?? 0);
  const caps: DeviceCaps = {
    vendor: String(adapter.info?.vendor ?? ""),
    architecture: String(adapter.info?.architecture ?? ""),
    maxBufferSize: num("maxBufferSize"),
    maxStorageBufferBindingSize: num("maxStorageBufferBindingSize"),
    maxComputeWorkgroupStorageSize: num("maxComputeWorkgroupStorageSize"),
    maxComputeInvocationsPerWorkgroup: num("maxComputeInvocationsPerWorkgroup"),
    f16: !!device.features?.has?.("shader-f16"),
  };
  noteAdapter(String(name), caps.vendor, caps.architecture);
  return new WebGPUBackend(
    device,
    String(name),
    !!device.features?.has?.("timestamp-query"),
    caps,
  );
}
