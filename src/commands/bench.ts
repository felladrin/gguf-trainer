// `bench`: fixed-shape kernel timings, so a kernel change is measured instead of argued.
//
// Two numbers per suite:
//   - wall: one full iteration the way training runs it, dispatches batched into
//     a single compute pass. It includes the host-side graph build and gradient
//     readback, so it is the end-to-end feel of the op, not the kernel's cost.
//   - the per-kernel table from startProfile(), which is GPU time only. This is
//     the number to compare when A/B-ing a kernel. Profiling puts each dispatch
//     in its own pass, which inflates the total, so read the table as a split
//     between kernels rather than as a duration.
//
// Shapes default to the published Minueza-3-95M-Base geometry (hidden 640,
// 10 query heads over 5 KV heads, head-dim 64, window 1024, vocab 32768), so a
// run here is comparable to the throughput table in agents.md.

import { freemem, totalmem } from "node:os";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";
import { gemma3, gemma3Config } from "../arch/gemma3.ts";
import { MuonGpu } from "../backend/muon-gpu.ts";
import { trainLMGpuResident } from "../backend/train-gpu.ts";
import { type Budget, type BudgetShape, memoryBudget } from "../train/memory-budget.ts";
import {
  attention,
  crossEntropy,
  linear,
  mulberry32,
  randn,
  rmsNorm,
  Tensor,
} from "../model/autograd.ts";
import { type KernelTime, requireGPU, type WebGPUBackend } from "../backend/webgpu.ts";

const SUITES = ["attention", "gemm", "ce", "norm", "all", "shapes"] as const;

/** One cell of `--suite shapes`: a gemma3 training shape at one context and batch. */
export interface ShapeCell {
  id: string;
  label: string;
  hidden: number;
  layers: number;
  headDim: number;
  vocab: number;
  seqLen: number;
  batch: number;
}

/**
 * The app's recipe sizes (app/src/shared/recipes.ts, SIZE_PRESETS), the 95M one at long
 * context, and one larger. Tiny's vocab is the raw-text default in pretrain.ts (VOCAB).
 */
export const SHAPE_CELLS: ShapeCell[] = [
  {
    id: "tiny",
    label: "Tiny (the app's quick test)",
    hidden: 128,
    layers: 2,
    headDim: 32,
    vocab: 16384,
    seqLen: 128,
    batch: 2,
  },
  {
    id: "small-95m",
    label: "95M, the Minueza-3 shape",
    hidden: 640,
    layers: 12,
    headDim: 64,
    vocab: 32768,
    seqLen: 2048,
    batch: 8,
  },
  {
    id: "small-95m-8k",
    label: "95M at 8192 context",
    hidden: 640,
    layers: 12,
    headDim: 64,
    vocab: 32768,
    seqLen: 8192,
    batch: 1,
  },
  {
    id: "large-411m",
    label: "411M (hidden 1024, 24 layers)",
    hidden: 1024,
    layers: 24,
    headDim: 64,
    vocab: 32768,
    seqLen: 2048,
    batch: 8,
  },
];

/** Flags that describe a custom cell; giving any of them adds one. */
const CUSTOM_FLAGS = ["hidden", "layers", "head-dim", "vocab", "seq-len", "batch"];

/** The cells `--suite shapes` runs: `--shapes` picks presets, and any shape flag adds "custom". */
export function shapeCells(v: Values): ShapeCell[] {
  const ids = v.str("shapes").split(",").map((x) => x.trim()).filter(Boolean);
  const known = new Set(SHAPE_CELLS.map((c) => c.id));
  const unknown = ids.filter((id) => id !== "all" && !known.has(id));
  if (unknown.length) {
    throw new UsageError(
      `--shapes: unknown ${unknown.join(", ")}; one of all, ${[...known].join(", ")}`,
    );
  }
  const cells = ids.includes("all")
    ? [...SHAPE_CELLS]
    : SHAPE_CELLS.filter((c) => ids.includes(c.id));
  if (CUSTOM_FLAGS.some((f) => v.given(f))) {
    cells.push({
      id: "custom",
      label: "Custom (the shape flags given)",
      hidden: v.num("hidden"),
      layers: v.num("layers"),
      headDim: v.num("head-dim"),
      vocab: v.num("vocab"),
      seqLen: v.num("seq-len"),
      batch: v.num("batch"),
    });
  }
  return cells;
}

/**
 * Measure a cell only when its batch-1 estimate fits the adapter and stays under this
 * share of free memory. A chosen margin, not a measured one: the estimate scales one
 * measured shape linearly, and a measurement that runs out of memory can stall the
 * whole machine instead of failing.
 */
export const MEASURE_SHARE = 0.5;

/** Why a cell is not measured, or null to measure it. */
export function skipReason(estimate: Budget, freeBytes: number): string | null {
  if (estimate.verdict === "does not fit" && estimate.binding?.limitName !== "memory") {
    return `${estimate.binding!.name} is over ${estimate.binding!.limitName}`;
  }
  if (estimate.totalBytes > MEASURE_SHARE * freeBytes) {
    return `its batch-1 estimate, ${gib(estimate.totalBytes)} GiB, is over half the ` +
      `${gib(freeBytes)} GiB free`;
  }
  return null;
}

const gib = (n: number) => (n / 2 ** 30).toFixed(1);

/** Training steps per measured cell; the first one compiles pipelines and is not timed. */
const SHAPE_STEPS = 3;

function randTensor(shape: number[], rng: () => number, scale = 0.5): Tensor {
  const t = Tensor.zeros(shape, true);
  for (let i = 0; i < t.data.length; i++) t.data[i] = randn(rng) * scale;
  return t;
}

interface Case {
  name: string;
  detail: string;
  /** Build the graph and return the loss-like scalar/tensor to backward from. */
  run: (gpu: WebGPUBackend) => Tensor;
  /**
   * Every external tensor the pass touches, whose gradients it must produce.
   * Kept alive, zeroed before each pass, and, since #99, the declaration the
   * readback assertion in `once` checks against: an external touched by `run`
   * but missing here fails that check as surely as a frozen one does.
   */
  inputs: Tensor[];
  backward: boolean;
}

/**
 * One timed pass: forward (+ backward), then a readback that is also the fence.
 *
 * `sync([])` passes no reads, so the only thing it can stage is the gradients of
 * the touched externals, and it stages those because `randTensor` builds every
 * case's inputs with `requiresGrad`. That is what the wall number means (it
 * includes the gradient readback, per this file's header) and, since #87, also
 * the only reason the pass is fenced at all: a `sync()` with nothing to stage
 * submits and returns without awaiting the GPU.
 *
 * So the assertion below checks the readback against what `Case.inputs`
 * declares, byte for byte, which covers both. A case with frozen inputs, or one
 * calling `keepGradOnDevice` the way the resident training loop does, stages
 * nothing: the wall number stops including the readback AND stops waiting for
 * the GPU tail, and still prints a plausible time. A case that freezes only SOME
 * of its inputs keeps the fence and loses part of the readback, which a `> 0`
 * check would wave through.
 */
async function once(gpu: WebGPUBackend, c: Case, wantBytes: number) {
  for (const t of c.inputs) t.zeroGrad();
  const out = c.run(gpu);
  if (c.backward) {
    out.grad.fill(1 / out.grad.length);
    gpu.seedGradFromHost(out);
    out._backward();
  }
  await gpu.sync([]);
  // Byte-exact, not `> 0`. The field sums every touched external, so one live
  // input keeps it non-zero while a frozen sibling's readback goes missing
  // unnoticed, and that partial shape is the LIKELIER mistake: the natural
  // additions here are LoRA-shaped or inference-shaped, where some tensor is
  // frozen. `> 0` would keep the fence and let the column lie.
  if (gpu.lastSyncReadbackBytes !== wantBytes) {
    throw new Error(
      `bench: case "${c.name}" read back ${gpu.lastSyncReadbackBytes} of ${wantBytes} expected ` +
        `gradient bytes, so its timing is not the full gradient readback the wall column ` +
        `claims. Fewer means an input is frozen or kept on device, and at 0 the pass does not ` +
        `wait for the GPU either; more means \`run\` touched an external that \`inputs\` does not ` +
        `list, which also missed its zeroGrad. Fix the case, or change what the wall number is ` +
        `documented to mean.`,
    );
  }
}

function fmt(ms: number): string {
  return ms >= 100 ? ms.toFixed(0) : ms >= 10 ? ms.toFixed(1) : ms.toFixed(2);
}

function table(rows: string[][]) {
  const w = rows[0].map((_, i) => Math.max(...rows.map((r) => r[i].length)));
  for (const r of rows) {
    console.log(r.map((c, i) => (i === 0 ? c.padEnd(w[i]) : c.padStart(w[i]))).join("  "));
  }
}

function median(xs: number[]): number {
  const a = xs.slice().sort((x, y) => x - y);
  const h = a.length >> 1;
  return a.length % 2 ? a[h] : (a[h - 1] + a[h]) / 2;
}

/**
 * Time one case, reporting the MINIMUM over `iters` runs alongside the median.
 *
 * A shared laptop GPU has no quiet floor: background compositing, another
 * process's memory traffic and thermal drift all add time and none of them
 * subtract it, so the mean of a run drifts by 2-3x between invocations while
 * the minimum stays put. The minimum is the closest thing to the kernel's own
 * cost; the median beside it shows how noisy the machine was while measuring.
 * Compare minima across variants and treat a change smaller than the min/median
 * spread as unmeasured.
 */
async function timeCase(
  gpu: WebGPUBackend,
  c: Case,
  iters: number,
  warmup: number,
): Promise<{ wallMs: number; wallMedianMs: number; kernels: KernelTime[] }> {
  // Computed here rather than inside `once`, so the measured window is exactly
  // what it was. Deduped because `touchedExternals` is a set, and `t.size * 4`
  // is what sync() stages per live external.
  const wantBytes = [...new Set(c.inputs)].reduce((a, t) => a + t.size * 4, 0);
  for (let i = 0; i < warmup; i++) await once(gpu, c, wantBytes);

  const walls: number[] = [];
  for (let i = 0; i < iters; i++) {
    const t0 = performance.now();
    await once(gpu, c, wantBytes);
    walls.push(performance.now() - t0);
  }

  // Per-kernel: profile each iteration on its own so the per-label minimum can
  // be taken too (stopProfile totals would otherwise pool good and bad runs).
  const best = new Map<string, { ms: number; count: number }>();
  if (gpu.timestampSupported) {
    for (let i = 0; i < iters; i++) {
      gpu.startProfile();
      await once(gpu, c, wantBytes);
      const r = gpu.stopProfile();
      if (r.overflow) console.log("  (profile slots overflowed: split is partial)");
      for (const k of r.kernels) {
        const prev = best.get(k.label);
        if (!prev || k.ms < prev.ms) best.set(k.label, { ms: k.ms, count: k.count });
      }
    }
  }
  const kernels = [...best]
    .map(([label, v]) => ({ label, ms: v.ms, count: v.count }))
    .sort((a, b) => b.ms - a.ms);
  return { wallMs: Math.min(...walls), wallMedianMs: median(walls), kernels };
}

function buildCases(v: Values): Case[] {
  const T = v.num("seq-len");
  const hd = v.num("head-dim");
  const hidden = v.num("hidden");
  const window = v.num("window");
  const vocab = v.num("vocab");
  const Hq = Math.floor(hidden / hd);
  const Hkv = Math.max(1, Math.floor(Hq / 2));
  const rng = mulberry32(0x5eed);
  const suite = v.str("suite");
  const want = (s: string) => suite === "all" || suite === s;
  const cases: Case[] = [];

  if (want("attention")) {
    // The two layer flavors gemma3 interleaves: 5 sliding-window to 1 dense.
    for (const [label, w] of [["swa", window], ["dense", 0]] as const) {
      const q = randTensor([T, Hq * hd], rng);
      const k = randTensor([T, Hkv * hd], rng);
      const vv = randTensor([T, Hkv * hd], rng);
      cases.push({
        name: `attention-${label}`,
        detail: `T=${T} Hq=${Hq} Hkv=${Hkv} hd=${hd} W=${w}`,
        inputs: [q, k, vv],
        backward: true,
        run: () => attention(q, k, vv, T, Hq, Hkv, hd, w),
      });
    }
  }

  if (want("gemm")) {
    // The three GEMM shapes of one gemma3 block plus the tied readout, which is
    // the single largest matmul in a step.
    const shapes: [string, number, number][] = [
      ["qkv", (Hq + 2 * Hkv) * hd, hidden],
      ["ffn-up", Math.round((hidden * 4) / 32) * 32, hidden],
      ["readout", vocab, hidden],
    ];
    for (const [label, outDim, inDim] of shapes) {
      const x = randTensor([T, inDim], rng);
      const w = randTensor([outDim, inDim], rng, 1 / Math.sqrt(inDim));
      cases.push({
        name: `gemm-${label}`,
        detail: `[${T},${inDim}] x [${outDim},${inDim}]ᵀ`,
        inputs: [x, w],
        backward: true,
        run: () => linear(x, w),
      });
    }
  }

  if (want("ce")) {
    const logits = randTensor([T, vocab], rng);
    const targets = Array.from({ length: T }, (_, i) => (i * 7919) % vocab);
    cases.push({
      name: "cross-entropy",
      detail: `T=${T} V=${vocab}`,
      inputs: [logits],
      backward: true,
      run: () => crossEntropy(logits, targets),
    });
  }

  if (want("norm")) {
    const x = randTensor([T, hidden], rng);
    const w = randTensor([hidden], rng, 0.1);
    cases.push({
      name: "rmsnorm",
      detail: `[${T},${hidden}]`,
      inputs: [x, w],
      backward: true,
      run: () => rmsNorm(x, w, 1e-6),
    });
  }

  return cases;
}

interface ShapeRow extends ShapeCell {
  params: number;
  verdict: Budget["verdict"];
  binding: Budget["binding"];
  totalBytes: number;
  /** Measured at batch 1; null when the cell was skipped. */
  measured: {
    tokPerSec: number;
    stepMs: number;
    stepMedianMs: number;
    peakBytes: number;
    stateBytes: number;
    activationBytesPerToken: number;
  } | null;
  skipped: string | null;
}

async function measureCell(c: ShapeCell): Promise<NonNullable<ShapeRow["measured"]>> {
  const cfg = gemma3Config(c.vocab, c.hidden, c.layers, Math.max(8192, c.seqLen), c.headDim);
  // A fresh device per cell: residentBytes only grows, so a shared one would report
  // the largest earlier cell's peak.
  const gpu = await requireGPU("bench");
  try {
    const model = gemma3.build(cfg, mulberry32(1));
    const groups = model.paramGroups();
    const optimizer = new MuonGpu(gpu, groups.muon, groups.aux, {
      lr: 0.001,
      momentum: 0.95,
      aux: { lr: 0.0003, weightDecay: 0.0, clip: 1.0 },
    });
    const rng = mulberry32(0x5eed);
    const tokens = Array.from({ length: 2 * c.seqLen + 2 }, () => Math.floor(rng() * c.vocab));
    const times: number[] = [];
    await trainLMGpuResident(model, gpu, {
      tokens,
      seqLen: c.seqLen,
      steps: SHAPE_STEPS,
      batchPerStep: 1,
      optimizer,
      seed: 7,
      logEvery: SHAPE_STEPS,
      onStepTime: (fwdBwd, opt) => times.push(fwdBwd + opt),
    });
    const timed = times.slice(1);
    const stepMs = Math.min(...timed);
    const peak = gpu.residentBytes();
    return {
      tokPerSec: c.seqLen / (stepMs / 1000),
      stepMs,
      stepMedianMs: median(timed),
      peakBytes: peak.total,
      stateBytes: peak.state,
      activationBytesPerToken: peak.pool / c.seqLen,
    };
  } finally {
    gpu.destroy();
  }
}

async function runShapes(v: Values) {
  const cells = shapeCells(v);
  if (cells.length === 0) throw new UsageError("--shapes selected no cells");
  const json = v.bool("json");
  const probe = await requireGPU("bench");
  const device = probe.adapterName;
  // As a run manifest records it, so a dry run given this report can match finished
  // runs on the same adapter without opening one (src/train/preflight.ts).
  const adapter = {
    description: probe.adapterName,
    vendor: probe.caps.vendor,
    architecture: probe.caps.architecture,
  };
  const limits = {
    maxStorageBufferBindingSize: probe.caps.maxStorageBufferBindingSize,
    maxBufferSize: probe.caps.maxBufferSize,
  };
  probe.destroy();
  const memoryBytes = totalmem();
  if (!json) {
    console.log(`device: ${device}`);
    console.log(
      `limits: maxStorageBufferBindingSize ${gib(limits.maxStorageBufferBindingSize)} GiB, ` +
        `maxBufferSize ${gib(limits.maxBufferSize)} GiB; memory ${gib(memoryBytes)} GiB total`,
    );
    console.log(
      `each cell trains ${SHAPE_STEPS} steps at batch 1 and times the fastest after the first\n`,
    );
  }
  const rows: ShapeRow[] = [];
  for (const c of cells) {
    const cfg = gemma3Config(c.vocab, c.hidden, c.layers, Math.max(8192, c.seqLen), c.headDim);
    const shape: BudgetShape = {
      params: gemma3.paramCount(cfg),
      vocab: c.vocab,
      hidden: c.hidden,
      layers: c.layers,
      heads: cfg.nHeads,
      seqLen: c.seqLen,
      batch: c.batch,
    };
    const free = freemem();
    const skipped = skipReason(
      memoryBudget({ ...shape, batch: 1 }, { ...limits, memoryBytes: free }),
      free,
    );
    const measured = skipped ? null : await measureCell(c);
    // The verdict is for the cell's own batch, from the measured batch-1 state and
    // activations when there are any, and against the whole pool.
    const budget = memoryBudget(
      shape,
      { ...limits, memoryBytes },
      measured
        ? {
          stateBytes: measured.stateBytes,
          activationBytesPerToken: measured.activationBytesPerToken,
        }
        : {},
    );
    const row: ShapeRow = {
      ...c,
      params: shape.params,
      verdict: budget.verdict,
      binding: budget.binding,
      totalBytes: budget.totalBytes,
      measured,
      skipped,
    };
    rows.push(row);
    if (!json) console.log(shapeLine(row));
  }
  if (json) {
    console.log(
      JSON.stringify({ device, adapter, limits, memoryBytes, steps: SHAPE_STEPS, rows }, null, 2),
    );
  }
}

/** One text line per cell, in the order the JSON rows hold. */
export function shapeLine(r: ShapeRow): string {
  const rate = r.measured
    ? `${r.measured.tokPerSec.toFixed(0)} tok/s, peak ${gib(r.measured.peakBytes)} GiB at batch 1`
    : `not measured: ${r.skipped}`;
  const why = r.binding
    ? ` (${r.binding.name} ${gib(r.binding.bytes)} GiB against ${r.binding.limitName} ${
      gib(r.binding.limit)
    } GiB)`
    : "";
  return `${r.id}: ${(r.params / 1e6).toFixed(1)}M params, seq ${r.seqLen} x batch ${r.batch}: ` +
    `${rate}; ${r.measured ? "" : "estimated "}${gib(r.totalBytes)} GiB at batch ${r.batch}, ` +
    `${r.verdict}${why}`;
}

async function run(v: Values) {
  if (v.str("suite") === "shapes") return runShapes(v);
  const gpu = await requireGPU("bench");
  const cases = buildCases(v);
  if (cases.length === 0) throw new Error(`--suite ${v.str("suite")} selected no cases`);
  const iters = v.num("iters");
  const warmup = v.num("warmup");
  const json = v.bool("json");
  const results: {
    name: string;
    detail: string;
    wallMs: number;
    wallMedianMs: number;
    kernels: KernelTime[];
  }[] = [];

  gpu.install();
  try {
    if (!json) {
      console.log(`device: ${gpu.adapterName}`);
      console.log(
        `iters: ${iters} (after ${warmup} warmup), forward+backward per iteration; ` +
          `times are the MINIMUM over iterations\n`,
      );
    }
    for (const c of cases) {
      const { wallMs, wallMedianMs, kernels } = await timeCase(gpu, c, iters, warmup);
      results.push({ name: c.name, detail: c.detail, wallMs, wallMedianMs, kernels });
      if (json) continue;
      console.log(`${c.name}  ${c.detail}`);
      console.log(`  wall ${fmt(wallMs)} ms/iter (min)   ${fmt(wallMedianMs)} (median)`);
      if (kernels.length > 0) {
        const total = kernels.reduce((a, k) => a + k.ms, 0);
        table([
          ["  kernel", "ms", "n", "share"],
          ...kernels.map((k) => [
            `  ${k.label}`,
            fmt(k.ms),
            String(k.count),
            `${((100 * k.ms) / total).toFixed(1)}%`,
          ]),
        ]);
      }
      console.log("");
    }
  } finally {
    gpu.destroy();
  }

  if (json) {
    console.log(JSON.stringify({ device: gpu.adapterName, iters, warmup, results }, null, 2));
  } else {
    console.log("total wall (min):");
    table([
      ["  case", "ms/iter"],
      ...results.map((r) => [`  ${r.name}`, fmt(r.wallMs)]),
      ["  SUM", fmt(results.reduce((a, r) => a + r.wallMs, 0))],
    ]);
  }
}

export const benchCommand: Command = {
  name: "bench",
  group: "check the install",
  gpu: true,
  summary: "Time the WebGPU kernels at fixed shapes (attention, GEMM, cross-entropy, norm).",
  details:
    `Forward and backward per iteration, at the published 95M geometry by default, so a kernel
change can be A/B'd instead of argued about. Compare the per-kernel table: it is GPU time
from timestamp queries, which is what a kernel change moves. \`wall\` also carries the
host-side graph build and the gradient readback, so it moves less and later.

Every time reported is the MINIMUM over the iterations. On a shared GPU every source of
interference adds time and none subtracts it, so the floor is the signal and the median
printed beside it says how noisy the machine was. Treat a difference smaller than that
spread as unmeasured, and repeat the whole run a few times before believing a small win.

The numbers are device-specific. Record a baseline on the machine you are changing, on the
same shapes, before and after; comparing across machines says nothing.

\`--suite shapes\` answers a different question: what this machine can train. For each cell
(the app's Tiny and 95M recipes, the 95M shape at 8192 context, a 411M shape, and a custom
cell when a shape flag is given) it trains a few real steps at batch 1 and reports the
measured rate and peak memory. The verdict for the cell's own batch, fits, tight or does not
fit with the buffer or total that binds, comes from the shared memory budget
(src/train/memory-budget.ts) fed those measured numbers and this adapter's limits. A cell
whose estimate is over an adapter limit, or over half the free memory, is not measured; its
verdict is then the estimate's.`,
  examples: [
    "bench",
    "bench --suite attention --seq-len 4096",
    "bench --json",
    "bench --suite shapes",
    "bench --suite shapes --shapes tiny,small-95m --json",
  ],
  flags: [
    {
      name: "suite",
      type: "string",
      default: "all",
      choices: [...SUITES],
      describe: "which kernel family to time",
    },
    { name: "seq-len", type: "number", default: 2048, describe: "context length T" },
    { name: "hidden", type: "number", default: 640, describe: "model width" },
    { name: "head-dim", type: "number", default: 64, describe: "attention head size" },
    {
      name: "window",
      type: "number",
      default: 1024,
      describe: "sliding-window size for the swa attention case (0 = dense)",
    },
    { name: "vocab", type: "number", default: 32768, describe: "vocabulary size (readout, CE)" },
    { name: "iters", type: "number", default: 8, describe: "timed iterations per case" },
    { name: "warmup", type: "number", default: 2, describe: "untimed iterations first" },
    { name: "json", type: "boolean", describe: "machine-readable output" },
    {
      name: "shapes",
      type: "string",
      default: "all",
      describe: `--suite shapes: which cells to train, comma-separated: all, ${
        SHAPE_CELLS.map((c) => c.id).join(", ")
      }`,
    },
    {
      name: "layers",
      type: "number",
      default: 12,
      describe: "--suite shapes: transformer blocks of the custom cell",
    },
    {
      name: "batch",
      type: "number",
      default: 1,
      describe: "--suite shapes: batch of the custom cell's verdict (it is measured at batch 1)",
    },
  ],
  run: run,
};
