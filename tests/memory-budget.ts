// The shared memory budget against the numbers agents.md and docs/design.md publish:
// the measured 95M peak, invariant 7's buffer sizes and the limits they meet.
//
// Run:  bun --no-install tests/memory-budget.ts
import { gemma3, gemma3Config } from "../src/arch/gemma3.ts";
import {
  activationBytesPerToken,
  type BudgetShape,
  largestBuffers,
  memoryBudget,
} from "../src/train/memory-budget.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const MiB = 1024 * 1024;
const GiB = 1024 * MiB;
const roomy = { maxStorageBufferBindingSize: 4 * GiB - 4, maxBufferSize: 4 * GiB - 4 };
const lots = 1e15;

console.log("=== the 95M shape against its measured peak (agents.md, 'Hardware reality') ===");
const cfg95 = gemma3Config(32768, 640, 12, 8192, 64);
const m95: BudgetShape = {
  params: gemma3.paramCount(cfg95),
  vocab: 32768,
  hidden: 640,
  layers: 12,
  heads: cfg95.nHeads,
  seqLen: 2048,
  batch: 8,
};
const b95 = memoryBudget(m95, { ...roomy, memoryBytes: lots });
// The literal, not the constant: docs/design.md, "Training-state footprint", is what the module must agree with.
check("state is 20 bytes per parameter", b95.stateBytes === m95.params * 20);
check(
  "batch 8 x seq 2048 lands within 5% of the measured 39.3 GB",
  Math.abs(b95.totalBytes - 39.3e9) / 39.3e9 < 0.05,
  `${(b95.totalBytes / 1e9).toFixed(1)} GB`,
);
check(
  "activations scale with width x depth (docs/design.md, 'Training-state footprint')",
  activationBytesPerToken(1280, 12) === 2 * activationBytesPerToken(640, 12) &&
    activationBytesPerToken(640, 24) === 2 * activationBytesPerToken(640, 12),
);
const reclaimed = memoryBudget({ ...m95, reclaim: true }, { ...roomy, memoryBytes: lots });
check(
  "--reclaim keeps one micro-batch of activations in flight",
  reclaimed.activationBytes * 8 === b95.activationBytes,
);
const measured = memoryBudget(m95, { ...roomy, memoryBytes: lots }, {
  stateBytes: 1e9,
  activationBytesPerToken: 1e6,
});
check(
  "measured numbers replace the estimates",
  measured.totalBytes === 1e9 + 1e6 * 2048 * 8,
  String(measured.totalBytes),
);

console.log("=== invariant 7's buffers (agents.md, 'Invariants', item 7) ===");
const at = (seqLen: number, vocab = 32768): BudgetShape => ({ ...m95, seqLen, vocab, batch: 1 });
const logits8192 = largestBuffers(at(8192)).find((b) => b.name.startsWith("logits"))!;
check("vocab 32768 at 8192 needs 1 GiB of logits", logits8192.bytes === GiB);
const twoGiB = { maxStorageBufferBindingSize: 2 * GiB, maxBufferSize: 2 * GiB, memoryBytes: lots };
check("1 GiB fits an adapter that grants 2 GiB", memoryBudget(at(8192), twoGiB).verdict === "fits");
const webgpuDefault = { maxStorageBufferBindingSize: 128 * MiB, maxBufferSize: 256 * MiB };
const at1024 = memoryBudget(at(1024), { ...webgpuDefault, memoryBytes: lots });
const at2048 = memoryBudget(at(2048), { ...webgpuDefault, memoryBytes: lots });
check("the 128 MiB WebGPU default still fits 1024", at1024.verdict === "fits", at1024.verdict);
check(
  "and stops at 2048, naming the logits and the binding limit",
  at2048.verdict === "does not fit" && at2048.binding?.name === "logits [2048, 32768]" &&
    at2048.binding.limitName === "maxStorageBufferBindingSize",
  JSON.stringify(at2048.binding),
);

const qwen = (hidden: number, lossChunk?: number): BudgetShape => ({
  params: 293e6,
  vocab: 151936,
  hidden,
  layers: 28,
  heads: 16,
  seqLen: 4096,
  batch: 1,
  lossChunk,
});
const dense = memoryBudget(qwen(544), twoGiB);
check(
  "qwen3 at vocab 151936 and seq 4096: 2374 MiB of logits over a 2048 MiB limit",
  dense.verdict === "does not fit" && dense.binding?.name.startsWith("logits [4096, 151936]") ===
      true &&
    Math.round(dense.binding.bytes / MiB) === 2374,
  JSON.stringify(dense.binding),
);
const chunked = memoryBudget(qwen(544, 8192), twoGiB);
const readout = chunked.buffers.find((b) => b.name.startsWith("readout"))!;
check(
  "--loss-chunk 8192 trains it, and the readout weight is next at 315 MiB",
  chunked.verdict === "fits" && Math.round(readout.bytes / MiB) === 315 &&
    chunked.buffers[0] === readout,
  `${chunked.verdict}, ${(readout.bytes / MiB).toFixed(1)} MiB`,
);
const wide = memoryBudget(qwen(4096, 8192), twoGiB);
check(
  "at hidden 4096 the readout weight is over the limit again, with the flag on",
  wide.verdict === "does not fit" && wide.binding?.name === "readout weight [151936, 4096]" &&
    Math.round(wide.binding.bytes / MiB) === 2374,
  JSON.stringify(wide.binding),
);
const dawn = { maxStorageBufferBindingSize: 4294967292, maxBufferSize: 4294967292 };
check(
  "Dawn's 4 GiB minus 4 grants the same 2374 MiB buffer",
  memoryBudget(qwen(544), { ...dawn, memoryBytes: lots }).verdict === "fits",
);
check(
  "attention scores are counted below T 2048 and not from it (agents.md, 'Invariants', item 7)",
  largestBuffers(at(1024)).some((b) => b.name.startsWith("attention")) &&
    !largestBuffers(at(2048)).some((b) => b.name.startsWith("attention")),
);

console.log("=== the memory pool ===");
const total = b95.totalBytes;
const fits = memoryBudget(m95, { ...roomy, memoryBytes: total / 0.5 });
const tight = memoryBudget(m95, { ...roomy, memoryBytes: total / 0.9 });
const over = memoryBudget(m95, { ...roomy, memoryBytes: total * 0.9 });
check("half the pool fits", fits.verdict === "fits" && fits.binding === null);
check(
  "90% of the pool is tight, naming the resident total",
  tight.verdict === "tight" && tight.binding?.name === "resident total" &&
    tight.binding.limitName === "memory",
  tight.verdict,
);
check("over the pool does not fit", over.verdict === "does not fit", over.verdict);
const both = memoryBudget(at(2048), { ...webgpuDefault, memoryBytes: 1 });
check(
  "a buffer over its limit is named before the pool",
  both.binding?.name === "logits [2048, 32768]",
  JSON.stringify(both.binding),
);

if (failures > 0) throw new Error(`${failures} memory budget checks failed`);
console.log("memory-budget: all checks passed");
