// `bench --suite shapes`: which cells it runs, when it refuses to measure one, and a
// real measured pass on the tiny cell through the CLI.
//
// The measured pass needs a GPU: without an adapter it prints SKIP, and
// GGUF_TRAINER_REQUIRE_GPU=1 makes that a FAIL.
//
// Run:  bun --no-install tests/bench-shapes.ts
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { parseReport, rowCells } from "../app/src/shared/machine-report.ts";
import { parse } from "../src/cli/args.ts";
import {
  benchCommand,
  MEASURE_SHARE,
  SHAPE_CELLS,
  shapeCells,
  skipReason,
} from "../src/commands/bench.ts";
import { type Budget, memoryBudget } from "../src/train/memory-budget.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function cli(...args: string[]) {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
}
const cells = (...argv: string[]) =>
  shapeCells(parse(benchCommand, ["--suite", "shapes", ...argv]));

console.log("=== which cells ===");
const all = cells();
check(
  "by default: the recipe sizes, 95M at long context, and one larger",
  all.map((c) => c.id).join(",") === "tiny,small-95m,small-95m-8k,large-411m",
  all.map((c) => c.id).join(","),
);
const small = SHAPE_CELLS.find((c) => c.id === "small-95m")!;
check(
  "the 95M cell is the app's Small recipe: hidden 640, 12 layers, seq 2048, batch 8",
  small.hidden === 640 && small.layers === 12 && small.seqLen === 2048 && small.batch === 8,
);
check("--shapes picks cells", cells("--shapes", "tiny").map((c) => c.id).join(",") === "tiny");
const custom = cells("--shapes", "tiny", "--hidden", "256", "--layers", "4");
check(
  "a shape flag adds a custom cell with the flag values and the defaults",
  custom.length === 2 && custom[1].id === "custom" && custom[1].hidden === 256 &&
    custom[1].layers === 4 && custom[1].headDim === 64 && custom[1].batch === 1,
  JSON.stringify(custom[1]),
);
let unknown = "";
try {
  cells("--shapes", "tiny,huge");
} catch (e) {
  unknown = (e as Error).message;
}
check("an unknown cell is a usage error naming it", unknown.includes("unknown huge"), unknown);

console.log("=== when a cell is not measured ===");
const budget = (over: Partial<Budget>): Budget => ({
  ...memoryBudget({
    params: 1e6,
    vocab: 1000,
    hidden: 64,
    layers: 2,
    heads: 2,
    seqLen: 128,
    batch: 1,
  }, { maxStorageBufferBindingSize: 2 ** 30, maxBufferSize: 2 ** 30, memoryBytes: 2 ** 40 }),
  ...over,
});
check("a small estimate is measured", skipReason(budget({}), 2 ** 40) === null);
const buffer = skipReason(
  budget({
    verdict: "does not fit",
    binding: { name: "logits [8192, 151936]", bytes: 5e9, limit: 4e9, limitName: "maxBufferSize" },
  }),
  2 ** 40,
);
check(
  "a buffer over the adapter's limit is never measured, and named",
  buffer === "logits [8192, 151936] is over maxBufferSize",
  String(buffer),
);
const free = 100 * 2 ** 30;
const near = skipReason(budget({ totalBytes: MEASURE_SHARE * free + 1 }), free);
check(
  "an estimate over half the free memory is not measured",
  near !== null && near.includes("over half the 100.0 GiB free"),
  String(near),
);
check(
  "an estimate just under it is",
  skipReason(budget({ totalBytes: MEASURE_SHARE * free }), free) === null,
);

console.log("=== through the CLI ===");
const bad = cli("bench", "--suite", "shapes", "--shapes", "huge");
check(
  "an unknown cell exits 1 before any GPU work",
  bad.code === 1 && bad.err.includes("unknown huge") && !bad.out.includes("device:"),
  `code ${bad.code}: ${bad.err.trim().split("\n").at(-1)}`,
);
const r = cli("bench", "--suite", "shapes", "--shapes", "tiny", "--json");
if (/no GPU adapter found/.test(r.err)) {
  if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
    throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
  }
  console.log("  SKIP the measured tiny cell: no GPU adapter found");
} else {
  check(
    "the tiny cell exits 0",
    r.code === 0,
    `code ${r.code}: ${r.err.trim().split("\n").at(-1)}`,
  );
  const report = JSON.parse(r.out);
  const row = report.rows?.[0];
  check(
    "the report carries the adapter's limits and the memory pool",
    report.limits.maxStorageBufferBindingSize > 0 && report.limits.maxBufferSize > 0 &&
      report.memoryBytes > 0,
  );
  check(
    "the tiny cell is measured: a positive rate and peak",
    report.rows.length === 1 && row.id === "tiny" && row.measured?.tokPerSec > 0 &&
      row.measured.peakBytes > 0 && row.skipped === null,
    JSON.stringify(row?.measured),
  );
  check(
    "its rate is its tokens over its fastest step",
    Math.abs(row.measured.tokPerSec - row.seqLen / (row.measured.stepMs / 1000)) < 1e-6,
  );
  // The verdict is the shared budget run on the measured numbers, so it is what
  // a preflight with the same numbers reports.
  const again = memoryBudget(
    {
      params: row.params,
      vocab: row.vocab,
      hidden: row.hidden,
      layers: row.layers,
      heads: row.hidden / row.headDim,
      seqLen: row.seqLen,
      batch: row.batch,
    },
    { ...report.limits, memoryBytes: report.memoryBytes },
    {
      stateBytes: row.measured.stateBytes,
      activationBytesPerToken: row.measured.activationBytesPerToken,
    },
  );
  check(
    "the verdict and total are the shared budget's for the measured numbers",
    again.verdict === row.verdict && again.totalBytes === row.totalBytes &&
      JSON.stringify(again.binding) === JSON.stringify(row.binding),
    `${row.verdict} ${row.totalBytes}`,
  );
  // The app's home page reads this exact output.
  let appRate = "";
  try {
    appRate = rowCells(parseReport(r.out).rows[0]).rate;
  } catch (e) {
    appRate = (e as Error).message;
  }
  check("the app reads the report", /^\d+ tok\/s$/.test(appRate), appRate);
}

if (failures > 0) throw new Error(`${failures} bench shapes checks failed`);
console.log("bench-shapes: all checks passed");
