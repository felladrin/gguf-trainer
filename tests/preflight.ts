// `pretrain --dry-run` (src/train/preflight.ts): each check that would stop a run later,
// run before any training, one script-readable line each.
//
// The pure checks run anywhere. The CLI part asks the adapter for its limits: without one
// it prints SKIP, and GGUF_TRAINER_REQUIRE_GPU=1 makes that a FAIL. Its last case runs a
// real `bench --suite shapes` cell and checks the dry run reports the same verdict, total
// and rate for that shape.
//
// Run:  bun --no-install tests/preflight.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { stampTokenFile, tokenBytes, writeTokenFile } from "../src/data/tokens.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { type BudgetShape, memoryBudget } from "../src/train/memory-budget.ts";
import {
  checkpointCount,
  checkpointPairBytes,
  diskCheck,
  findBenchRow,
  formatBytes,
  formatCheck,
  formatDuration,
  memoryChecks,
} from "../src/train/preflight.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

console.log("=== the checks, without a GPU ===");
check(
  "a line is `preflight <name>: <STATUS> <detail>`, and a FAIL carries its fix",
  formatCheck({ name: "disk", status: "FAIL", detail: "d", fix: "f" }) ===
      "preflight disk: FAIL d; fix: f" &&
    formatCheck({ name: "plan", status: "INFO", detail: "p" }) === "preflight plan: INFO p",
);
const GiB = 2 ** 30;
const limits = { maxStorageBufferBindingSize: 4 * GiB - 4, maxBufferSize: 4 * GiB - 4 };
const lifted = { maxStorageBufferBindingSize: Infinity, maxBufferSize: Infinity };
const shape: BudgetShape = {
  params: 100e6,
  vocab: 32768,
  hidden: 640,
  layers: 12,
  heads: 10,
  seqLen: 2048,
  batch: 8,
};
const lines = (s: BudgetShape, memoryBytes: number, uncounted: string[] = []) =>
  memoryChecks(
    memoryBudget(s, { ...limits, memoryBytes }),
    memoryBudget(s, { ...lifted, memoryBytes }),
    { measured: false, uncounted },
  );
const [bufOk, memOk] = lines(shape, 1e15);
check(
  "a shape that fits passes both, naming the largest buffer",
  bufOk.status === "PASS" && bufOk.detail.includes("logits [2048, 32768]") &&
    memOk.status === "PASS" && memOk.detail.includes("estimate"),
  `${bufOk.detail} | ${memOk.detail}`,
);
const [bufOver, memOver] = lines({ ...shape, seqLen: 65536 }, 1e15);
check(
  "logits over the binding limit fail, naming the buffer and --loss-chunk as the fix",
  bufOver.status === "FAIL" && bufOver.detail.startsWith("logits [65536, 32768] needs 8.0 GiB") &&
    bufOver.detail.includes("maxStorageBufferBindingSize") &&
    /--loss-chunk/.test(bufOver.fix ?? "") &&
    memOver.name === "memory",
  formatCheck(bufOver),
);
const [readout] = lines(
  { ...shape, vocab: 151936, hidden: 8192, seqLen: 256, lossChunk: 8192 },
  1e15,
);
check(
  "a readout weight over the limit says --loss-chunk does not help",
  readout.status === "FAIL" && readout.detail.startsWith("readout weight") &&
    /does not shrink the readout/.test(readout.fix ?? ""),
  formatCheck(readout),
);
const total = memoryBudget(shape, { ...lifted, memoryBytes: 1e15 }).totalBytes;
const [, over] = lines(shape, total / 2);
check(
  "a total over memory fails with the flags that lower it",
  over.status === "FAIL" && /--reclaim/.test(over.fix ?? ""),
  formatCheck(over),
);
const [, recompute] = lines(shape, total / 2, ["--recompute"]);
check(
  "with --recompute on, the same total only warns: the budget does not count it",
  recompute.status === "WARN" && recompute.detail.includes("--recompute is not counted"),
  formatCheck(recompute),
);
const [, tight] = lines(shape, total / 0.9);
check("90% of memory warns and continues", tight.status === "WARN", formatCheck(tight));

check(
  "an f32 checkpoint pair is 12 bytes per parameter",
  checkpointPairBytes(10, "f32", false) === 120,
);
check("an f16 LoRA checkpoint has no sidecar", checkpointPairBytes(10, "f16", true) === 20);
check(
  "checkpoints fall on multiples of the cadence after the start step",
  checkpointCount(0, 100, 5) === 20 && checkpointCount(50, 100, 30) === 2,
);
const disk = (freeBytes: number) =>
  diskCheck({ dir: "/d", freeBytes, pairBytes: 100, keptBytes: 50 });
check(
  "disk needs two pairs (the old one stays until the rename) plus kept copies",
  disk(250).status === "PASS" && disk(249).status === "FAIL",
  formatCheck(disk(249)),
);
check(
  "durations read in days, hours or minutes",
  formatDuration(90) === "2m" && formatDuration(3 * 3600 + 60) === "3h 1m" &&
    formatDuration(86400 * 2 + 3600) === "2d 1h",
);
const row = {
  hidden: 64,
  layers: 2,
  headDim: 32,
  vocab: 289,
  seqLen: 16,
  params: 1000,
  measured: { tokPerSec: 100, stateBytes: 1, activationBytesPerToken: 1 },
};
const key = { hidden: 64, layers: 2, headDim: 32, vocab: 289, seqLen: 16, params: 1000 };
check(
  "a report row is used only for exactly this shape, and only when measured",
  findBenchRow({ rows: [row] }, key) === row &&
    findBenchRow({ rows: [row] }, { ...key, params: 1001 }) === null &&
    findBenchRow({ rows: [{ ...row, measured: null }] }, key) === null,
);
let threw = "";
try {
  findBenchRow({ device: "x" }, key);
} catch (e) {
  threw = (e as Error).message;
}
check("a file that is not a shapes report is refused", threw.includes("no rows"), threw);

console.log("=== pretrain --dry-run ===");
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function cli(...args: string[]) {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
}
const pf = (out: string, name: string) =>
  out.split("\n").find((l) => l.startsWith(`preflight ${name}: `)) ?? "";

const lone = cli(
  "pretrain",
  "--data",
  "x.tokens",
  "--out",
  "x.gguf",
  "--steps",
  "1",
  "--bench-report",
  "r.json",
);
check(
  "--bench-report without --dry-run is refused before any GPU work",
  lone.code === 1 && lone.err.includes("--bench-report does nothing without --dry-run"),
  lone.err.trim().split("\n").at(-1),
);

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-preflight-"));
try {
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const tok = new BPETokenizer();
  tok.train(text, 300);
  const tokens = path.join(dir, "c.tokens");
  fs.writeFileSync(path.join(dir, "c.tokenizer.json"), JSON.stringify(tok.export()));
  const bytes = tokenBytes(tok.vocabSize);
  const ids = tok.encode(text);
  await writeTokenFile(tokens, ids, bytes);
  await stampTokenFile(tokens, tok.export(), tok.vocabSize, bytes);
  const out = path.join(dir, "m.gguf");
  const shapeFlags = ["--hidden", "64", "--layers", "2", "--head-dim", "32", "--seq-len", "16"];
  const dry = (...extra: string[]) =>
    cli("pretrain", "--dry-run", "--steps", "10", "--batch", "2", ...shapeFlags, ...extra);

  // A window reads --seq-len inputs and, one token later, their targets: 17 tokens at
  // --seq-len 16. Each file gets its own sibling tokenizer, as a run requires.
  const tokenFile = async (name: string, n: number) => {
    const p = path.join(dir, `${name}.tokens`);
    fs.writeFileSync(path.join(dir, `${name}.tokenizer.json`), JSON.stringify(tok.export()));
    await writeTokenFile(p, ids.slice(0, n), bytes);
    await stampTokenFile(p, tok.export(), tok.vocabSize, bytes);
    return p;
  };
  const t16 = await tokenFile("t16", 16);
  const t17 = await tokenFile("t17", 17);
  const short16 = "16 tokens, fewer than the 17 one training window needs at --seq-len 16";
  const run = (...extra: string[]) =>
    cli("pretrain", "--steps", "1", "--batch", "1", ...shapeFlags, ...extra);
  const refused = run("--data", t16, "--out", path.join(dir, "r16.gguf"));
  check(
    "a run on fewer tokens than one window is refused before the GPU, naming both counts",
    refused.code === 1 &&
      refused.err.includes(
        `${t16}: ${short16}; pass --seq-len 15 or less, or a larger corpus`,
      ) && !refused.out.includes("Device:"),
    `${refused.code}: ${refused.err.trim().split("\n").at(-1)}`,
  );
  const tinyRun = path.join(dir, "tiny-run.txt");
  fs.writeFileSync(tinyRun, "the quick fox\n");
  const rawRefused = run("--data", tinyRun, "--out", path.join(dir, "rt.gguf"));
  check(
    "a .txt run tokenizes, then refuses the same way with the real count",
    rawRefused.code === 1 &&
      /tiny-run\.tokens: \d+ tokens, fewer than the 17 one training window needs at --seq-len 16; /
        .test(rawRefused.err) &&
      !rawRefused.out.includes("Device:"),
    `${rawRefused.code}: ${rawRefused.err.trim().split("\n").at(-1)}`,
  );

  const ok = dry("--data", tokens, "--out", out);
  if (/no GPU adapter found/.test(ok.out + ok.err)) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("  SKIP pretrain --dry-run: no GPU adapter found");
  } else {
    check(
      "a run that fits exits 0",
      ok.code === 0,
      `code ${ok.code}: ${ok.err.trim().split("\n").at(-1)}`,
    );
    check(
      "data: the token count, and every id under the vocab",
      pf(ok.out, "data").startsWith(`preflight data: PASS ${tokens}: ${ids.length} tokens`),
      pf(ok.out, "data"),
    );
    check(
      "the plan: 10 steps x 2 x 16 tokens, epochs, and no ETA without a measured rate",
      pf(ok.out, "plan") ===
        `preflight plan: INFO 10 steps x 2 x 16 = 320 tokens, ${(320 / ids.length).toFixed(2)} ` +
          `epochs of ${ids.length}; no ETA: no measured rate (pass --bench-report with ` +
          "`bench --suite shapes --json` output)",
      pf(ok.out, "plan"),
    );
    check(
      "buffers, memory and disk each print one line",
      ["buffers", "memory", "disk"].every((n) => pf(ok.out, n).includes(": PASS ")),
    );
    check(
      "nothing is trained or written, the run lock included",
      !fs.existsSync(out) && !fs.existsSync(`${out}.lock`) && !/\bstep \d/.test(ok.out),
    );

    // --json: the check lines move to stderr, and stdout carries one preflight object.
    const asJson = (r: ReturnType<typeof cli>) => {
      try {
        const lines = r.out.trim().split("\n");
        return lines.length === 1 ? JSON.parse(lines[0]) : null;
      } catch {
        return null;
      }
    };
    const okJson = dry("--data", tokens, "--out", out, "--json");
    const okDoc = asJson(okJson);
    check(
      "--json: one preflight line on stdout with every check, the text on stderr",
      okJson.code === 0 && okDoc?.type === "preflight" && okDoc.ok === true &&
        okDoc.checks.map((c: { name: string }) => c.name).join() ===
          "data,buffers,memory,disk,plan" &&
        pf(okJson.err, "plan") !== "",
      JSON.stringify([okJson.code, okJson.out.slice(0, 120)]),
    );

    const big = dry("--data", tokens, "--out", out, "--seq-len", "4194304", "--max-seq", "4194304");
    check(
      "logits over the adapter's limit fail before any GPU work, naming the buffer; exit 1",
      big.code === 1 &&
        pf(big.out, "buffers").startsWith(
          `preflight buffers: FAIL logits [4194304, ${tok.vocabSize}]`,
        ) &&
        big.err.includes("preflight: ") && big.err.includes("checks failed"),
      `${big.code} ${pf(big.out, "buffers")}`,
    );
    check(
      "and the other checks still print",
      pf(big.out, "disk") !== "" && pf(big.out, "plan") !== "",
    );
    const bigJson = asJson(
      dry("--data", tokens, "--out", out, "--seq-len", "4194304", "--max-seq", "4194304", "--json"),
    );
    check(
      "--json on a failing preflight still writes the object, with ok false and the failed check",
      bigJson?.ok === false &&
        bigJson.checks.some((c: { name: string; status: string }) =>
          c.name === "buffers" && c.status === "FAIL"
        ),
      JSON.stringify(bigJson)?.slice(0, 120),
    );

    const noDir = dry("--data", tokens, "--out", path.join(dir, "missing", "m.gguf"));
    check(
      "an --out directory that does not exist fails the disk check (the first checkpoint would)",
      noDir.code === 1 && pf(noDir.out, "disk").startsWith("preflight disk: FAIL cannot read") &&
        pf(noDir.out, "disk").includes("fix: create the --out directory first"),
      pf(noDir.out, "disk"),
    );

    const base = path.join(dir, "base.gguf");
    const tiny = gemma3.tinyConfig(tok.vocabSize);
    fs.writeFileSync(
      base,
      gemma3.exportGGUF(gemma3.build(tiny, mulberry32(1)), tok.export(), tiny, { quant: "f32" })
        .build(),
    );
    const resumed = dry("--data", tokens, "--out", out, "--resume", base);
    check(
      "a --resume of another shape fails with the resume gate's message",
      resumed.code === 1 &&
        pf(resumed.out, "resume").startsWith("preflight resume: FAIL --resume config mismatch (") &&
        pf(resumed.out, "resume").includes("hidden"),
      pf(resumed.out, "resume"),
    );

    // --grad-rank keeps less state than the estimate counts and writes no sidecar,
    // as LoRA does. A large shape, so the disk figures differ past rounding; a dry
    // run builds no model, so it costs nothing.
    const wide = ["--hidden", "2048", "--layers", "24", "--head-dim", "64"];
    const full = dry(
      "--data",
      tokens,
      "--out",
      out,
      ...wide,
      "--resume",
      base,
      "--start-step",
      "0",
    );
    const projected = dry(
      "--data",
      tokens,
      "--out",
      out,
      ...wide,
      "--resume",
      base,
      "--start-step",
      "0",
      "--grad-rank",
      "4",
    );
    check(
      "--grad-rank: the memory line says the estimate does not count it",
      pf(projected.out, "memory").includes("--grad-rank is not counted") &&
        !pf(full.out, "memory").includes("not counted"),
      pf(projected.out, "memory"),
    );
    const need = (out: string) =>
      Number(/checkpoints need up to ([\d.]+) GiB/.exec(pf(out, "disk"))?.[1]);
    check(
      "--grad-rank: the disk line counts the GGUF without a sidecar, a third of a full pair",
      // Each figure is rounded to 0.1 GiB, so 3x one can miss the other by 0.2.
      Math.abs(need(projected.out) * 3 - need(full.out)) <= 0.2 + 1e-9,
      `${pf(projected.out, "disk")} | ${pf(full.out, "disk")}`,
    );

    // finetune takes the same pass; its mask count check runs on the way in.
    const mask = path.join(dir, "c.mask");
    const fine = (maskIds: number[]) => {
      return writeTokenFile(mask, maskIds, bytes).then(() =>
        cli(
          "finetune",
          "--dry-run",
          "--steps",
          "10",
          ...shapeFlags,
          "--data",
          tokens,
          "--mask",
          mask,
          "--resume",
          base,
          "--out",
          out,
        )
      );
    };
    const short = await fine(new Array(ids.length - 1).fill(1));
    check(
      "finetune: a mask of another length stops it with the failure table's message",
      short.code === 1 &&
        short.err.includes(`has ${ids.length - 1} tokens, corpus has ${ids.length}`),
      short.err.trim().split("\n").at(-1),
    );
    const same = await fine(new Array(ids.length).fill(1));
    check(
      "finetune: a matching mask is named in the data line",
      pf(same.out, "data").includes(`mask ${mask} has the same count`),
      pf(same.out, "data"),
    );

    const raw = path.join(dir, "raw.txt");
    fs.writeFileSync(raw, text);
    const pending = dry("--data", raw, "--out", out);
    check(
      "raw text not yet tokenized warns, exits 0, and writes no tokenizer or tokens",
      pending.code === 0 && pf(pending.out, "data").startsWith("preflight data: WARN ") &&
        !fs.existsSync(path.join(dir, "raw.tokens")) &&
        !fs.existsSync(path.join(dir, "raw.tokenizer.json")),
      `${pending.code} ${pf(pending.out, "data")}`,
    );

    const dry16 = dry("--data", t16, "--out", out);
    check(
      "fewer tokens than one window fail the data check, with the --seq-len that fits",
      dry16.code === 1 &&
        pf(dry16.out, "data") ===
          `preflight data: FAIL ${t16}: ${short16}; fix: pass --seq-len 15 or less, or a larger corpus`,
      pf(dry16.out, "data"),
    );
    const dry17 = dry("--data", t17, "--out", out);
    check(
      "and one window's worth passes",
      dry17.code === 0 &&
        pf(dry17.out, "data").startsWith(`preflight data: PASS ${t17}: 17 tokens`),
      `${dry17.code} ${pf(dry17.out, "data")}`,
    );
    const mask16 = path.join(dir, "t16.mask");
    await writeTokenFile(mask16, new Array(16).fill(1), bytes);
    const fineShort = cli(
      "finetune",
      "--dry-run",
      "--steps",
      "10",
      ...shapeFlags,
      "--data",
      t16,
      "--mask",
      mask16,
      "--resume",
      base,
      "--out",
      out,
    );
    check(
      "finetune: the same data check",
      fineShort.code === 1 &&
        pf(fineShort.out, "data").startsWith(`preflight data: FAIL ${t16}: ${short16}`),
      pf(fineShort.out, "data"),
    );
    // Untokenized, the bound: a byte-level token holds at least one byte, and the part
    // gains one end token, so these 14 bytes hold at most 15 tokens.
    const tinyDry = path.join(dir, "tiny.txt");
    fs.writeFileSync(tinyDry, "the quick fox\n");
    const dryTiny = dry("--data", tinyDry, "--out", out);
    check(
      "a .txt too small for one window fails before it is tokenized, and writes nothing",
      dryTiny.code === 1 &&
        pf(dryTiny.out, "data") ===
          `preflight data: FAIL ${tinyDry} is not tokenized yet, and holds at most 15 tokens, ` +
            "fewer than the 17 one training window needs at --seq-len 16; " +
            "fix: a larger corpus, or a smaller --seq-len" &&
        !fs.existsSync(path.join(dir, "tiny.tokens")) &&
        !fs.existsSync(path.join(dir, "tiny.tokenizer.json")),
      `${dryTiny.code} ${pf(dryTiny.out, "data")}`,
    );
    // The parity probe reads min(16, --seq-len) tokens, so a window's worth trains.
    const t9 = await tokenFile("t9", 9);
    const edge = cli(
      "pretrain",
      "--steps",
      "1",
      "--batch",
      "1",
      "--hidden",
      "64",
      "--layers",
      "2",
      "--head-dim",
      "32",
      "--seq-len",
      "8",
      "--data",
      t9,
      "--out",
      path.join(dir, "edge.gguf"),
    );
    check(
      "9 tokens train at --seq-len 8, one window exactly",
      edge.code === 0 && fs.existsSync(path.join(dir, "edge.gguf")),
      `${edge.code}: ${
        (edge.err + edge.out).trim().split("\n").filter((l) => !l.startsWith("Warning")).at(-1)
      }`,
    );

    // The verdict #150 reports for a shape is the verdict this pass gives it.
    const report = path.join(dir, "shapes.json");
    const bench = cli(
      "bench",
      "--suite",
      "shapes",
      "--shapes",
      "tiny",
      ...shapeFlags,
      "--vocab",
      String(tok.vocabSize),
      "--batch",
      "2",
      "--json",
    );
    fs.writeFileSync(report, bench.out);
    const custom = bench.code === 0
      ? (JSON.parse(bench.out) as {
        rows: {
          id: string;
          verdict: string;
          totalBytes: number;
          measured: { tokPerSec: number } | null;
        }[];
      }).rows.find((r) => r.id === "custom")
      : undefined;
    check("bench measured the custom cell", !!custom?.measured, `code ${bench.code}`);
    const withReport = dry("--data", tokens, "--out", out, "--bench-report", report);
    const status = { fits: "PASS", tight: "WARN", "does not fit": "FAIL" }[custom?.verdict ?? ""];
    check(
      "with the report, memory is the report's total and verdict for this shape",
      pf(withReport.out, "memory").startsWith(
        `preflight memory: ${status} estimated peak ${formatBytes(custom?.totalBytes ?? -1)} ` +
          "(from the bench report's measured",
      ),
      `${custom?.verdict} ${formatBytes(custom?.totalBytes ?? -1)} | ${
        pf(withReport.out, "memory")
      }`,
    );
    check(
      "and the plan has an ETA at the report's rate, labeled an estimate",
      pf(withReport.out, "plan").includes(
        `(estimate, at the bench report's ${custom?.measured?.tokPerSec.toFixed(0)} tok/s`,
      ),
      pf(withReport.out, "plan"),
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} preflight checks failed`);
console.log("preflight: all checks passed");
