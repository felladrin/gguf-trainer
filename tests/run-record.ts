// The run record (#132): every checkpoint carries the schedule it was trained
// with, and a resume gets one pure verdict for cases 1 to 6.
//
// This file needs no GPU: the record is GGUF metadata, the verdict is pure, and
// the CLI early-exit checks stop before requireGPU. A tiny gemma3 export gives
// the checkpoint the CLI reads.
//
// Run:  bun --no-install tests/run-record.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { GGUFWriter, readGGUF, readGGUFFileHeader } from "../src/gguf/gguf.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import {
  continuationFlags,
  continuationWarnings,
  decideRunVerdict,
  formatF32,
  readRunRecord,
  RUN_KEYS,
  type RunRecord,
  useColdOptimizer,
  writeRunRecord,
} from "../src/train/run-record.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok  " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
function eq(got: unknown, want: unknown, msg: string): void {
  check(msg, JSON.stringify(got) === JSON.stringify(want), `got ${JSON.stringify(got)}`);
}

const RECORD: RunRecord = {
  mode: "pretrain",
  step: 2500,
  steps: 5000,
  lr: Math.fround(0.01),
  auxLr: Math.fround(0.003),
  batch: 8,
  seqLen: 2048,
  loraRank: 0,
  data: "corpus.tokens",
  dataBytes: 123456789,
  tokenizer: "a".repeat(64),
};

console.log("=== record write and read ===");
{
  const w = new GGUFWriter();
  writeRunRecord(w, RECORD);
  const read = readRunRecord(readGGUF(w.build()));
  check("a written record reads back as a record", read.kind === "record");
  if (read.kind === "record") {
    const r = read.record;
    check(
      "every field round-trips, lr/aux-lr to f32 precision",
      r.mode === RECORD.mode && r.step === RECORD.step && r.steps === RECORD.steps &&
        Math.fround(r.lr) === RECORD.lr && Math.fround(r.auxLr) === RECORD.auxLr &&
        r.batch === RECORD.batch && r.seqLen === RECORD.seqLen &&
        r.loraRank === RECORD.loraRank && r.data === RECORD.data &&
        r.dataBytes === RECORD.dataBytes && r.tokenizer === RECORD.tokenizer,
      JSON.stringify(r),
    );
  }
  const empty = new GGUFWriter().meta_string("general.architecture", "gemma3");
  check(
    "no gguf_trainer.run.* keys is absent",
    readRunRecord(readGGUF(empty.build())).kind === "absent",
  );
  const partial = new GGUFWriter().meta_string(RUN_KEYS.mode, "pretrain");
  const bad = readRunRecord(readGGUF(partial.build()));
  check(
    "a partial record is invalid and names the missing key",
    bad.kind === "invalid" && bad.message.includes(RUN_KEYS.step),
    bad.kind === "invalid" ? bad.message : bad.kind,
  );
}

console.log("\n=== a real architecture export carries every key ===");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-run-record-"));
try {
  const tok = new BPETokenizer();
  tok.train("the quick brown fox jumps over the lazy dog. ".repeat(200), 300);
  const cfg = gemma3.tinyConfig(tok.vocabSize);
  const model = gemma3.build(cfg, mulberry32(1));
  const recordPath = path.join(dir, "unfinished.gguf");
  fs.writeFileSync(
    recordPath,
    gemma3.exportGGUF(model, tok.export(), cfg, { quant: "f32", run: RECORD }).build(),
  );
  const header = await readGGUFFileHeader(recordPath);
  const runKeys = [...header.metadata.keys()].filter((k) => k.startsWith("gguf_trainer.run."));
  check(
    "the checkpoint has all eleven gguf_trainer.run.* keys",
    runKeys.length === 11 && Object.values(RUN_KEYS).every((k) => header.metadata.has(k)),
    `${runKeys.length}: ${runKeys.join(", ")}`,
  );
  const read = readRunRecord(header);
  check(
    "the exported file's record matches the run",
    read.kind === "record" && read.record.step === RECORD.step &&
      read.record.steps === RECORD.steps && read.record.data === RECORD.data &&
      read.record.dataBytes === RECORD.dataBytes,
  );

  console.log("\n=== case 1: absent record ===");
  {
    const v = decideRunVerdict({
      file: "old.gguf",
      record: null,
      startStepGiven: false,
      startStep: 0,
      steps: 100,
      lr: 0.01,
      auxLr: 0.003,
    });
    check("case 1 is a new run with the predates line", v.kind === "new");
    eq(
      v.kind === "new" ? v.lines : [],
      ["Run record: old.gguf predates the run record, so the schedule cannot be checked"],
      "case 1 line is exact",
    );
  }

  console.log("\n=== case 2: explicit --start-step > 0 is a continuation ===");
  const continuation = decideRunVerdict({
    file: "unfinished.gguf",
    record: RECORD,
    startStepGiven: true,
    startStep: 2500,
    steps: 5000,
    lr: 0.01,
    auxLr: 0.003,
  });
  check("matching flags continue the run", continuation.kind === "continue");
  {
    const base = {
      file: "unfinished.gguf",
      record: RECORD,
      startStepGiven: true,
      startStep: 2500,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
    };
    const cases: [string, Parameters<typeof decideRunVerdict>[0], string][] = [
      ["steps", { ...base, steps: 6000 }, "steps: given 6000 vs checkpoint 5000"],
      ["start-step", { ...base, startStep: 2400 }, "start-step: given 2400 vs checkpoint 2500"],
      ["lr", { ...base, lr: 0.02 }, "lr: given 0.02 vs checkpoint 0.01"],
      ["aux-lr", { ...base, auxLr: 0.004 }, "aux-lr: given 0.004 vs checkpoint 0.003"],
    ];
    for (const [what, input, want] of cases) {
      const v = decideRunVerdict(input);
      check(
        `a different ${what} is refused before compute, naming flag and both values`,
        v.kind === "refuse" && v.message.startsWith("--resume schedule mismatch (") &&
          v.message.includes(want),
        v.kind === "refuse" ? v.message : v.kind,
      );
    }
  }

  console.log("\n=== case 3: unfinished run without --start-step ===");
  {
    const v = decideRunVerdict({
      file: "unfinished.gguf",
      record: RECORD,
      startStepGiven: false,
      startStep: 0,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
    });
    check("case 3 is refused", v.kind === "refuse");
    const msg = v.kind === "refuse" ? v.message : "";
    check(
      "the message prints the exact continuation flags",
      msg.includes(continuationFlags(RECORD)) &&
        msg.includes("--steps 5000 --start-step 2500 --lr 0.01 --aux-lr 0.003"),
      msg,
    );
    check(
      "the message says --start-step 0 starts a new schedule from these weights",
      msg.includes("--start-step 0") &&
        msg.includes("start a new schedule from these weights"),
      msg,
    );
    check("and it is one line", !msg.includes("\n"));
  }

  console.log("\n=== case 4: --start-step 0 or a finished run starts a new run ===");
  {
    const finished: RunRecord = { ...RECORD, step: 5000 };
    const v = decideRunVerdict({
      file: "finished.gguf",
      record: finished,
      startStepGiven: false,
      startStep: 0,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
    });
    check("a finished run without --start-step is a new run", v.kind === "new");
    check(
      "and prints the recorded schedule in one line",
      v.kind === "new" && v.lines.length === 1 && v.lines[0].includes("steps 5000") &&
        v.lines[0].includes("lr 0.01") && v.lines[0].includes("aux-lr 0.003"),
      v.kind === "new" ? v.lines.join(" | ") : "",
    );
    const explicit = decideRunVerdict({
      file: "unfinished.gguf",
      record: RECORD,
      startStepGiven: true,
      startStep: 0,
      steps: 8000,
      lr: 0.02,
      auxLr: 0.004,
    });
    check(
      "explicit --start-step 0 is a new schedule even with new flags",
      explicit.kind === "new" && explicit.record === RECORD &&
        explicit.lines.some((l) => l.includes("steps 5000")),
      explicit.kind === "new" ? explicit.lines.join(" | ") : explicit.kind,
    );
  }

  console.log("\n=== case 5: continuation differences warn, never error ===");
  {
    const current = {
      batch: RECORD.batch,
      seqLen: RECORD.seqLen,
      loraRank: RECORD.loraRank,
      data: RECORD.data,
      dataBytes: RECORD.dataBytes,
      tokenizer: RECORD.tokenizer,
    };
    eq(continuationWarnings(RECORD, current), [], "an exact continuation has no warnings");
    const warnings = continuationWarnings(RECORD, {
      batch: 4,
      seqLen: 1024,
      loraRank: 4,
      data: "other.tokens",
      dataBytes: 999,
      tokenizer: "b".repeat(64),
    });
    const fields = [
      "--batch",
      "--seq-len",
      "--lora-rank",
      "--data differs",
      "--data size",
      "tokenizer",
    ];
    eq(warnings.length, 6, "one warning line per differing field");
    for (const field of fields) {
      const line = warnings.find((l) => l.includes(field));
      check(
        `${field}: warned with both values and continuing anyway`,
        !!line && line.includes("given") && line.includes("checkpoint") &&
          line.includes("continuing anyway"),
        line ?? "missing",
      );
    }
  }

  console.log("\n=== case 6: cold optimizer default and explicit override ===");
  check(
    "a finetune continuation loads its sidecar by default",
    !useColdOptimizer("finetune", continuation, null),
  );
  check(
    "a finetune new run (case 1/4) keeps the cold default",
    useColdOptimizer("finetune", { kind: "new", record: RECORD, lines: [] }, null),
  );
  check(
    "--cold-optimizer forces cold even on a continuation",
    useColdOptimizer("finetune", continuation, true),
  );
  check(
    "--no-cold-optimizer forces warm even on a new run",
    !useColdOptimizer("finetune", { kind: "new", record: null, lines: [] }, false),
  );
  check(
    "pretrain continuation keeps the warm default",
    !useColdOptimizer("pretrain", continuation, null),
  );

  console.log("\n=== f32 printing keeps flags copy-pasteable ===");
  for (const v of [0.01, 0.003, 0.001, 0.02, 1e-5, 0.0001234]) {
    const s = formatF32(Math.fround(v));
    check(
      `${v} prints as ${s}`,
      Math.fround(Number(s)) === Math.fround(v),
      `round-tripped to ${Math.fround(Number(s))}`,
    );
  }
  eq(formatF32(Math.fround(0.01)), "0.01", "lr 0.01 prints as 0.01");
  eq(formatF32(Math.fround(0.003)), "0.003", "aux-lr 0.003 prints as 0.003");

  console.log("\n=== CLI refuses before asking for a GPU adapter ===");
  function cli(...args: string[]) {
    const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
    return Bun.spawnSync(
      [process.execPath, "--no-install", path.join(root, "cli.ts"), ...args],
      { cwd: dir },
    );
  }
  {
    const cases: [string, string[], string][] = [
      [
        "steps",
        ["--steps", "6000", "--start-step", "2500"],
        "--resume schedule mismatch (steps: given 6000 vs checkpoint 5000)",
      ],
      [
        "start-step",
        ["--steps", "5000", "--start-step", "2400"],
        "start-step: given 2400 vs checkpoint 2500",
      ],
      [
        "lr",
        ["--steps", "5000", "--start-step", "2500", "--lr", "0.02"],
        "lr: given 0.02 vs checkpoint 0.01",
      ],
      [
        "aux-lr",
        ["--steps", "5000", "--start-step", "2500", "--aux-lr", "0.004"],
        "aux-lr: given 0.004 vs checkpoint 0.003",
      ],
    ];
    for (const [what, flags, want] of cases) {
      const r = cli(
        "pretrain",
        "--data",
        "data.tokens",
        "--out",
        "out.gguf",
        "--resume",
        recordPath,
        ...flags,
      );
      const err = r.stderr.toString();
      const out = r.stdout.toString();
      check(
        `CLI refuses a different ${what} with exit 1 before the adapter`,
        r.exitCode === 1 && err.includes(want) && !out.includes("Device:"),
        `code=${r.exitCode} ${err.trim()}`,
      );
    }
    const r = cli(
      "pretrain",
      "--data",
      "data.tokens",
      "--out",
      "out.gguf",
      "--resume",
      recordPath,
      "--steps",
      "5000",
    );
    const err = r.stderr.toString();
    const out = r.stdout.toString();
    check(
      "CLI refuses case 3 with exit 1 and prints the continuation flags",
      r.exitCode === 1 && err.includes(continuationFlags(RECORD)) &&
        err.includes("--start-step 0") && !out.includes("Device:"),
      `code=${r.exitCode} ${err.trim()}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== run-record checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} run-record failures`);
