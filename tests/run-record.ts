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
import { tokenizerFingerprint } from "../src/data/tokens.ts";
import { writeOptStateFile } from "../src/backend/muon-gpu.ts";
import {
  checkOptStatePair,
  continuationFlags,
  continuationWarnings,
  decideRunVerdict,
  formatF32,
  readRunRecord,
  RUN_KEYS,
  runFinished,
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
  holdout: 0,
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
  {
    const w = new GGUFWriter();
    writeRunRecord(w, { ...RECORD, holdout: 1.5 });
    const r = readRunRecord(readGGUF(w.build()));
    check(
      "a --holdout split round-trips as its percent",
      r.kind === "record" && r.record.holdout === 1.5,
      JSON.stringify(r),
    );
  }
  {
    // A record written before the holdout key existed: every other key, no split.
    const w = new GGUFWriter();
    writeRunRecord(w, RECORD);
    const meta = readGGUF(w.build()).metadata;
    meta.delete(RUN_KEYS.holdout);
    const r = readRunRecord({ metadata: meta });
    check(
      "a record without the holdout key reads as no split",
      r.kind === "record" && r.record.holdout === 0,
      JSON.stringify(r),
    );
    meta.set(RUN_KEYS.holdout, "one");
    const bad = readRunRecord({ metadata: meta });
    check(
      "a non-numeric holdout is invalid and names its key",
      bad.kind === "invalid" && bad.message.includes(RUN_KEYS.holdout),
      bad.kind === "invalid" ? bad.message : bad.kind,
    );
  }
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
    "the checkpoint has all twelve gguf_trainer.run.* keys",
    runKeys.length === 12 && Object.values(RUN_KEYS).every((k) => header.metadata.has(k)),
    `${runKeys.length}: ${runKeys.join(", ")}`,
  );
  const read = readRunRecord(header);
  check(
    "the exported file's record matches the run",
    read.kind === "record" && read.record.step === RECORD.step &&
      read.record.steps === RECORD.steps && read.record.data === RECORD.data &&
      read.record.dataBytes === RECORD.dataBytes,
  );

  const finetuneRecordPath = path.join(dir, "finetune.gguf");
  fs.writeFileSync(
    finetuneRecordPath,
    gemma3.exportGGUF(model, tok.export(), cfg, {
      quant: "f32",
      run: { ...RECORD, mode: "finetune" },
    }).build(),
  );
  fs.writeFileSync(`${recordPath}.optstate`, new Uint8Array([1, 2, 3]));
  fs.writeFileSync(`${finetuneRecordPath}.optstate`, new Uint8Array([4, 5, 6]));

  const otherData = { ...tok.export(), merges: [...tok.merges].reverse() };
  const otherTokenizer = BPETokenizer.fromData(otherData);
  const tokenizerHash = await tokenizerFingerprint(tok.export());
  const otherHash = await tokenizerFingerprint(otherData);
  check(
    "the tokenizer regression has the same vocab size but different merges",
    otherTokenizer.vocabSize === tok.vocabSize && otherHash !== tokenizerHash,
  );
  const currentTokens = path.join(dir, "current.tokens");
  fs.writeFileSync(currentTokens, new Uint16Array(1024).fill(1));
  fs.writeFileSync(path.join(dir, "current.tokenizer.json"), JSON.stringify(otherData));
  const tokenizerRecord: RunRecord = {
    ...RECORD,
    // Step 1 of 3 leaves step 2 to continue: a checkpoint after the last step would
    // be refused as finished before the tokenizer is compared.
    step: 1,
    steps: 3,
    batch: 2,
    seqLen: 4,
    data: "current.tokens",
    dataBytes: fs.statSync(currentTokens).size,
    tokenizer: tokenizerHash,
  };
  const tokenizerRecordPath = path.join(dir, "tokenizer.gguf");
  fs.writeFileSync(
    tokenizerRecordPath,
    gemma3.exportGGUF(model, tok.export(), cfg, { quant: "f32", run: tokenizerRecord }).build(),
  );

  // Issue #133: a GGUF at step 20 beside a sidecar from step 10, and the same
  // GGUF beside a sidecar written before the step stamp.
  const pairRecord: RunRecord = { ...RECORD, step: 20, steps: 40 };
  const pairPath = path.join(dir, "pair.gguf");
  const opt1PairPath = path.join(dir, "opt1-pair.gguf");
  for (const p of [pairPath, opt1PairPath]) {
    fs.writeFileSync(
      p,
      gemma3.exportGGUF(model, tok.export(), cfg, { quant: "f32", run: pairRecord }).build(),
    );
  }
  const tinyState = {
    muonMomentum: [new Float32Array(3)],
    adamM: [new Float32Array(2)],
    adamV: [new Float32Array(2)],
    adamT: 11,
  };
  await writeOptStateFile(`${pairPath}.optstate`, { ...tinyState, step: 10 });
  // OPT1: magic, adamT, then the lengths and data, with no step.
  const opt1 = new DataView(new ArrayBuffer(4 * (2 + 2 * 3 + 7))); // header + 3+2+2 f32
  [0x4f505431, 11, 1, 3, 1, 2, 1, 2].forEach((w, i) => opt1.setUint32(i * 4, w, true));
  fs.writeFileSync(`${opt1PairPath}.optstate`, new Uint8Array(opt1.buffer));
  // #249: a downloaded model, as fetch-model gives Minueza-3-95M-Base: no run
  // record in the GGUF, and a sidecar from before the step stamp.
  const downloadedPath = path.join(dir, "downloaded.gguf");
  fs.writeFileSync(
    downloadedPath,
    gemma3.exportGGUF(model, tok.export(), cfg, { quant: "f32" }).build(),
  );
  fs.writeFileSync(`${downloadedPath}.optstate`, new Uint8Array(opt1.buffer));

  console.log("\n=== case 1: absent record ===");
  {
    const v = decideRunVerdict({
      file: "old.gguf",
      mode: "pretrain",
      record: null,
      startStepGiven: false,
      startStep: 0,
      steps: 100,
      lr: 0.01,
      auxLr: 0.003,
    });
    check("case 1 is a new run with the no-record line", v.kind === "new");
    eq(
      v.kind === "new" ? v.lines : [],
      [
        "Run record: old.gguf has none, as expected for a downloaded model or an older file, " +
        "so this run starts a new schedule",
      ],
      "case 1 line is exact",
    );
    // #249: with a positive --start-step the run does not start a new schedule,
    // so the line must not say it does.
    const fromStep = decideRunVerdict({
      file: "old.gguf",
      mode: "pretrain",
      record: null,
      startStepGiven: true,
      startStep: 500,
      steps: 1000,
      lr: 0.01,
      auxLr: 0.003,
    });
    eq(
      fromStep.kind === "new" ? fromStep.lines : [],
      [
        "Run record: old.gguf has none, as expected for a downloaded model or an older file, " +
        "so this run continues from --start-step 500 without checking the schedule",
      ],
      "case 1 with --start-step 500 says it continues from that step",
    );
  }

  console.log("\n=== case 2: explicit --start-step > 0 is a continuation ===");
  const continuation = decideRunVerdict({
    file: "unfinished.gguf",
    mode: "pretrain",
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
      mode: "pretrain" as const,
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

  console.log("\n=== the --holdout split is part of a continuation ===");
  {
    const split = { ...RECORD, holdout: 1 };
    const base = {
      file: "split.gguf",
      mode: "pretrain" as const,
      record: split,
      startStepGiven: true,
      startStep: 2500,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
    };
    for (const given of [0, 5]) {
      const v = decideRunVerdict({ ...base, holdout: given });
      check(
        `a continuation with --holdout ${given} against a recorded 1 is refused`,
        v.kind === "refuse" && v.message.startsWith("--resume schedule mismatch (") &&
          v.message.includes(`holdout: given ${given} vs checkpoint 1`),
        v.kind === "refuse" ? v.message : v.kind,
      );
    }
    check(
      "the same --holdout continues",
      decideRunVerdict({ ...base, holdout: 1 }).kind === "continue",
    );
    check(
      "a .tokens input, which cannot be split, is not compared",
      decideRunVerdict({ ...base, holdout: undefined }).kind === "continue",
    );
    check(
      "--start-step 0 starts a new run on any split",
      decideRunVerdict({ ...base, startStep: 0, holdout: 0 }).kind === "new",
    );
    check(
      "the continuation flags carry a recorded split",
      continuationFlags(split).endsWith("--holdout 1") &&
        !continuationFlags(RECORD).includes("--holdout"),
      continuationFlags(split),
    );
  }

  console.log("\n=== recorded mode is part of the verdict ===");
  for (
    const [checkpointMode, currentMode] of [
      ["pretrain", "finetune"],
      ["finetune", "pretrain"],
    ] as const
  ) {
    const v = decideRunVerdict({
      file: "mode.gguf",
      mode: currentMode,
      record: { ...RECORD, mode: checkpointMode },
      startStepGiven: true,
      startStep: 2500,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
    });
    check(
      `${checkpointMode} checkpoint cannot continue as ${currentMode}`,
      v.kind === "refuse" && v.message.includes("--resume mode mismatch") &&
        v.message.includes(checkpointMode) && v.message.includes(currentMode),
      v.kind === "refuse" ? v.message : v.kind,
    );
  }
  const newFinetune = decideRunVerdict({
    file: "mode.gguf",
    mode: "finetune",
    record: RECORD,
    startStepGiven: true,
    startStep: 0,
    steps: 5000,
    lr: 0.01,
    auxLr: 0.003,
  });
  check(
    "explicit --start-step 0 still allows a new finetune with a clear mode line",
    newFinetune.kind === "new" && newFinetune.lines.some((l) => l.includes("new finetune run")),
    newFinetune.kind === "new" ? newFinetune.lines.join(" | ") : newFinetune.kind,
  );

  console.log("\n=== case 3: unfinished run without --start-step ===");
  {
    const v = decideRunVerdict({
      file: "unfinished.gguf",
      mode: "pretrain",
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
      mode: "pretrain",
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
      mode: "pretrain",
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

    // A checkpoint written after the last step (step 4999 of 5000) holds every step,
    // as the final export (step 5000) does: nothing is left to continue.
    const lastCkpt: RunRecord = { ...RECORD, step: 4999 };
    const last = {
      file: "unfinished.gguf",
      mode: "pretrain" as const,
      record: lastCkpt,
      startStepGiven: true,
      startStep: 4999,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
    };
    check(
      "a checkpoint after the last step is finished, as the final export is",
      runFinished(lastCkpt) && runFinished(finished) && !runFinished({ ...RECORD, step: 4998 }),
    );
    const lastNew = decideRunVerdict({ ...last, startStepGiven: false, startStep: 0 });
    check(
      "so without --start-step it starts a new run, not a refusal naming its step",
      lastNew.kind === "new",
      lastNew.kind === "refuse" ? lastNew.message : lastNew.kind,
    );
    const lastCont = decideRunVerdict(last);
    check(
      "and --start-step 4999 is refused, pointing at --start-step 0",
      lastCont.kind === "refuse" &&
        lastCont.message ===
          "--resume unfinished.gguf holds all 5000 steps of its schedule, so there is nothing " +
            "to continue. Pass --start-step 0 to start a new schedule from these weights.",
      lastCont.kind === "refuse" ? lastCont.message : lastCont.kind,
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
    };
    eq(continuationWarnings(RECORD, current), [], "an exact continuation has no warnings");
    const warnings = continuationWarnings(RECORD, {
      batch: 4,
      seqLen: 1024,
      loraRank: 4,
      data: "other.tokens",
      dataBytes: 999,
    });
    const fields = [
      "--batch",
      "--seq-len",
      "--lora-rank",
      "--data differs",
      "--data size",
    ];
    eq(warnings.length, 5, "one warning line per differing field; tokenizer is refused separately");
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
  const finetuneRecord: RunRecord = { ...RECORD, mode: "finetune" };
  const finetuneContinuation = decideRunVerdict({
    file: "finetune.gguf",
    mode: "finetune",
    record: finetuneRecord,
    startStepGiven: true,
    startStep: 2500,
    steps: 5000,
    lr: 0.01,
    auxLr: 0.003,
  });
  check("a matching finetune record continues", finetuneContinuation.kind === "continue");
  check(
    "a finetune continuation loads its sidecar by default",
    !useColdOptimizer("finetune", finetuneContinuation, null),
  );
  check(
    "a finetune new run (case 1/4) keeps the cold default",
    useColdOptimizer("finetune", { kind: "new", record: finetuneRecord, lines: [] }, null),
  );
  check(
    "a mode-changing new pretrain is cold",
    useColdOptimizer("pretrain", { kind: "new", record: finetuneRecord, lines: [] }, null),
  );
  check(
    "a mode-changing new finetune is cold even with a warm override",
    useColdOptimizer("finetune", { kind: "new", record: RECORD, lines: [] }, false),
  );
  check(
    "--cold-optimizer forces cold even on a continuation",
    useColdOptimizer("finetune", finetuneContinuation, true),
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

  console.log("\n=== the sidecar's step must match the checkpoint's ===");
  eq(checkOptStatePair("m.gguf", 20, 20), { kind: "match" }, "a matching pair loads");
  eq(
    checkOptStatePair("m.gguf", 5000, 4500),
    {
      kind: "refuse",
      message: "m.gguf.optstate is from step 4500 and m.gguf is from step 5000: " +
        "restore the matching pair, or pass --cold-optimizer to continue with fresh momentum",
    },
    "a pair from different steps is refused with the issue's message",
  );
  eq(
    checkOptStatePair("m.gguf", 20, undefined),
    {
      kind: "unchecked",
      line: "Optimizer state: m.gguf.optstate has no step stamp, as expected for a downloaded " +
        "model or an older file, so this run uses it without matching it to the checkpoint",
    },
    "an OPT1 sidecar cannot be checked, and says so",
  );
  eq(
    checkOptStatePair("m.gguf", undefined, 20),
    {
      kind: "unchecked",
      line: "Optimizer state: m.gguf has no step stamp, as expected for a downloaded model or " +
        "an older file, so this run uses m.gguf.optstate without matching the two",
    },
    "a GGUF without a run record cannot be checked, and says so",
  );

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

    const modeCases = [
      {
        command: "finetune",
        resume: recordPath,
        checkpointMode: "pretrain",
        currentMode: "finetune",
        extra: ["--mask", "missing.mask", "--template", "missing.template.txt"],
      },
      {
        command: "pretrain",
        resume: finetuneRecordPath,
        checkpointMode: "finetune",
        currentMode: "pretrain",
        extra: [],
      },
    ] as const;
    for (const c of modeCases) {
      const r = cli(
        c.command,
        "--data",
        "missing.tokens",
        "--out",
        "mode-out.gguf",
        "--resume",
        c.resume,
        "--steps",
        "5000",
        "--start-step",
        "2500",
        ...c.extra,
      );
      const modeErr = r.stderr.toString();
      const modeOut = r.stdout.toString();
      check(
        `CLI refuses ${c.checkpointMode} checkpoint resumed as ${c.currentMode} before the adapter`,
        r.exitCode === 1 && modeErr.includes("--resume mode mismatch") &&
          modeErr.includes(c.checkpointMode) && modeErr.includes(c.currentMode) &&
          !modeOut.includes("Device:") && !modeOut.includes("Resumed optimizer state") &&
          !modeErr.includes("Resumed optimizer state"),
        `code=${r.exitCode} ${modeErr.trim()}`,
      );
    }

    // A file with no record (an older checkpoint) cannot be read as finished, so the
    // range check refuses --start-step at its last step: nothing is left to train.
    const noRecordPath = path.join(dir, "no-record.gguf");
    fs.writeFileSync(
      noRecordPath,
      gemma3.exportGGUF(model, tok.export(), cfg, { quant: "f32" }).build(),
    );
    const lastStep = cli(
      "pretrain",
      "--data",
      "missing.tokens",
      "--out",
      "last-out.gguf",
      "--resume",
      noRecordPath,
      "--steps",
      "8",
      "--start-step",
      "7",
    );
    check(
      "CLI refuses --start-step at the last step of a file with no record, before the adapter",
      lastStep.exitCode === 1 &&
        lastStep.stderr.toString().includes(
          "--start-step 7 leaves no step to train: the checkpoint after step 7 holds all 8 steps " +
            "of its schedule. Pass --start-step 0",
        ) && !lastStep.stdout.toString().includes("Device:"),
      `code=${lastStep.exitCode} ${lastStep.stderr.toString().trim()}`,
    );

    const warmOverride = cli(
      "finetune",
      "--data",
      "missing.tokens",
      "--out",
      "mode-out.gguf",
      "--resume",
      recordPath,
      "--steps",
      "5000",
      "--start-step",
      "0",
      "--no-cold-optimizer",
      "--mask",
      "missing.mask",
      "--template",
      "missing.template.txt",
    );
    check(
      "CLI refuses a warm override on a mode-changing new run before the adapter",
      warmOverride.exitCode === 1 &&
        warmOverride.stderr.toString().includes("--no-cold-optimizer cannot import") &&
        !warmOverride.stdout.toString().includes("Device:"),
      `code=${warmOverride.exitCode} ${warmOverride.stderr.toString().trim()}`,
    );

    const tokenizerResult = cli(
      "pretrain",
      "--data",
      "current.tokens",
      "--out",
      "tokenizer-out.gguf",
      "--resume",
      tokenizerRecordPath,
      "--hidden",
      "8",
      "--layers",
      "2",
      "--head-dim",
      "4",
      "--heads",
      "2",
      "--kv-heads",
      "1",
      "--ffn-dim",
      "16",
      "--window",
      "4",
      "--swa-pattern",
      "2",
      "--max-seq",
      "16",
      "--seq-len",
      "4",
      "--batch",
      "2",
      "--steps",
      "3",
      "--start-step",
      "1",
    );
    const tokenizerErr = tokenizerResult.stderr.toString();
    const tokenizerOut = tokenizerResult.stdout.toString();
    check(
      "CLI refuses a same-vocab different-merges tokenizer before the adapter",
      tokenizerResult.exitCode === 1 && tokenizerErr.includes("--resume tokenizer mismatch") &&
        !tokenizerOut.includes("Device:") && !tokenizerOut.includes("continuing anyway"),
      `code=${tokenizerResult.exitCode} ${tokenizerErr.trim()}`,
    );

    const splitPath = path.join(dir, "split.gguf");
    fs.writeFileSync(
      splitPath,
      gemma3.exportGGUF(model, tok.export(), cfg, {
        quant: "f32",
        run: { ...RECORD, holdout: 1 },
      }).build(),
    );
    const splitResult = cli(
      "pretrain",
      "--data",
      "raw.txt",
      "--out",
      "out.gguf",
      "--resume",
      splitPath,
      "--steps",
      "5000",
      "--start-step",
      "2500",
    );
    const splitErr = splitResult.stderr.toString();
    check(
      "CLI refuses a continuation on a different --holdout before touching the corpus",
      splitResult.exitCode === 1 && splitErr.includes("holdout: given 0 vs checkpoint 1") &&
        !fs.existsSync(path.join(dir, "raw.tokens")) &&
        !splitResult.stdout.toString().includes("Device:"),
      `code=${splitResult.exitCode} ${splitErr.trim()}`,
    );

    const pairArgs = (resume: string, ...extra: string[]) =>
      cli(
        "pretrain",
        "--data",
        "missing.tokens",
        "--out",
        "pair-out.gguf",
        "--resume",
        resume,
        "--steps",
        "40",
        "--start-step",
        "20",
        ...extra,
      );
    const mismatched = pairArgs(pairPath);
    const mismatchErr = mismatched.stderr.toString();
    check(
      "CLI refuses a GGUF at step 20 beside a sidecar from step 10, before the adapter",
      mismatched.exitCode === 1 &&
        mismatchErr.includes(
          `${pairPath}.optstate is from step 10 and ${pairPath} is from step 20: ` +
            "restore the matching pair, or pass --cold-optimizer",
        ) && !mismatched.stdout.toString().includes("Device:"),
      `code=${mismatched.exitCode} ${mismatchErr.trim()}`,
    );
    // Both go on to read --data, which is missing: the point is that the pair
    // check let them through.
    const cold = pairArgs(pairPath, "--cold-optimizer");
    check(
      "--cold-optimizer skips the pair check",
      !cold.stderr.toString().includes("is from step") &&
        cold.stderr.toString().includes("missing.tokens"),
      `code=${cold.exitCode} ${cold.stderr.toString().trim()}`,
    );
    const old = pairArgs(opt1PairPath);
    check(
      "an OPT1 sidecar prints the no-stamp line and goes on",
      old.stdout.toString().includes(
        `Optimizer state: ${opt1PairPath}.optstate has no step stamp`,
      ) && !old.stderr.toString().includes("is from step") &&
        old.stderr.toString().includes("missing.tokens"),
      `code=${old.exitCode} ${old.stdout.toString().trim()} | ${old.stderr.toString().trim()}`,
    );
    // #249: the quick start's pretrain on a downloaded model prints both lines,
    // each saying it is expected and what the run does instead, then goes on.
    const downloaded = cli(
      "pretrain",
      "--data",
      "missing.tokens",
      "--out",
      "downloaded-out.gguf",
      "--resume",
      downloadedPath,
      "--steps",
      "40",
    );
    const downloadedOut = downloaded.stdout.toString();
    check(
      "a downloaded model prints both expected lines and goes on to the data",
      downloadedOut.includes(
        `Run record: ${downloadedPath} has none, as expected for a downloaded model or an ` +
          "older file, so this run starts a new schedule\n",
      ) &&
        downloadedOut.includes(
          `Optimizer state: ${downloadedPath}.optstate has no step stamp, as expected for a ` +
            "downloaded model or an older file, so this run uses it without matching it to the " +
            "checkpoint\n",
        ) && downloaded.stderr.toString().includes("missing.tokens"),
      `code=${downloaded.exitCode} ${downloadedOut.trim()} | ${downloaded.stderr.toString().trim()}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== run-record checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} run-record failures`);
