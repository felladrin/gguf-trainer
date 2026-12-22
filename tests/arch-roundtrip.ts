// Every registered architecture, through the whole checkpoint path.
// Run:  bun tests/arch-roundtrip.ts
//
// This is the test a new architecture has to pass, and it runs automatically as
// soon as the architecture is in the registry. It checks the four things that
// silently break a checkpoint:
//
//   1. paramCount() equals the model's real parameter count. A wrong count only
//      shows up as a confusing startup log, months later.
//   2. export -> read -> configFromGGUF returns the config that was written, so
//      a resume rebuilds the same shape.
//   3. export -> loadWeights -> forward reproduces the original logits BIT FOR
//      BIT at f32. Any tensor-name typo, transposed matrix or forgotten weight
//      lands here.
//   4. configMatches() rejects a shape, RoPE base, rms-eps or tied embeddings
//      that differ, naming the flag.
//
// Quantized exports get the same treatment with a tolerance, because q8_0 is
// where a wrong block layout hides.

import { mulberry32 } from "../src/model/autograd.ts";
import { ARCHITECTURES } from "../src/model/registry.ts";
import { loadModelFromGGUF } from "../src/export/load-gguf.ts";
import { applyLora, clearLora } from "../src/train/lora.ts";
import { readGGUF } from "../src/gguf/gguf.ts";
import { resumeFlags } from "../src/commands/inspect.ts";
import { readRunRecord, RUN_KEYS, type RunRecord } from "../src/train/run-record.ts";
import { Values } from "../src/cli/args.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import type { ModelConfig } from "../src/model/arch.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  console.log(`  ${cond ? "ok  " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
  if (!cond) failures++;
}

// A real (tiny) tokenizer, so the vocab in the config matches the token list the
// exporter writes. Training it on this file's own prose is enough.
const corpus = "the quick brown fox jumps over the lazy dog. ".repeat(40) +
  "hello world, this is a tiny corpus for a tiny model. ".repeat(40);
const tok = new BPETokenizer();
tok.train(corpus, 300);
const RUN: RunRecord = {
  mode: "pretrain",
  step: 250,
  steps: 1000,
  lr: Math.fround(0.01),
  auxLr: Math.fround(0.003),
  batch: 8,
  seqLen: 1024,
  loraRank: 0,
  data: "corpus.tokens",
  dataBytes: 4096,
  tokenizer: "c".repeat(64),
  holdout: 0,
};

for (const arch of ARCHITECTURES) {
  console.log(`\n${arch.name}`);
  const cfg = arch.tinyConfig(tok.vocabSize);
  const model = arch.build(cfg, mulberry32(7));
  const ids = [1, 5, 2, 9, 5, 3, 8];

  // 1. the advertised parameter count is the real one
  const real = model.params().reduce((n, p) => n + p.size, 0);
  check(
    "paramCount matches the built model",
    arch.paramCount(cfg) === real,
    `declared ${arch.paramCount(cfg)}, built ${real}`,
  );

  // every param has to be in exactly one optimizer group, or it silently never trains
  const groups = model.paramGroups();
  const grouped = new Set([...groups.muon, ...groups.aux]);
  check(
    "every parameter is in exactly one optimizer group",
    // The membership check is the one that matters: counting alone survives an
    // arch that groups a non-parameter and omits a real one, which would never
    // train AND would be staged back to the host on every sync, since
    // keepGradOnDevice only reaches what an optimizer owns.
    model.params().every((p) => grouped.has(p)) &&
      grouped.size === model.params().length &&
      groups.muon.length + groups.aux.length === model.params().length,
    `${groups.muon.length} muon + ${groups.aux.length} aux vs ${model.params().length} params`,
  );

  const before = Float32Array.from(model.forward(ids).data);

  for (const [quant, tol] of [["f32", 0], ["q8_0", 0.05]] as const) {
    const bytes = arch.exportGGUF(model, tok.export(), cfg, { quant, run: RUN }).build();
    const parsed = readGGUF(bytes);
    const rec = readRunRecord(parsed);
    check(
      `${quant}: run record survives export and reload`,
      rec.kind === "record" && Object.values(RUN_KEYS).every((k) => parsed.metadata.has(k)) &&
        rec.record.step === RUN.step && rec.record.steps === RUN.steps &&
        Math.fround(rec.record.lr) === RUN.lr && Math.fround(rec.record.auxLr) === RUN.auxLr &&
        rec.record.data === RUN.data && rec.record.dataBytes === RUN.dataBytes &&
        rec.record.tokenizer === RUN.tokenizer,
      rec.kind === "record" ? `step ${rec.record.step}/${rec.record.steps}` : rec.kind,
    );
    const loaded = loadModelFromGGUF(bytes);

    // 2. the file says which architecture it is, and the registry finds it
    check(`${quant}: reloads as the same architecture`, loaded.arch.name === arch.name);

    // 3. the config survives the round trip (floats only to f32 precision)
    const a = loaded.cfg as unknown as Record<string, unknown>;
    const b = cfg as unknown as Record<string, unknown>;
    const mismatched = Object.keys(b).filter((k) => {
      const x = a[k], y = b[k];
      if (typeof x === "number" && typeof y === "number") {
        return Math.fround(Number(x)) !== Math.fround(y);
      }
      return x !== y;
    });
    check(
      `${quant}: config round-trips`,
      mismatched.length === 0,
      mismatched.length ? `differs: ${mismatched.join(", ")}` : "",
    );

    // 4. the weights land where the forward pass expects them
    const after = loaded.model.forward(ids).data;
    let maxDiff = 0;
    for (let i = 0; i < before.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(before[i] - after[i]));
    }
    const scale = Math.max(...Array.from(before, Math.abs)) || 1;
    check(
      `${quant}: logits survive export and reload`,
      quant === "f32" ? maxDiff === 0 : maxDiff / scale <= tol,
      `maxDiff=${maxDiff.toExponential(2)}`,
    );
  }

  // 5. a shape difference is caught, and the message names the field
  const wider = { ...(cfg as ModelConfig), nLayers: cfg.nLayers + 1 };
  // oxlint-disable-next-line typescript/no-explicit-any
  const mismatch = arch.configMatches(cfg as any, wider as any);
  check(
    "configMatches rejects a different shape",
    typeof mismatch === "string" && mismatch.includes("layers"),
    mismatch ?? "returned null",
  );
  check(
    "configMatches accepts an identical shape",
    // oxlint-disable-next-line typescript/no-explicit-any
    arch.configMatches(cfg as any, cfg as any) === null,
  );

  // 6. the RoPE base, rms-eps and tied embeddings are part of the resume gate:
  //    a checkpoint with different values must be refused and named, not
  //    silently trained at the flag defaults.
  // oxlint-disable-next-line typescript/no-explicit-any
  const C = cfg as Record<string, any>;
  const withRope = { ...C, ropeBase: 12_345.6789 };
  const ropeModel = arch.build(withRope, mulberry32(8));
  const ropeBytes = arch.exportGGUF(ropeModel, tok.export(), withRope, { quant: "f32" }).build();
  const ropeLoaded = loadModelFromGGUF(ropeBytes);
  // oxlint-disable-next-line typescript/no-explicit-any
  const loadedBase = (ropeLoaded.cfg as any).ropeBase;
  check(
    "non-integer rope-base survives export and still matches (f32 rounding)",
    // oxlint-disable-next-line typescript/no-explicit-any
    arch.configMatches(withRope as any, ropeLoaded.cfg as any) === null,
    `flag ${withRope.ropeBase} vs file ${loadedBase}`,
  );
  const wrongRope = { ...C, ropeBase: C.ropeBase * 10 };
  const ropeMismatch = arch.configMatches(C, wrongRope);
  check(
    "configMatches rejects a different rope-base, naming the flag",
    typeof ropeMismatch === "string" && ropeMismatch.includes("rope-base"),
    ropeMismatch ?? "returned null",
  );
  const intMismatch = arch.configMatches(
    { ...C, ropeBase: 1_000_000 },
    { ...C, ropeBase: 1_000_001 },
  );
  check(
    "configMatches rejects an integer rope-base difference of one",
    typeof intMismatch === "string" && intMismatch.includes("rope-base"),
    intMismatch ?? "returned null",
  );
  const ulpMismatch = arch.configMatches(
    { ...C, ropeBase: 1e8 },
    { ...C, ropeBase: 1e8 + 8 },
  );
  check(
    "configMatches still rejects one f32 ulp apart at 1e8",
    typeof ulpMismatch === "string" && ulpMismatch.includes("rope-base"),
    ulpMismatch ?? "returned null",
  );
  const epsMismatch = arch.configMatches(
    { ...C, rmsEps: 1e-5 },
    { ...C, rmsEps: 2e-5 },
  );
  check(
    "configMatches rejects a different rms-eps, naming the flag",
    typeof epsMismatch === "string" && epsMismatch.includes("rms-eps"),
    epsMismatch ?? "returned null",
  );
  // The gate names a flag when it aborts; inspect must print that flag WITH THE
  // CHECKPOINT'S VALUE next to it, or the user cannot satisfy a resume the gate
  // refuses (#35, #36). vocab is the one exception: it comes from the tokenizer,
  // not from a flag.
  const gateLine = resumeFlags(
    readGGUF(arch.exportGGUF(model, tok.export(), cfg, { quant: "f32" }).build()),
  );
  const tokens = gateLine.split(" ");
  const printed = new Set(tokens.filter((p) => p.startsWith("--")));
  for (const [key, val] of Object.entries(C)) {
    if (typeof val !== "number" && typeof val !== "boolean") continue;
    // arch is Architecture<any> from the registry, so no cast is needed here.
    const named = arch.configMatches(C, {
      ...C,
      [key]: typeof val === "boolean" ? !val : val * 2 + 1,
    });
    if (typeof named !== "string") continue;
    const flag = named.split(":")[0];
    if (typeof val === "boolean") {
      // A boolean flag prints only on the side it sets; the default side is
      // satisfied by passing nothing. The message's built side is C in the
      // flag's sense (diffFields' invert), which is exactly the condition for
      // this line to need the flag, so the polarity is read, not assumed.
      const builtSide = named.split(" ")[2];
      check(
        `--${flag} prints exactly when the checkpoint needs it`,
        printed.has(`--${flag}`) === (builtSide === "true"),
        gateLine,
      );
      continue;
    }
    check(
      `inspect prints the checkpoint's value next to --${flag}`,
      flag === "vocab" ||
        Math.fround(Number(tokens[tokens.indexOf(`--${flag}`) + 1])) === Math.fround(val),
      gateLine,
    );
  }

  // The gate is symmetric: it must name the flag whichever side is untied.
  // oxlint-disable-next-line typescript/no-explicit-any
  const untiedCfg = { ...C, tieEmbeddings: !C.tieEmbeddings } as any;
  const tieMismatch = arch.configMatches(C, untiedCfg);
  check(
    "configMatches rejects a different tieEmbeddings, naming the flag",
    typeof tieMismatch === "string" && tieMismatch.includes("untied-embeddings"),
    tieMismatch ?? "returned null",
  );
  const tieMismatchBack = arch.configMatches(untiedCfg, C);
  check(
    "configMatches rejects the same mismatch in the other direction",
    typeof tieMismatchBack === "string" && tieMismatchBack.includes("untied-embeddings"),
    tieMismatchBack ?? "returned null",
  );
  // A checkpoint with its own output head must carry the flag in its resume
  // line; the model has to be built untied for the export to write the head.
  const untiedModel = arch.build(untiedCfg, mulberry32(13));
  // Captured before the export, the way the tied path does it: an export that
  // mutated its source would otherwise be compared against a file written from
  // the same mutation.
  const untiedBefore = Float32Array.from(untiedModel.forward(ids).data);
  // The head must be counted and grouped, or it silently never trains.
  const untiedReal = untiedModel.params().reduce((n, p) => n + p.size, 0);
  check(
    "paramCount includes the untied output head",
    arch.paramCount(untiedCfg) === untiedReal,
    `declared ${arch.paramCount(untiedCfg)}, built ${untiedReal}`,
  );
  const untiedGroups = untiedModel.paramGroups();
  const untiedGrouped = new Set([...untiedGroups.muon, ...untiedGroups.aux]);
  check(
    "the untied output head is in exactly one optimizer group",
    untiedGrouped.size === untiedModel.params().length &&
      untiedGroups.muon.length + untiedGroups.aux.length === untiedModel.params().length,
    `${
      untiedGroups.muon.length + untiedGroups.aux.length
    } grouped of ${untiedModel.params().length} params`,
  );
  const untiedBytes = arch.exportGGUF(untiedModel, tok.export(), untiedCfg, { quant: "f32" })
    .build();
  const untiedLine = resumeFlags(readGGUF(untiedBytes));
  check(
    "inspect prints --untied-embeddings for a checkpoint with its own output head",
    untiedLine.includes("--untied-embeddings"),
    untiedLine,
  );
  // The head must come back: the bit-exact reload check above only runs on the
  // tied config, so this is the one that loads an untied output.weight.
  const untiedReloaded = loadModelFromGGUF(untiedBytes);
  // oxlint-disable-next-line typescript/no-explicit-any
  const untiedTie = (untiedReloaded.cfg as any).tieEmbeddings;
  check(
    "tieEmbeddings: false round-trips through configFromGGUF",
    untiedTie === false,
    JSON.stringify(untiedTie),
  );
  const untiedAfter = untiedReloaded.model.forward(ids).data;
  let headDiff = 0;
  for (let i = 0; i < untiedBefore.length; i++) {
    headDiff = Math.max(headDiff, Math.abs(untiedBefore[i] - untiedAfter[i]));
  }
  check(
    "an untied output head survives export and reload",
    headDiff === 0,
    `maxDiff=${headDiff.toExponential(2)}`,
  );

  // GQA with a fractional group would train something llama.cpp cannot
  // reproduce; the flags refuse it before any compute.
  let gqaMsg = "";
  try {
    arch.configFromFlags(
      {
        vocabSize: C.vocabSize,
        hiddenSize: C.hiddenSize,
        nLayers: C.nLayers,
        maxSeq: C.maxSeq,
        headDim: C.headDim,
      },
      new Values(
        new Map<string, string | number | boolean>([
          ["heads", 8],
          ["kv-heads", 3],
          ["window", 64],
          ["swa-pattern", 6],
          ["rope-base-local", 10000],
        ]),
      ),
    );
  } catch (e) {
    gqaMsg = (e as Error).message;
  }
  check(
    "configFromFlags refuses --kv-heads that does not divide --heads",
    gqaMsg.includes("--kv-heads 3") && gqaMsg.includes("--heads 8"),
    gqaMsg || "did not throw",
  );

  let zeroMsg = "";
  try {
    arch.configFromFlags(
      {
        vocabSize: C.vocabSize,
        hiddenSize: C.hiddenSize,
        nLayers: C.nLayers,
        maxSeq: C.maxSeq,
        headDim: C.headDim,
      },
      new Values(
        new Map<string, string | number | boolean>([
          ["heads", 0],
          ["window", 64],
          ["swa-pattern", 6],
          ["rope-base-local", 10000],
        ]),
      ),
    );
  } catch (e) {
    zeroMsg = (e as Error).message;
  }
  check(
    "configFromFlags refuses --heads 0",
    zeroMsg.includes("--heads 0"),
    zeroMsg || "did not throw",
  );

  // The CLI's default shape (no --heads/--kv-heads) must keep whole GQA groups:
  // the guard may only fire on flags the user actually passed, never on the
  // derived default. 640 hidden gives 10 heads, where the divisor search must
  // step down (floor(10/3)=3 does not divide 10), so a stubbed search fails here.
  for (const hiddenDefault of [512, 640]) {
    const defCfg = arch.configFromFlags(
      {
        vocabSize: C.vocabSize,
        hiddenSize: hiddenDefault,
        nLayers: 2,
        maxSeq: 64,
        headDim: 64,
      },
      new Values(
        new Map<string, string | number | boolean>([
          ["window", 64],
          ["swa-pattern", 6],
          ["rope-base-local", 10000],
        ]),
      ),
    );
    check(
      `the default shape keeps whole GQA groups (hidden ${hiddenDefault})`,
      defCfg.nHeads % defCfg.nKVHeads === 0,
      `heads=${defCfg.nHeads} kv=${defCfg.nKVHeads}`,
    );
  }
  if (arch.name === "gemma3") {
    // A width that headDim*2 does not divide is unbuildable while the head
    // count is derived, and buildable once --heads names it (the 270M shape:
    // 640 hidden, 256 head-dim, 4 heads). headDim 8 keeps the block genuinely
    // wide (3 x 8 = 24 over a width of 12), so the q/o projections are too.
    const wideShape = { vocabSize: 300, hiddenSize: 12, nLayers: 2, maxSeq: 64, headDim: 8 };
    let wideMsg = "";
    try {
      arch.configFromFlags(
        wideShape,
        new Values(
          new Map<string, string | number | boolean>([
            ["window", 64],
            ["swa-pattern", 6],
            ["rope-base-local", 10000],
          ]),
        ),
      );
    } catch (e) {
      wideMsg = (e as Error).message;
    }
    check(
      "a derived head count still refuses an indivisible width, naming --heads",
      wideMsg.includes("--heads"),
      wideMsg || "did not throw",
    );
    const wide = arch.configFromFlags(
      wideShape,
      new Values(
        new Map<string, string | number | boolean>([
          ["heads", 3],
          ["kv-heads", 1],
          ["window", 64],
          ["swa-pattern", 6],
          ["rope-base-local", 10000],
        ]),
      ),
    );
    check(
      "--heads unlocks the indivisible width",
      wide.nHeads === 3 && wide.nKVHeads === 1,
      `nHeads=${wide.nHeads} nKVHeads=${wide.nKVHeads}`,
    );
    // The wide block (nHeads * headDim != hidden) must stay countable, or a
    // future gemma3 change that assumes square heads silently breaks it.
    const wideModel = arch.build(wide, mulberry32(11));
    const wideReal = wideModel.params().reduce((n, p) => n + p.size, 0);
    check(
      "paramCount matches the built wide model",
      arch.paramCount(wide) === wideReal,
      `declared ${arch.paramCount(wide)}, built ${wideReal}`,
    );
    const wrongLocal = { ...C, ropeBaseLocal: C.ropeBaseLocal * 10 };
    const localMismatch = arch.configMatches(C, wrongLocal);
    check(
      "configMatches rejects a different rope-base-local, naming the flag",
      typeof localMismatch === "string" && localMismatch.includes("rope-base-local"),
      localMismatch ?? "returned null",
    );
  }
}

// LoRA reaches the exported file, at every quant. This covers the mechanism, not
// the caller: `pretrain` writes the main artifact and each deployment quant from
// two different call sites, and only one of them merged at first, so a correct
// .gguf sat next to variants silently holding the pre-LoRA base. That symmetry
// lives in pretrain.ts and is checked by running it; what is checked here is
// that a merged export really does carry the adapters and an unmerged one would
// be visibly the base.
for (const arch of ARCHITECTURES) {
  const cfg = arch.tinyConfig(tok.vocabSize);
  const ids = [3, 9, 1, 14, 7, 2];
  // oxlint-disable-next-line typescript/no-explicit-any
  const model = arch.build(cfg as any, mulberry32(5));
  const baseLogits = Float32Array.from(model.forward(ids).data);

  const h = applyLora(model, 4, 8, mulberry32(99));
  // 0.2, not 0.05: the adapted-vs-base gap has to sit well clear of q8_0's own
  // round-trip error (this file uses 0.05 as the q8 tolerance above), or the
  // quant assertion below passes on quantization noise alone.
  for (const t of h.groups.aux) for (let i = 0; i < t.data.length; i++) t.data[i] += 0.2;
  const adapted = Float32Array.from(model.forward(ids).data);

  const exported = (quant: "f32" | "q8_0") => {
    h.merge();
    // oxlint-disable-next-line typescript/no-explicit-any
    const bytes = arch.exportGGUF(model, tok.export(), cfg as any, { quant }).build();
    h.unmerge();
    return bytes;
  };
  const f32 = exported("f32");
  clearLora(model);
  const reloaded = loadModelFromGGUF(f32).model.forward(ids).data;

  let vsAdapted = 0, vsBase = 0;
  for (let i = 0; i < adapted.length; i++) {
    vsAdapted = Math.max(vsAdapted, Math.abs(reloaded[i] - adapted[i]));
    vsBase = Math.max(vsBase, Math.abs(reloaded[i] - baseLogits[i]));
  }
  check(
    `${arch.name}: an exported LoRA checkpoint reproduces the ADAPTED model`,
    vsAdapted < 1e-4 && vsBase > 1e-4,
    `vs adapted ${vsAdapted.toExponential(2)}, vs base ${vsBase.toExponential(2)}`,
  );
  // And the quant variant is the same model, not the unmerged base. Asserting
  // only "differs from base" would be satisfied by quantization noise, so pin it
  // from both sides: close to the adapted model, far from the base.
  const q8 = exported("q8_0");
  const q8Logits = loadModelFromGGUF(q8).model.forward(ids).data;
  let q8VsBase = 0, q8VsAdapted = 0;
  for (let i = 0; i < adapted.length; i++) {
    q8VsBase = Math.max(q8VsBase, Math.abs(q8Logits[i] - baseLogits[i]));
    q8VsAdapted = Math.max(q8VsAdapted, Math.abs(q8Logits[i] - adapted[i]));
  }
  check(
    `${arch.name}: a quant variant carries the adapters too`,
    q8VsAdapted < 0.05 && q8VsBase > 0.05,
    `q8_0 vs adapted ${q8VsAdapted.toExponential(2)}, vs base ${q8VsBase.toExponential(2)}`,
  );
  clearLora(model);
}

console.log(
  failures === 0
    ? `\n=== all ${ARCHITECTURES.length} architectures round-trip ===`
    : `\n=== ${failures} failures ===`,
);
if (failures > 0) throw new Error(`${failures} architecture round-trip failures`);
