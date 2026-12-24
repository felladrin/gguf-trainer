// `pretrain` and `finetune`: the training loop, device-resident on WebGPU.
//
// One implementation, two commands, because they are the same run with a
// different loss mask:
//
//   pretrain  full-sequence next-token loss on unlabeled text. Trains a base
//             model from scratch, or continues one with --resume.
//   finetune  the same loop with --mask, so only the assistant turns are
//             supervised, plus a chat template embedded in the export.
//
// Two input modes:
//   a .tokens file (see `tokenize`), with its sibling <name>.tokenizer.json
//   raw .txt corpus part(s), comma-separated: the tokenizer is trained inline.
//             Each part is read separately and must stay under ~480 MB (V8 caps a
//             single string at ~512 MB)
//
// The vocab and embedding matrix freeze the moment pretraining starts, so every
// special token a later stage needs is reserved up front (CURRICULUM_SPECIALS:
// ChatML turns, <think>, the tool tags). Pretraining never emits them, but with
// embeddings tied (the default on every arch here) their rows are also the output
// projection, so pretraining spends every step pushing them down as never-correct
// softmax competitors. A fine-tune inherits suppressed rows, not fresh ones.

import { existsSync, renameSync, statSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import {
  type GGUFHeader,
  type GGUFWriter,
  readGGUFFile,
  readGGUFFileHeader,
  writeGGUFFile,
} from "../gguf/gguf.ts";
import { greedyComplete, SAMPLE_PRESET } from "../eval/generate.ts";
import {
  HELD_OUT_DEFAULTS,
  heldOutFrom,
  heldOutStarts,
  type HeldOutWindows,
  holdoutKind,
  mean,
  scoreWindows,
} from "../eval/held-out.ts";
import { lossTrend } from "../loss-trend.ts";
import { lossChunkModelError, lossChunkValueError, sequenceLoss } from "../train/loss.ts";
import { applyLora } from "../train/lora.ts";
import { applyGradRank } from "../train/gradrank.ts";
import { GradRankGpu } from "../backend/gradrank-gpu.ts";
import { acquireRunLock, readFileText, removeIfPresent, writeFileBytes } from "../io.ts";
import {
  formatCkptLine,
  formatEvalLine,
  formatMem,
  formatStepLine,
  progressObject,
  STOP_FILE_ENV,
} from "../train/progress.ts";
import {
  commitCheckpoint as commitCheckpointShared,
  stepCheckpointPath,
  writeCheckpointTmp as writeCheckpointTmpShared,
} from "../train/checkpoint.ts";
import { watchStopRequests } from "../train/stop.ts";
import { crossEntropy, mulberry32, setCheckpointing } from "../model/autograd.ts";
import type { Tensor } from "../model/autograd.ts";
import type { Architecture, LanguageModel } from "../model/arch.ts";
import {
  archFromGGUF,
  archNames,
  assertFlagsBelongTo,
  DEFAULT_ARCH,
  getArch,
  mergedArchFlags,
} from "../model/registry.ts";
import { BPETokenizer } from "../tokenizer/bpe.ts";
import type { TokenizerData } from "../tokenizer/bpe.ts";
import { CURRICULUM_SPECIALS } from "../data/chat.ts";
import { llamaRunScript } from "../export/export-gguf.ts";
import { wsdSchedule } from "../train/schedule.ts";
import {
  checkOptStatePair,
  continuationWarnings,
  decideRunVerdict,
  readRunRecord,
  useColdOptimizer,
} from "../train/run-record.ts";
import type { RunVerdict } from "../train/run-record.ts";
import {
  assertCorpusFitsVocab,
  checkTokenFileId,
  diskTokenSource,
  dropHoldout,
  holdoutPath,
  idArrayFor,
  maskMismatch,
  openTokenFile,
  splitHoldout,
  stampTokenFile,
  tokenBytes,
  tokenFileSplit,
  tokenIdPath,
  tokenizerFingerprint,
} from "../data/tokens.ts";
import type { IdArray } from "../data/tokens.ts";
import type { TokenSource } from "../data/tokens.ts";
import { cardPath } from "../data/card.ts";
import { parseQuantList } from "../gguf/quantize.ts";
import {
  preflight,
  type PreflightData,
  type PreflightInject,
  rateKey,
} from "../train/preflight.ts";
import { noteRate } from "../train/manifest.ts";
import { windowShortfall } from "../train/trainer.ts";
import type { QuantName } from "../gguf/quantize.ts";
import { requireGPU } from "../backend/webgpu.ts";
import type { WebGPUBackend } from "../backend/webgpu.ts";
import { MuonGpu, readOptStateFile, readOptStateStep } from "../backend/muon-gpu.ts";
import { trainLMGpuResident } from "../backend/train-gpu.ts";
import type { Command, Flag, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";
import { withJsonLines, writeJsonLine } from "../cli/json-output.ts";

/** The fixed seeds a training run uses, recorded in its run manifest. Each step's
 * windows are drawn from (`batches`, global step), so a resume from step N draws
 * what the uninterrupted run drew at step N. */
export const TRAIN_SEEDS = { init: 1234, lora: 4321, batches: 7 } as const;

export { stepCheckpointPath } from "../train/checkpoint.ts";

const DOC_SEP = "<|endoftext|>"; // TinyStories and most raw dumps mark doc boundaries with this
const VOCAB = 16384; // .txt-mode shared vocab (caps below this on a small sample)
const TRAIN_SAMPLE_MB = 12; // BPE converges on a few MB; no need to scan the whole corpus

function die(msg: string): never {
  throw new UsageError(msg);
}
async function fileExists(path: string): Promise<boolean> {
  // Stat, don't read: the optimizer-state sidecar is a multi-hundred-MB binary
  // blob, and decoding it as UTF-8 to test existence overflows V8's max string
  // length and throws, which silently reported "no optstate" and cold-started
  // the optimizer on every resume.
  const fs = await import("node:fs");
  return fs.existsSync(path);
}

/**
 * The first two prompts of scripts/eval-completions.sh, so the glance at the end
 * of a run and the offline battery cannot disagree.
 *
 * Two rather than one, because a single greedy prompt is a coin flip: SAMPLE_PRESET
 * cannot break an alternating loop (each turn of the cycle refreshes the penalty
 * window), and the roleplay run printed "The world was in turmoil. The world was in
 * peace." on "Once upon a time" while all ten prompts of the battery were clean.
 */
const SAMPLE_PROMPTS = [
  "Once upon a time, there was a little",
  "The old man walked slowly toward the",
];

/**
 * The trust gate's GPU half: forward the dense loss and, when --loss-chunk is
 * on, the chunked one, then read both back in a single sync.
 *
 * The op that runs every step is not the one the reference side checks, so this checks
 * it too: at 16 tokens the dense side still fits whatever the run's seq-len would
 * have blown, and this exercises every FORWARD span offset at the real vocab
 * before the run starts. Only forward: the probe never calls backward, so the
 * grad, NN and TN sources first compile at step 0. Their offsets are covered by
 * fusedCeParity's multi-block shape, not here. Both graphs are built before the
 * single sync: one fence rather than two, for two graphs neither of which needs
 * the other's result. That used to be the stronger argument, back when a second
 * sync meant a second whole-model gradient copy; the keep loop below took that
 * cost away, and the shape is still right for the ordinary reason.
 *
 * The keep loop is why this is a function rather than a block. sync() stages a
 * gradient for every touched external whose grad is not kept on device, and at
 * probe time the optimizer does not exist yet to have said so, so the probe
 * copied a whole model of gradients back for a backward that never runs. No code
 * in this file reads a host-side gradient; both GPU optimizers clip and step on
 * device.
 *
 * The set is not wider than the optimizer's, in either mode. Dense, it is
 * model.params(), and both GPU optimizers keep everything in paramGroups(),
 * which arch-roundtrip.ts asserts is the same set for every registered arch,
 * tied head or not. Under LoRA, applyLora freezes the base and hands the
 * optimizer the adapters, which is what this keeps. So this only says earlier
 * what the optimizer says a few dozen lines later, and the set has no removal
 * path. Measured on a 596M shape: 2,384,199,688 bytes of staging that never
 * happens, and a second or so on a 74 s run, which is within the run-to-run
 * spread and not the reason to do it. probeReadbackGate is what
 * notices if it goes away again.
 */
export async function probeGpuLosses(
  gpu: WebGPUBackend,
  model: LanguageModel,
  lora: { groups: { aux: Tensor[] } } | null,
  probeIn: number[],
  probeTgt: number[],
  lossChunk: number,
): Promise<{ gpuLoss: number; fusedLoss: number | null }> {
  // Under LoRA the base is already frozen and stages nothing, and the adapters,
  // the only tensors left with a live accumulator, are not in model.params().
  // The choice lives here rather than at the call site so probeReadbackGate can
  // exercise both halves of it.
  for (const p of lora ? lora.groups.aux : model.params()) gpu.keepGradOnDevice(p);
  gpu.install();
  try {
    const l = crossEntropy(model.forward(probeIn), probeTgt);
    const f = lossChunk > 0 ? sequenceLoss(model, probeIn, probeTgt, lossChunk) : null;
    await gpu.sync(f ? [l, f] : [l]);
    return { gpuLoss: l.data[0], fusedLoss: f ? f.data[0] : null };
  } finally {
    gpu.uninstall();
  }
}

/**
 * Issue #146: score the checkpoint a resumed run starts from before step 1, on
 * eval-loss's fixed windows from the tail of the run's data, at the run's
 * seq-len, so `eval-loss --seq-len <same>` on the run's output is its "after".
 * A baseline is an anchor, not a gate: when it cannot be scored the run says
 * why and trains anyway. After the trust gate, so the gradients are already
 * kept on the device and a forward-only sync stages none of them back.
 */
async function printBaseline(
  gpu: WebGPUBackend,
  model: LanguageModel,
  src: TokenSource,
  data: string,
  file: string,
  step: number,
  w: HeldOutWindows,
  lossChunk: number,
): Promise<void> {
  const starts = heldOutStarts(src.length, w);
  try {
    if (typeof starts === "string") throw new Error(starts);
    gpu.install();
    let loss: number;
    try {
      loss = mean(await scoreWindows(gpu, model, src, starts, w.seqLen, lossChunk));
    } finally {
      gpu.uninstall();
    }
    console.log(formatEvalLine({
      step,
      baseline: true,
      loss,
      ...w,
      kind: holdoutKind(w.holdout),
      file,
      data,
      regionTokens: src.length - heldOutFrom(src.length, w.holdout),
    }));
  } catch (e) {
    console.log(
      `Baseline: cannot score ${basename(file)} (${(e as Error).message}); training goes on`,
    );
  }
}

/**
 * End-of-run samples with the GPU forward (one sync/token); each stops at eos.
 *
 * Uses SAMPLE_PRESET rather than bare greedy: these lines are read as a quality
 * signal, and an unpenalized base model loops on one sentence for all 60 tokens.
 */
async function generateGpu(
  gpu: WebGPUBackend,
  model: LanguageModel,
  tok: BPETokenizer,
  prompts: string[],
  n: number,
): Promise<string> {
  gpu.install();
  try {
    gpu.uploadParams(model.params());
    const out: string[] = [];
    for (const prompt of prompts) {
      const ids = await greedyComplete(
        model,
        gpu,
        tok.encode(prompt),
        n,
        [tok.eosId],
        SAMPLE_PRESET,
      );
      out.push(tok.decode(ids));
    }
    return out.join("\n\n");
  } finally {
    gpu.uninstall();
  }
}

/** Train the shared tokenizer (stage 0) if absent, else load it. Reserves the
 * full curriculum special set so every later stage can use its tokens. */
async function sharedTokenizer(path: string, corpus: string): Promise<BPETokenizer> {
  if (await fileExists(path)) {
    const data = JSON.parse(await readFileText(path)) as TokenizerData;
    const tok = BPETokenizer.fromData(data);
    console.log(`Tokenizer: reused ${path} (vocab ${tok.vocabSize}, specials ${tok.specials})`);
    return tok;
  }
  // Strip doc markers from the sample so "<|endoftext|>" pieces don't pollute merges.
  const sample = corpus.slice(0, TRAIN_SAMPLE_MB * 1024 * 1024).split(DOC_SEP).join("\n");
  const tok = new BPETokenizer();
  tok.train(sample, VOCAB, CURRICULUM_SPECIALS);
  // We train this vocab ourselves, so this can only trip on a bad VOCAB constant.
  if (tokenBytes(tok.vocabSize) !== 2) die(`vocab ${tok.vocabSize} exceeds u16; lower VOCAB`);
  await writeFileBytes(path, new TextEncoder().encode(JSON.stringify(tok.export())));
  console.log(
    `Tokenizer: trained to ${tok.vocabSize} tokens on ${(sample.length / 1e6).toFixed(1)}M-char ` +
      `sample, ${CURRICULUM_SPECIALS.length} curriculum specials reserved -> ${path}`,
  );
  return tok;
}

/**
 * Refuse a token file whose stamp names a different tokenizer than the one about
 * to read it. Unstamped files predate the stamp and say so rather than passing
 * quietly; see checkTokenFileId.
 */
async function assertTokenFileId(tokensPath: string, tok: BPETokenizer): Promise<void> {
  const verdict = await checkTokenFileId(
    tokensPath,
    tok.export(),
    tok.vocabSize,
    tokenBytes(tok.vocabSize),
  );
  if (verdict.status === "ok") return;
  if (verdict.status === "unstamped") {
    console.log(
      `Tokenizer match: ${tokensPath} predates the .id stamp, so it cannot be checked. ` +
        `Rebuild it to get the check.`,
    );
    return;
  }
  die(verdict.message);
}

/** Load the tokenizer that `tokenize` wrote next to a .tokens file. */
async function siblingTokenizer(tokensPath: string): Promise<BPETokenizer> {
  const jsonPath = tokensPath.replace(/\.tokens$/, ".tokenizer.json");
  if (!(await fileExists(jsonPath))) {
    die(`no sibling tokenizer ${jsonPath} for ${tokensPath} (run \`tokenize\` first)`);
  }
  const data = JSON.parse(await readFileText(jsonPath)) as TokenizerData;
  const tok = BPETokenizer.fromData(data);
  console.log(`Tokenizer: loaded ${jsonPath} (vocab ${tok.vocabSize}, specials ${tok.specials})`);
  return tok;
}

/** Pretokenize the whole corpus into a growable typed array (a number[] would
 * hit V8's max-array-length near 10^8), doc-by-doc with eos between docs.
 *
 * The width follows the vocab: u16 for a vocab trained here, u32 for a resumed
 * foreign one. Qwen3 is 151,936 tokens and Llama-3 128,256, so a fixed u16 buffer
 * would wrap their ids silently rather than fail. */
export function encodeCorpus(tok: BPETokenizer, corpus: string): IdArray {
  const docs = corpus.split(DOC_SEP).map((d) => d.trim()).filter((d) => d.length > 0);
  const IdBuffer = idArrayFor(tok.vocabSize);
  let cap = 1 << 20, n = 0;
  let ids: IdArray = new IdBuffer(cap);
  const push = (id: number) => {
    if (n >= cap) {
      cap *= 2;
      const grown = new IdBuffer(cap);
      grown.set(ids);
      ids = grown;
    }
    ids[n++] = id;
  };
  for (const doc of docs) {
    for (const id of tok.encode(doc)) push(id);
    push(tok.eosId);
  }
  console.log(`Pretokenized: ${docs.length} docs -> ${n} tokens`);
  return ids.subarray(0, n);
}

async function run(v: Values, mode: "pretrain" | "finetune") {
  const inputPath = v.str("data");
  const inputPaths = inputPath.split(",").map((p) => p.trim()).filter((p) => p.length > 0);
  if (inputPaths.length === 0) die(`no corpus files in --data ${inputPath}`);
  // Validate list syntax before stop-file, GPU, or corpus I/O. In particular,
  // never let a .tokens entry become the derived output of a raw list.
  const invalid = inputPath.includes(",")
    ? inputPaths.find((p) => !p.toLowerCase().endsWith(".txt"))
    : undefined;
  if (invalid) {
    die(`comma-separated --data parts must all be raw .txt files; got ${invalid} in ${inputPath}`);
  }
  // pretrain-only, as --mask is finetune-only, and refused before any I/O.
  const holdout = mode === "pretrain" ? v.num("holdout") : 0;
  if (!(holdout >= 0 && holdout < 100)) die(`--holdout is a percent in [0, 100), got ${holdout}`);
  if (holdout > 0 && inputPath.endsWith(".tokens")) {
    die(
      `--holdout splits raw .txt input as pretrain tokenizes it, and ${inputPath} is already ` +
        `tokenized: re-run \`tokenize --holdout\` on its text instead`,
    );
  }
  // From the start, so a request while the run still loads its data or its
  // model ends it at once (nothing to save yet) rather than going unseen.
  // Before any data is read: two runs on one --out would rename their
  // checkpoints over each other. The exit handler removes it on every exit.
  // A dry run writes nothing, so it neither takes the lock nor waits for one, and
  // its disk check reports a missing --out folder with the other checks.
  if (!v.bool("dry-run")) {
    const outDir = dirname(resolve(v.str("out")));
    if (!existsSync(outDir)) die(`the folder of --out does not exist: ${outDir}`);
    const lock = await acquireRunLock(v.str("out"));
    if (lock.kind === "held") die(lock.message);
    if (lock.line) console.log(lock.line);
  }
  const stop = watchStopRequests(process.env[STOP_FILE_ENV] || undefined);
  const resumeFlag = v.opt("resume");
  let resumeRecordRead: ReturnType<typeof readRunRecord> | undefined;
  let resumeHead: GGUFHeader | undefined;
  // A checkpoint knows its own architecture, so --resume decides and --arch only
  // has to agree. Without a checkpoint, --arch decides.
  // oxlint-disable-next-line typescript/no-explicit-any
  let arch: Architecture<any>;
  if (resumeFlag) {
    // The header alone: only the architecture is needed here, and the weights
    // are read once, further down, after the config check.
    const head = await readGGUFFileHeader(resumeFlag).catch(
      unreadable(`cannot read --resume ${resumeFlag}`),
    );
    resumeHead = head;
    resumeRecordRead = readRunRecord(head);
    arch = archFromGGUF(head);
    if (v.given("arch") && v.str("arch") !== arch.name) {
      die(`--arch ${v.str("arch")} but ${resumeFlag} is a ${arch.name} checkpoint`);
    }
  } else {
    arch = getArch(v.str("arch"));
  }
  assertFlagsBelongTo(arch.name, v);
  const hidden = v.num("hidden");
  const layers = v.num("layers");
  const steps = v.num("steps");
  const seqLen = v.num("seq-len");
  const batch = v.num("batch");
  const muonLr = v.num("lr");
  const auxLr = v.num("aux-lr");
  const baseWidth = 128;
  const maxSeq = v.has("max-seq") ? v.num("max-seq") : Math.max(8192, seqLen);
  // A flag mistake, so it is refused before the GPU is requested: on a machine with no adapter
  // it would otherwise read as "no GPU adapter found" and exit 2.
  if (seqLen > maxSeq) die(`--seq-len ${seqLen} exceeds --max-seq ${maxSeq}`);
  const headDim = v.num("head-dim");
  const startStep = v.num("start-step");
  const quant = v.str("checkpoint-precision") as QuantName;
  const loraRank = v.num("lora-rank");
  const loraAlpha = v.num("lora-alpha");
  const gradRank = v.num("grad-rank");
  const gradRefitEvery = v.num("grad-refit-every");
  if (!Number.isInteger(loraRank) || loraRank < 0) {
    die(`--lora-rank must be a whole number, 0 (full fine-tune) or positive, got ${loraRank}`);
  }
  if (loraRank > 0 && !(loraAlpha > 0)) {
    // alpha 0 scales every adapter to nothing: the run would train adapters that
    // cannot affect the loss, and look like it was working.
    die(`--lora-alpha must be positive, got ${loraAlpha}`);
  }
  if (loraRank === 0 && v.given("lora-alpha")) {
    die("--lora-alpha does nothing without --lora-rank");
  }
  if (!Number.isInteger(gradRank) || gradRank < 0) {
    die(`--grad-rank must be a whole number, 0 (full fine-tune) or positive, got ${gradRank}`);
  }
  if (!Number.isInteger(gradRefitEvery) || gradRefitEvery <= 0) {
    die(`--grad-refit-every must be a positive whole number, got ${gradRefitEvery}`);
  }
  if (gradRank > 0 && loraRank > 0) {
    die("--grad-rank and --lora-rank are mutually exclusive");
  }
  if (gradRank === 0 && v.given("grad-refit-every")) {
    die("--grad-refit-every does nothing without --grad-rank");
  }
  if (v.given("bench-report") && !v.bool("dry-run")) {
    die("--bench-report does nothing without --dry-run");
  }
  if (v.given("rate-from") && !v.bool("dry-run")) {
    die("--rate-from does nothing without --dry-run");
  }
  const lossChunk = v.num("loss-chunk");
  // A fractional width would reach WGSL as `const N: u32 = 8192.5u;` and fail as
  // a shader-compile error rather than a usage error.
  const badChunk = lossChunkValueError(lossChunk);
  if (badChunk) die(badChunk);
  const evalEvery = v.has("eval-every") ? v.num("eval-every") : 0;
  if (v.has("eval-every") && !(Number.isInteger(evalEvery) && evalEvery > 0)) {
    die(`--eval-every must be a whole number of steps above 0, got ${evalEvery}`);
  }
  const resumePath = v.opt("resume");
  const outPath = v.str("out");
  const name = v.opt("name") ?? (mode === "finetune" ? "finetune" : "pretrain-base");
  // --mask and --template are finetune-only flags: `pretrain` never declares
  // them, so asking Values for them there is asking for an undeclared name.
  const maskPath = mode === "finetune" ? v.opt("mask") : undefined;
  const templatePath = mode === "finetune" ? v.opt("template") : undefined;
  if (mode === "finetune" && !resumePath) {
    die("finetune needs --resume <base.gguf>: it fine-tunes an existing checkpoint");
  }
  if (mode === "finetune" && !maskPath) {
    die("finetune needs --mask <corpus.mask> from `chat-corpus` (assistant-only loss)");
  }
  const startStepGiven = v.given("start-step");
  if (resumeRecordRead?.kind === "invalid") die(resumeRecordRead.message);
  const recorded = resumeRecordRead?.kind === "record" ? resumeRecordRead.record : null;
  const verdict: RunVerdict = resumePath
    ? decideRunVerdict({
      file: resumePath,
      mode,
      record: recorded,
      startStepGiven,
      startStep,
      steps,
      lr: muonLr,
      auxLr,
      holdout: mode === "pretrain" && !inputPath.endsWith(".tokens") ? holdout : undefined,
    })
    : { kind: "new", record: null, lines: [] };
  if (verdict.kind === "refuse") die(verdict.message);
  if (startStep < 0 || startStep >= steps) die(`--start-step must be in [0, ${steps})`);
  // --start-step N names [ckpt @ N], which is written after step N, so the run trains on
  // from step N + 1; 0 is a new schedule. The trainer, the schedule and every step number
  // this run prints count from firstStep.
  const firstStep = startStep === 0 ? 0 : startStep + 1;
  if (firstStep >= steps) {
    die(
      `--start-step ${startStep} leaves no step to train: the checkpoint after step ${startStep} ` +
        `holds all ${steps} steps of its schedule. Pass --start-step 0 to start a new ` +
        `schedule from its weights.`,
    );
  }
  if (
    recorded && recorded.mode !== mode && verdict.kind === "new" &&
    v.given("cold-optimizer") && !v.bool("cold-optimizer")
  ) {
    die(
      `--no-cold-optimizer cannot import optimizer state from a ${recorded.mode} checkpoint ` +
        `into a ${mode} run`,
    );
  }
  // A fine-tune inherits weights and starts a fresh optimizer: momentum from the
  // previous objective is not a warm start, it is a pull back toward it. A
  // continuation of the same fine-tune is the exception (run record, case 6).
  const coldOpt = useColdOptimizer(
    mode,
    verdict,
    v.has("cold-optimizer") ? v.bool("cold-optimizer") : null,
  );
  const flags = {
    get: (k: string): string | undefined =>
      ({
        exportQuants: v.opt("export-quants"),
        // The --inject flags are pretrain's: finetune does not declare them.
        inject: mode === "pretrain" ? v.opt("inject") : undefined,
        injectFrac: mode === "pretrain" && v.has("inject-fraction")
          ? String(v.num("inject-fraction"))
          : undefined,
        injectFrom: mode === "pretrain" && v.has("inject-from-step")
          ? String(v.num("inject-from-step"))
          : undefined,
        ckpt: v.has("checkpoint-every") ? String(v.num("checkpoint-every")) : undefined,
        mask: maskPath,
        template: templatePath,
      })[k],
    has: (k: string): boolean =>
      ({ reclaim: v.bool("reclaim"), recompute: v.bool("recompute"), coldOpt })[k] ?? false,
  };
  const exportQuants = flags.get("exportQuants")
    ? (() => {
      try {
        return parseQuantList(flags.get("exportQuants")!);
      } catch (e) {
        return die(String((e as Error).message));
      }
    })()
    : [];
  const ckptEvery = flags.get("ckpt")
    ? Number(flags.get("ckpt"))
    : Math.min(1000, Math.max(1, Math.round(steps / 20)));
  // --dry-run (src/train/preflight.ts): every check above has passed; the pass checks the
  // rest without building the model, and returns before the run asks for the GPU.
  const dryRun = v.bool("dry-run")
    ? async (data: PreflightData, vocabSize: number, inject: PreflightInject | null = null) => {
      const checks = await preflight({
        arch,
        cfg: arch.configFromFlags(
          { vocabSize, hiddenSize: hidden, nLayers: layers, maxSeq, headDim },
          v,
        ),
        data,
        inject,
        seqLen,
        batch,
        steps,
        startStep: firstStep,
        lossChunk,
        reclaim: flags.has("reclaim"),
        recompute: flags.has("recompute"),
        loraRank,
        gradRank,
        resume: resumePath && resumeHead
          ? {
            path: resumePath,
            head: resumeHead,
            kind: verdict.kind === "continue" ? "continue" : "new",
          }
          : null,
        outPath,
        precision: quant,
        keepCheckpoints: v.bool("keep-checkpoints"),
        checkpointEvery: ckptEvery,
        benchReport: v.opt("bench-report"),
        rateFrom: v.given("rate-from")
          ? v.str("rate-from").split(",").map((p) => p.trim()).filter((p) => p.length > 0)
          : null,
      }).finally(() => stop.dispose());
      const failed = checks.filter((c) => c.status === "FAIL").length;
      // The JSON Lines run's result: the checks themselves, written whether or not they pass.
      if (v.bool("json")) writeJsonLine({ type: "preflight", ok: failed === 0, checks });
      if (failed > 0) die(`preflight: ${failed} of ${checks.length} checks failed`);
    }
    : null;

  console.log(`=== ${mode}: ${arch.name} -> GGUF ===\n`);
  for (const line of verdict.lines) console.log(line);
  // The sidecar the optimizer block below will load must be from the step the
  // weights are from. Checked here, before any data or GPU work, because the
  // answer depends only on the two headers. LoRA and --grad-rank load no sidecar
  // (see the optimizer block), so one beside the file is not theirs to check.
  if (
    resumePath && loraRank === 0 && gradRank === 0 && !coldOpt &&
    await fileExists(`${resumePath}.optstate`)
  ) {
    const pair = checkOptStatePair(
      resumePath,
      recorded?.step,
      await readOptStateStep(`${resumePath}.optstate`),
    );
    if (pair.kind === "refuse") die(pair.message);
    if (pair.kind === "unchecked") console.log(pair.line);
  }

  // --- Tokens + tokenizer: pretokenized (.tokens) or raw (.txt) input ---
  let tok: BPETokenizer;
  let src: TokenSource;
  // The file the source actually reads, which in the .txt branch is the derived
  // .tokens beside the first raw input. An error naming the .txt would send you
  // to retokenize when the fix is deleting the stale .tokens the branch below reuses.
  let srcPath: string;
  if (inputPath.endsWith(".tokens")) {
    tok = await siblingTokenizer(inputPath);
    await assertTokenFileId(inputPath, tok);
    src = await diskTokenSource(inputPath, tokenBytes(tok.vocabSize));
    srcPath = inputPath;
    console.log(`Tokens: ${inputPath} (${(src.length / 1e6).toFixed(1)}M, pretokenized)`);
  } else {
    const stem = inputPaths[0].replace(/\.[a-z]+$/i, "");
    const tokenizerPath = `${stem}.tokenizer.json`;
    const tokensPath = `${stem}.tokens`;
    const multipleParts = inputPaths.length > 1;
    if (
      dryRun &&
      (multipleParts || !(await fileExists(tokenizerPath)) || !(await fileExists(tokensPath)))
    ) {
      // The run would train a tokenizer or write a token file first, and a dry run writes
      // nothing, so the checks that need the tokens wait for the run.
      const vocab = await fileExists(tokenizerPath)
        ? (await sharedTokenizer(tokenizerPath, "")).vocabSize
        : VOCAB;
      // A byte-level token holds at least one byte, and each document after the first
      // follows a 13-byte <|endoftext|> that pays for its end token, so a part of b bytes
      // holds at most b + 1 tokens. Counted only for a corpus under one window in bytes, so a dry run never
      // reads a large one; the run checks the real count.
      let mostTokens: number | undefined;
      const onDisk = inputPaths.reduce(
        (n, p) => n + (existsSync(p) ? statSync(p).size : Infinity),
        0,
      );
      if (onDisk < seqLen + 1) {
        mostTokens = 0;
        for (const p of inputPaths) {
          mostTokens += new TextEncoder().encode(await readFileText(p)).length + 1;
        }
      }
      return dryRun({
        pending: `${inputPath} is not tokenized yet, so the token count, ids and mask are not ` +
          `checked here and vocab ${vocab} is assumed; the run tokenizes it first`,
        path: inputPath,
        mostTokens,
      }, vocab);
    }
    let firstCorpus: string | undefined;
    const readPart = async (path: string): Promise<string> => {
      const corpus = await readFileText(path).catch(() => die(`cannot read corpus ${path}`));
      if (corpus.length === 0) die(`${path} is empty`);
      console.log(`Corpus: ${path} (${(corpus.length / 1e6).toFixed(1)}M chars)`);
      return corpus;
    };
    if (await fileExists(tokenizerPath)) {
      tok = await sharedTokenizer(tokenizerPath, "");
    } else {
      // The corpus command shuffles its parts, so the first part is the
      // representative tokenizer sample, just as it is for `tokenize`.
      firstCorpus = await readPart(inputPaths[0]);
      tok = await sharedTokenizer(tokenizerPath, firstCorpus);
    }
    const bpt = tokenBytes(tok.vocabSize);
    // A split always rebuilds, so an unsplit .tokens is never reused as a train
    // part. A plain run never reuses a train part either: its stamp records the
    // split, and it holds less than the corpus asked for.
    if (
      !multipleParts && holdout === 0 && await fileExists(tokensPath) &&
      (await tokenFileSplit(tokensPath)) !== "train"
    ) {
      // The reuse this guards. sharedTokenizer retrains the vocab whenever the
      // json is missing, so deleting it, or changing VOCAB, leaves a .tokens
      // built from a vocab that no longer exists. Every id in it is legal, so
      // assertCorpusFitsVocab below cannot see it.
      if (firstCorpus === undefined) await readPart(inputPaths[0]);
      await assertTokenFileId(tokensPath, tok);
    } else {
      // A stamp identifies the tokenizer, not the list of raw parts. Rebuild a
      // multi-part stream so changing parts cannot reuse an older token file.
      const writePath = multipleParts ? `${tokensPath}.part` : tokensPath;
      // An older held-out file overlaps the stream published here; a split
      // below writes a fresh one.
      if (!multipleParts) await dropHoldout(tokensPath);
      const out = await openTokenFile(writePath, bpt);
      try {
        try {
          for (let p = 0; p < inputPaths.length; p++) {
            const corpus = p === 0 && firstCorpus !== undefined
              ? firstCorpus
              : await readPart(inputPaths[p]);
            out.write(encodeCorpus(tok, corpus));
            if (p === 0) firstCorpus = undefined;
          }
        } finally {
          out.close();
        }
        if (multipleParts) {
          // Invalidate the old stamp before publishing the new token stream.
          await removeIfPresent(tokenIdPath(tokensPath));
          await dropHoldout(tokensPath);
          await removeIfPresent(cardPath(tokensPath));
          renameSync(writePath, tokensPath);
        }
      } catch (e) {
        if (multipleParts) await removeIfPresent(writePath);
        throw e;
      }
      await stampTokenFile(tokensPath, tok.export(), tok.vocabSize, bpt);
      if (holdout > 0) {
        const s = await splitHoldout(tokensPath, holdout, tok.export(), tok.vocabSize, tok.eosId);
        console.log(
          `Split: train part ${s.train} tokens -> ${tokensPath}, held-out tail ${s.holdout} ` +
            `tokens -> ${holdoutPath(tokensPath)}` +
            (s.atBoundary ? "" : " (no document boundary near the cut, so it splits a document)"),
        );
      }
    }
    src = await diskTokenSource(tokensPath, bpt);
    srcPath = tokensPath;
  }
  // Instruct/SFT stage (--mask): supervise only the assistant turns, using the
  // mask `chat-corpus` wrote beside the .tokens file. Without it every
  // token is a target, which is right for pretraining and wrong for chat.
  let supervised: TokenSource | undefined;
  if (maskPath) {
    const bpt = tokenBytes(tok.vocabSize);
    const mismatch = maskMismatch(
      { path: maskPath, bytes: statSync(maskPath).size },
      { path: srcPath, tokens: src.length },
      bpt,
    );
    if (mismatch) die(mismatch);
    supervised = await diskTokenSource(maskPath, bpt);
    console.log(`Mask: ${maskPath} (assistant-only loss over ${src.length} tokens)`);
  }

  const tokenizerHash = await tokenizerFingerprint(tok.export());
  const dataName = inputPaths.map((p) => basename(p)).join(",");
  const dataBytes = inputPaths.reduce((sum, p) => sum + statSync(p).size, 0);
  if (recorded && tokenizerHash !== recorded.tokenizer) {
    die(
      `--resume tokenizer mismatch (checkpoint ${recorded.tokenizer} vs current ${tokenizerHash}); ` +
        `reuse the checkpoint's tokenizer byte for byte (invariant 1)`,
    );
  }
  if (verdict.kind === "continue") {
    for (
      const line of continuationWarnings(verdict.record, {
        batch,
        seqLen,
        loraRank,
        data: dataName,
        dataBytes,
      })
    ) console.log(line);
  }
  const runBase = {
    mode,
    steps,
    lr: muonLr,
    auxLr,
    batch,
    seqLen,
    loraRank,
    data: dataName,
    dataBytes,
    tokenizer: tokenizerHash,
    holdout,
  };
  // --inject is opened here, before the dry run returns and before the GPU is requested,
  // so a file that holds no window is refused as --data is: stepWindows would otherwise
  // turn injection off without a word.
  const injectPath = flags.get("inject");
  let injectSource: TokenSource | undefined;
  if (injectPath) {
    // The same class as --data, and the same tokenizer in hand: this stream is
    // instruct data encoded with THIS tokenizer, and a stale one lands on the
    // cooldown phase, which is where the injection is doing its work.
    await assertTokenFileId(injectPath, tok);
    injectSource = await diskTokenSource(injectPath, tokenBytes(tok.vocabSize));
  }
  if (dryRun) {
    return dryRun(
      { tokens: src, path: srcPath, mask: maskPath },
      tok.vocabSize,
      injectPath && injectSource ? { tokens: injectSource, path: injectPath } : null,
    );
  }
  // The dry run's data and inject checks, in the same words, before the GPU is requested.
  const short = windowShortfall(src.length, seqLen);
  if (short) die(`${srcPath}: ${short.detail}; ${short.fix}`);
  const injectShort = injectSource && windowShortfall(injectSource.length, seqLen, "--inject file");
  if (injectShort) die(`--inject ${injectPath}: ${injectShort.detail}; ${injectShort.fix}`);
  const gpu = await requireGPU("training");
  console.log("Device:");
  for (const line of gpu.describeDevice()) console.log(line);

  const tokensPerStep = batch * seqLen;
  console.log(
    `Run: ${steps} x ${batch} x ${seqLen} = ${(steps * tokensPerStep / 1e6).toFixed(0)}M tokens ` +
      `(${(steps * tokensPerStep / src.length).toFixed(1)} epochs of ${
        (src.length / 1e6).toFixed(0)
      }M), eos=${tok.eosId}` + (startStep ? `, resuming @ step ${startStep}` : ""),
  );

  const cfg = arch.configFromFlags(
    { vocabSize: tok.vocabSize, hiddenSize: hidden, nLayers: layers, maxSeq, headDim },
    v,
  );
  if (seqLen > cfg.maxSeq) die(`seqLen ${seqLen} exceeds context_length ${cfg.maxSeq}`);
  const model = arch.build(
    cfg,
    mulberry32(TRAIN_SEEDS.init),
    baseWidth === hidden ? undefined : { baseWidth },
  );
  console.log(
    `Model: ${arch.describe(cfg)}, ~${(arch.paramCount(cfg) / 1e6).toFixed(1)}M params`,
  );

  // Resume weights from a prior GGUF (long-context phase, or crash recovery).
  if (resumePath) {
    const g = await readGGUFFile(resumePath);
    const mismatch = arch.configMatches(cfg, arch.configFromGGUF(g));
    if (mismatch) die(`--resume config mismatch (${mismatch}); build the same shape as the ckpt`);
    arch.loadWeights(model, g);
    console.log(`Resumed weights from ${resumePath} (${g.tensors.length} tensors)`);
  }

  // Both checks run BEFORE the parity probe below, and the shared validator
  // cannot say why: the span ceiling has to fire before the probe compiles a
  // pipeline per span on the way to reporting the cost, and the
  // forwardToReadout check has to fire before the probe compares the dense path
  // against itself and prints a green line for a path it never ran.
  const badForModel = lossChunkModelError(lossChunk, cfg.vocabSize, arch.name, model);
  if (badForModel) die(badForModel);

  if (loraRank > 0 && !resumePath) {
    die("--lora-rank needs --resume: adapters on a frozen random init learn against noise");
  }
  // Placement matters twice. AFTER the resume has loaded the base weights, so
  // `B = 0` makes the adapted model exactly the checkpoint at step 0. And BEFORE
  // the trust gate below: the probe should exercise the graph the run will
  // build, and the freeze has to be in place before any forward materializes the
  // weights on device, or entryFor allocates a full-size gradient buffer for
  // every one of them and the memory win never appears.
  const lora = loraRank > 0
    ? applyLora(model, loraRank, loraAlpha, mulberry32(TRAIN_SEEDS.lora))
    : null;
  if (lora) {
    const total = arch.paramCount(cfg);
    console.log(
      `LoRA: rank ${loraRank}, alpha ${loraAlpha} over ${lora.adapted} projections, ` +
        `${(lora.trainable / 1e6).toFixed(2)}M trainable of ${(total / 1e6).toFixed(1)}M ` +
        `(${(100 * lora.trainable / total).toFixed(2)}%); ${lora.frozen} tensors frozen, ` +
        `including the embeddings, norms and readout. Merged into the weights on export`,
    );
  }
  const gradRankHandle = gradRank > 0 ? applyGradRank(model, gradRank, gradRefitEvery) : null;
  if (gradRankHandle) {
    console.log(
      `Grad rank: rank ${gradRank}, refit every ${gradRefitEvery} steps over ` +
        `${gradRankHandle.adapted} projections; ${gradRankHandle.frozen} untrained ` +
        `(embeddings and readout), norms stay on AdamW. Weights stay dense on export`,
    );
    if (gradRankHandle.capLine) console.log(gradRankHandle.capLine);
  }
  // Set before the probe, so the trust gate exercises the graph the run will
  // actually build rather than a different one.
  setCheckpointing(flags.has("recompute"));

  // Before the trust gate, which only reads the first 16 tokens: a .tokens file
  // built against a different vocab passes that and the run gets tens of
  // thousands of steps in before some later window happens to hold a high id.
  // One sequential pass over a file this run is about to read thousands of times.
  const scanned = assertCorpusFitsVocab(src, cfg.vocabSize, srcPath);
  console.log(`Vocab fit: ${(scanned / 1e6).toFixed(1)}M tokens under ${cfg.vocabSize} ✓`);

  // Trust gate: GPU forward+loss must match the reference at init. At most one window,
  // which is all the corpus is sure to hold.
  const probeLen = Math.min(16, seqLen);
  const probeIn = src.window(0, probeLen), probeTgt = src.window(1, probeLen);
  const refLoss = crossEntropy(model.forward(probeIn), probeTgt).data[0];
  const { gpuLoss, fusedLoss } = await probeGpuLosses(
    gpu,
    model,
    lora ?? gradRankHandle,
    probeIn,
    probeTgt,
    lossChunk,
  );
  const drift = Math.abs(gpuLoss - refLoss);
  console.log(
    `Parity probe: reference ${refLoss.toFixed(4)} vs GPU ${gpuLoss.toFixed(4)} (|Δ|=${
      drift.toExponential(1)
    })`,
  );
  if (drift > 1e-3 + 1e-3 * Math.abs(refLoss)) die("parity probe failed");
  if (flags.has("recompute") && gpu.regionCount() === 0) {
    // Matches how --loss-chunk refuses an architecture without forwardToReadout
    // (lossChunkModelError in src/train/loss.ts): the flag would otherwise print
    // "recompute on" and change nothing.
    die(
      `--recompute needs an architecture whose forward calls checkpoint(); ${arch.name} does not`,
    );
  }
  if (fusedLoss !== null) {
    const fdrift = Math.abs(fusedLoss - gpuLoss);
    console.log(
      `Chunked-loss probe: dense ${gpuLoss.toFixed(4)} vs chunked ${fusedLoss.toFixed(4)} (|Δ|=${
        fdrift.toExponential(1)
      })`,
    );
    if (fdrift > 1e-3 + 1e-3 * Math.abs(gpuLoss)) die("chunked/dense loss probe failed");
  }

  // Issue #145: eval-loss's fixed windows, scored on the live weights every
  // --eval-every steps, so `[eval @ N]` equals eval-loss on the checkpoint of
  // step N. The held-out file a split wrote (tokenize/pretrain --holdout) when
  // there is one, else the tail of the training stream, as eval-loss's default.
  // A resumed run's baseline (#146) scores the same windows, so the baseline and
  // these scores read as one series.
  const split = holdoutPath(srcPath);
  const heldOutData = existsSync(split) ? split : srcPath;
  const heldOutWindows: HeldOutWindows = {
    ...HELD_OUT_DEFAULTS,
    seqLen,
    holdout: heldOutData === split ? 1 : HELD_OUT_DEFAULTS.holdout,
  };
  let heldOut: TokenSource | null = null;
  if (evalEvery > 0 || resumePath) {
    heldOut = heldOutData === split ? await diskTokenSource(split, tokenBytes(cfg.vocabSize)) : src;
  }
  let scoreHeldOut: ((step: number) => Promise<void>) | undefined;
  if (evalEvery > 0 && heldOut) {
    const data = heldOutData;
    const w = heldOutWindows;
    const starts = heldOutStarts(heldOut.length, w);
    if (typeof starts === "string") die(`--eval-every: ${data}: ${starts}`);
    const lo = heldOutFrom(heldOut.length, w.holdout);
    assertCorpusFitsVocab(heldOut, cfg.vocabSize, data, { from: lo });
    const scored = heldOut;
    console.log(
      `Held-out eval every ${evalEvery} steps: ${w.windows} x ${seqLen} tok of ${data} ` +
        `(${holdoutKind(w.holdout)}, seed ${w.seed})`,
    );
    scoreHeldOut = async (step) => {
      // The backend is installed by the training loop, and stays so.
      const loss = mean(await scoreWindows(gpu, model, scored, starts, seqLen, lossChunk));
      console.log(formatEvalLine({
        step,
        baseline: false,
        loss,
        ...w,
        kind: holdoutKind(w.holdout),
        file: outPath,
        data,
        regionTokens: scored.length - lo,
      }));
    };
  }
  if (resumePath && heldOut) {
    // The file's own step, as eval-loss --json reports it, so a later eval of
    // the same file lands beside this score; --start-step without a record.
    const fileStep = recorded?.step ?? startStep;
    await printBaseline(
      gpu,
      model,
      heldOut,
      heldOutData,
      resumePath,
      fileStep,
      heldOutWindows,
      lossChunk,
    );
  }

  const groups = lora ? lora.groups : model.paramGroups();
  const opt = gradRankHandle
    ? new GradRankGpu(gpu, model, gradRankHandle, {
      lr: muonLr,
      aux: { lr: auxLr, weightDecay: 0.0, clip: 1.0 },
      seqLen,
      startStep: firstStep,
      seed: 4321,
    })
    : new MuonGpu(gpu, groups.muon, groups.aux, {
      lr: muonLr,
      momentum: 0.95,
      aux: { lr: auxLr, weightDecay: 0.0, clip: 1.0 },
    });
  const fullOpt = opt instanceof MuonGpu ? opt : null;
  // Restore optimizer state (Muon momentum + Adam moments + step) if a sidecar
  // sits next to the resume checkpoint: a warm resume instead of a cold restart.
  // Absent (e.g. a weights-only checkpoint) -> cold optimizer, exactly as before.
  if (resumePath && gradRankHandle) {
    console.log(
      "--grad-rank: ignoring any optimizer state (no full-set sidecar for projected spaces)",
    );
  } else if (resumePath && lora) {
    // The sidecar beside a checkpoint holds moments for the FULL parameter set,
    // and this run trains 392 adapters instead. Beyond the count mismatch, a
    // resumed LoRA run re-initializes A from the seed and B to zero while their
    // learned product is already folded into the base, so those moments describe
    // a parameterization that no longer exists. Cold both ways: see below for
    // why no sidecar is written either.
    console.log(`--lora-rank: ignoring any optimizer state (it belongs to the full parameter set)`);
  } else if (resumePath && !flags.has("coldOpt")) {
    const optPath = `${resumePath}.optstate`;
    if (await fileExists(optPath)) {
      if (!fullOpt) throw new Error("optimizer state import requires the full Muon optimizer");
      fullOpt.importState(await readOptStateFile(optPath));
      console.log(`Resumed optimizer state from ${optPath}`);
    } else {
      console.log(`No optimizer state at ${optPath}; optimizer cold-starts (momentum re-warms)`);
    }
  } else if (resumePath) {
    console.log(`--cold-optimizer: ignoring any optimizer state (momentum from another objective)`);
  }
  // WSD over the FULL run (0..steps); on resume we offset into it so the LR
  // continues rather than re-warming. 10% warmup / 20% cooldown, floor 0.1.
  const fullSchedule = wsdSchedule({
    warmupSteps: Math.max(1, Math.round(steps * 0.1)),
    stableSteps: Math.max(0, steps - Math.round(steps * 0.1) - Math.round(steps * 0.2)),
    cooldownSteps: Math.max(1, Math.round(steps * 0.2)),
    minScale: 0.1,
  });
  const schedule = (localStep: number) => fullSchedule(firstStep + localStep);
  console.log(
    `Schedule: muon lr ${muonLr}, aux lr ${auxLr}, WSD warmup ${
      Math.round(steps * 0.1)
    } / cooldown ${Math.round(steps * 0.2)} steps, quant ${quant}, reclaim ${
      flags.has("reclaim") ? "on" : "off"
    }, loss ${
      lossChunk > 0
        ? `chunked x${lossChunk} (${Math.ceil(cfg.vocabSize / lossChunk)} spans)`
        : "dense"
    }, recompute ${flags.has("recompute") ? "on" : "off"}, ${
      loraRank > 0
        ? `lora r${loraRank} a${loraAlpha} (adapters train at aux lr; muon lr is inert)`
        : gradRank > 0
        ? `grad-rank r${gradRank} refit ${gradRefitEvery}`
        : "full fine-tune"
    }`,
  );

  // WSD decay-phase instruct injection (MiniCPM/Xmodel-2 trick): from the cooldown
  // start, draw injectFrac of micro-batches from a second .tokens stream (instruct
  // data encoded with THIS tokenizer). Off unless --inject is given; the file was
  // opened and its window count checked before the GPU was requested.
  const injectFrac = flags.get("injectFrac") ? Number(flags.get("injectFrac")) : 0;
  const cooldownStart = steps - Math.round(steps * 0.2);
  const injectFrom = flags.get("injectFrom") ? Number(flags.get("injectFrom")) : cooldownStart;
  if (injectPath && injectSource) {
    assertCorpusFitsVocab(injectSource, cfg.vocabSize, injectPath);
    console.log(
      `Inject: ${injectPath} (${(injectSource.length / 1e6).toFixed(1)}M tokens), ` +
        `frac ${injectFrac} from step ${injectFrom}`,
    );
  }

  // BASE model export: no chat template (there are no turns yet). The tokenizer
  // still carries the reserved specials, so the instruct stage inherits them.
  // An SFT stage passes --template (the .template.txt `chat-corpus` wrote
  // beside its corpus), which embeds that Jinja template in the GGUF so
  // llama.cpp renders turns exactly the way the model was trained on them.
  // Write atomically (tmp + rename) so a crash mid-write can't corrupt the
  // checkpoint a multi-week run resumes from.
  const chatTemplate = templatePath
    ? await readFileText(templatePath).catch(() => die(`cannot read --template ${templatePath}`))
    : undefined;
  if (chatTemplate) console.log(`Chat template: ${templatePath} (embedded in every export)`);
  const optStatePath = `${outPath}.optstate`;
  // Fold the adapters in, serialize an ordinary dense checkpoint, fold them back
  // out. Every checkpoint this run writes loads in llama.cpp with no adapter
  // file beside it, and the run keeps training from where it was. The writer
  // holds its own copy of every tensor's bytes (serialize copies), so the file
  // can be written after the unmerge.
  const exportWriter = (q: QuantName, step: number): GGUFWriter => {
    lora?.merge();
    try {
      return arch.exportGGUF(model, tok.export(), cfg, {
        quant: q,
        name,
        chatTemplate,
        run: { ...runBase, step },
      });
    } finally {
      lora?.unmerge(); // an export that throws must not leave the fold applied
    }
  };
  const fs = await import("node:fs");
  // The step reaches the export so each checkpoint records the run's schedule.
  // LoRA and --grad-rank write no sidecar (and a rewrite removes a stale one).
  const noSidecar = lora !== null || gradRankHandle !== null;
  const writeCheckpointTmp = (step: number) =>
    writeCheckpointTmpShared(
      outPath,
      optStatePath,
      (q) => exportWriter(q, step),
      quant,
      noSidecar,
      fullOpt,
      step,
    );
  const commitCheckpoint = (after: () => void = () => {}): void =>
    commitCheckpointShared(outPath, optStatePath, noSidecar, after);
  // Opt-in wall-clock cadence, so what an interruption costs is bounded in
  // minutes rather than in steps. Both can be on; either one fires a write.
  const ckptEveryMs = v.has("checkpoint-every-minutes")
    ? v.num("checkpoint-every-minutes") * 60_000
    : undefined;
  if (ckptEveryMs !== undefined && !(ckptEveryMs > 0)) {
    die("--checkpoint-every-minutes must be greater than 0");
  }

  // Peak resident GPU storage-buffer memory (pool + optimizer state). Both only
  // grow, so this is the peak, and the headroom-to-ceiling signal for sizing the
  // next run on a fixed-memory box.
  const mem = () => formatMem(gpu.residentBytes());

  const losses: number[] = [];
  let lastLoss = 0;
  const t0 = Date.now();
  stop.training = true;
  // TEST-ONLY: tests/pretrain-sigint.ts sets GGUF_TRAINER_TEST_HOLD_START=1 to
  // have a stop request in place before the first step, which a one-step run
  // then meets on its last step. Bounded, so a regression fails the test instead
  // of hanging it. Inert without the variable; nothing else sets it.
  if (process.env.GGUF_TRAINER_TEST_HOLD_START === "1") {
    console.log("test hold: waiting for a stop request before the first step");
    const until = Date.now() + 60_000;
    while (!stop.requested) {
      if (Date.now() > until) throw new Error("test hold expired: no stop request arrived");
      await new Promise((resolve) => setTimeout(resolve, 10));
    }
  }
  // The steps this process trains: global steps `steps - loopSteps` to `steps - 1`.
  // The summary's tok/s and the manifest's rate are measured over them.
  const loopSteps = steps - firstStep;
  await trainLMGpuResident(model, gpu, {
    tokens: src,
    supervised,
    seqLen,
    steps: loopSteps,
    batchPerStep: batch,
    optimizer: opt,
    schedule,
    injectSource,
    injectFrac,
    injectFromStep: Math.max(0, injectFrom - firstStep), // trainer step is local to this segment
    // --reclaim: recycle each micro-batch's activations at the micro-batch
    // boundary so batch>=2 fits at long context (e.g. Phase B seqLen 8192, where
    // it otherwise OOMs). Off unless asked; one GPU fence/micro-batch of overhead.
    reclaimTransients: flags.has("reclaim"),
    lossChunk,
    logEvery: Math.max(1, Math.round(steps / 100)),
    // Each step draws its windows from (TRAIN_SEEDS.batches, global step), so a
    // resumed run sees the data the uninterrupted run would have.
    seed: TRAIN_SEEDS.batches,
    startStep: firstStep,
    checkpointEvery: ckptEvery,
    checkpointEveryMs: ckptEveryMs,
    evalEvery,
    // A score carries the step of the file that holds its weights: a periodic
    // checkpoint records its own step, and --out records the step count.
    onEval: scoreHeldOut &&
      ((localStep) =>
        scoreHeldOut(firstStep + localStep === steps - 1 ? steps : firstStep + localStep)),
    shouldStop: () => stop.requested,
    onCheckpoint: async (localStep, stopping) => {
      // TEST-ONLY: tests/pretrain-sigint.ts sets GGUF_TRAINER_TEST_HOLD_STOP=1 so
      // that a stop request does not reach the checkpoint, and its second SIGINT
      // is certain to land first. Bounded, so a regression fails the test instead
      // of hanging it. Inert without the variable; nothing else sets it.
      if (stop.requested && process.env.GGUF_TRAINER_TEST_HOLD_STOP === "1") {
        await new Promise((resolve) => setTimeout(resolve, 60_000));
        throw new Error("test hold expired: the second SIGINT never ended the run");
      }
      const step = firstStep + localStep;
      // TEST-ONLY: tests/pretrain-sigint.ts sets GGUF_TRAINER_TEST_HOLD_CKPT=<step>
      // to have a stop request arrive during that step's scheduled checkpoint,
      // after the step's own stop check: the window where a request on the last
      // step, or just before it, used to be mistaken for a stop. Bounded, so a
      // regression fails the test instead of hanging it. Inert without it.
      if (process.env.GGUF_TRAINER_TEST_HOLD_CKPT === String(step)) {
        console.log(`test hold: waiting for a stop request at the checkpoint of step ${step}`);
        const until = Date.now() + 60_000;
        while (!stop.requested) {
          if (Date.now() > until) throw new Error("test hold expired: no stop request arrived");
          await new Promise((resolve) => setTimeout(resolve, 10));
        }
      }
      const { bytes, optBytes } = await writeCheckpointTmp(step);
      commitCheckpoint(() => {
        // The canonical --out path is overwritten every time, so a finished run
        // leaves one checkpoint and nothing to choose between. Copy the file the
        // export just wrote rather than serializing the model twice.
        if (v.bool("keep-checkpoints")) {
          fs.copyFileSync(outPath, stepCheckpointPath(outPath, step));
        }
        const el = (Date.now() - t0) / 1000;
        const rate = localStep / Math.max(1, el);
        console.log(formatCkptLine({
          step,
          file: basename(outPath),
          bytes,
          optBytes: lora ? "lora" : gradRankHandle ? "grad-rank" : optBytes,
          loss: lastLoss,
          rate,
          etaSec: (steps - step) / rate,
          mem: gpu.residentBytes(),
        }));
        // Only the checkpoint the loop stops on: a request that arrived during a
        // scheduled one is acted on at the next step, or, with no step to go
        // or only the last one, not at all (the last-step rule).
        if (stopping) stop.savedAt = step;
      });
    },
    onLog: (localStep, loss, run) => {
      const step = firstStep + localStep;
      losses.push(loss);
      lastLoss = loss;
      const el = (Date.now() - t0) / 1000;
      const rate = localStep / Math.max(1, el);
      console.log(formatStepLine(step, loss, rate, el, (steps - step) / rate, {
        tokPerSec: rate * batch * seqLen, // invariant 5: tokens = steps x batch x seq-len
        gradNorm: run.auxGradNorm,
        mem: gpu.residentBytes(),
      }));
    },
  });
  src.close();
  if (heldOut !== src) heldOut?.close();
  injectSource?.close();
  // Recorded in the run manifest when the run ends or stops on a checkpoint, for a
  // later --dry-run --rate-from: the same mean the --json result reports.
  // The rate of the global steps this process trained, from its first step up to
  // `toStep` (not included), at the summary's formula: a stop counts the step it
  // saved after.
  const recordRate = (toStep: number, seconds: number) => {
    const fromStep = steps - loopSteps;
    const recorded = noteRate({
      tokensPerSecond: ((toStep - fromStep) * tokensPerStep) / Math.max(1, seconds),
      fromStep,
      toStep,
      seconds,
      ended: new Date().toISOString(),
      key: rateKey(arch, cfg, {
        seqLen,
        batch,
        lossChunk,
        reclaim: flags.has("reclaim"),
        recompute: flags.has("recompute"),
        loraRank,
        gradRank,
      }),
    });
    if (!recorded) {
      console.log(
        `No rate recorded: steps ${fromStep} to ${toStep} in ${seconds} s is not a rate.`,
      );
    }
  };
  if (stop.savedAt !== null) {
    recordRate(stop.savedAt + 1, (Date.now() - t0) / 1000);
    stop.dispose();
    console.log(
      `Stopped on request after step ${stop.savedAt}. Resume with --resume ${outPath} ` +
        `--start-step ${stop.savedAt} and the same --steps.`,
    );
    throw new Error(
      `stopped on request after step ${stop.savedAt} of ${steps}; its checkpoint is saved`,
    );
  }
  if (stop.requested) {
    // Asked to stop on the last step, or after it: there is nothing left to
    // resume, so the run ends as usual rather than on a checkpoint that would
    // have a resume retrain its last step and skip the sample and the export.
    console.log(
      `The run had already reached its last step (${steps - 1}), so it finishes as usual: ` +
        `the sample and the final export, then exit 0. A second stop request exits at once.`,
    );
  }
  stop.trainingDone = true;
  // Training is over, and the sample below is inference: no backward, so a
  // recompute boundary per layer per token buys nothing and costs a submit.
  setCheckpointing(false);
  let summary = {
    firstLoss: null as number | null,
    lastLoss: null as number | null,
    seconds: 0,
    tokensPerSecond: 0,
  };
  {
    const el = (Date.now() - t0) / 1000;
    const tokPerSec = (loopSteps * tokensPerStep) / Math.max(1, el);
    const trend = lossTrend(losses);
    const lossPart = trend
      ? `loss ${trend.first.toFixed(3)} -> ${trend.last.toFixed(3)} ` +
        `(mean of first/last ${trend.window})`
      : "no logged losses";
    console.log(
      `\nTraining: ${lossPart} in ${(el / 60).toFixed(1)}min, ` +
        `${tokPerSec.toFixed(0)} tok/s, peak ${mem()}`,
    );
    summary = {
      firstLoss: trend?.first ?? null,
      lastLoss: trend?.last ?? null,
      seconds: el,
      tokensPerSecond: tokPerSec,
    };
  }

  console.log(`\nSample:\n${await generateGpu(gpu, model, tok, SAMPLE_PROMPTS, 60)}`);

  const { bytes, optBytes } = await writeCheckpointTmp(steps);
  commitCheckpoint();
  // Checked against the file on disk, not the writer that produced it.
  const g = await readGGUFFileHeader(outPath);
  const wroteArch = g.metadata.get("general.architecture");
  if (wroteArch !== arch.name) die(`exported arch ${wroteArch} != ${arch.name}`);
  recordRate(steps, summary.seconds);
  console.log(
    `\nWrote ${outPath} (${(bytes / 1e6).toFixed(0)} MB, ${g.tensors.length} tensors, ` +
      `${arch.name} ✓, ctx ${cfg.maxSeq})${
        lora || gradRankHandle
          ? ""
          : ` + ${basename(optStatePath)} (${(optBytes / 1e6).toFixed(0)} MB)`
      }. Next stage resumes with --resume.`,
  );
  if (v.bool("json")) {
    writeJsonLine({
      type: "result",
      mode,
      out: outPath,
      step: steps,
      bytes,
      optstateBytes: lora || gradRankHandle ? null : optBytes,
      ...summary,
    });
  }

  // Companion run script + optional deployment-quant copies, so the step after
  // a run is copy-paste and the model can be tried at deploy precision without
  // re-training. Enc is reused for the small text write.
  const enc = new TextEncoder();
  const base = basename(outPath);
  const runScriptPath = `${outPath}.run.sh`;
  await writeFileBytes(runScriptPath, enc.encode(llamaRunScript(base, cfg)));
  console.log(`Wrote ${basename(runScriptPath)} (run with: bash ${runScriptPath})`);
  for (const eq of exportQuants) {
    if (eq === quant) continue; // already the main artifact
    const variantPath = outPath.replace(/\.gguf$/i, `.${eq.toUpperCase()}.gguf`);
    // Same fold as the main artifact: a quant variant is not a different model.
    const vb = await writeGGUFFile(variantPath, exportWriter(eq, steps));
    console.log(
      `Wrote ${basename(variantPath)} (${(vb / 1e6).toFixed(0)} MB, ${eq})`,
    );
  }
  stop.dispose();
  console.log(`=== ${mode} complete ===`);
}

const SHARED_FLAGS: Flag[] = [
  {
    name: "dry-run",
    type: "boolean",
    describe:
      "check the run without training: data, resume, buffers, memory, disk and the plan, one line each; exit 1 if any check fails. With --json, stdout gets one preflight object with every check",
  },
  {
    name: "bench-report",
    type: "string",
    placeholder: "FILE",
    describe:
      "with --dry-run: `bench --suite shapes --json` output, for the measured rate (an ETA) and memory of this shape",
  },
  {
    name: "rate-from",
    type: "string",
    placeholder: "FILE[,FILE]",
    describe:
      "with --dry-run: run manifests (<out>.run.json), comma-separated; the ETA uses the newest finished run in them on this adapter with the same shape, --batch, --seq-len, --loss-chunk, --reclaim, --recompute, --lora-rank and --grad-rank, before the --bench-report row",
  },
  {
    name: "json",
    type: "boolean",
    describe:
      "write one JSON object per line to stdout: each step and checkpoint, then the result; the text goes to stderr",
  },
  {
    name: "arch",
    type: "string",
    default: DEFAULT_ARCH,
    choices: archNames(),
    describe: "model architecture; ignored when --resume gives one. See `archs`",
  },
  {
    name: "data",
    type: "string",
    placeholder: "PATH[,PATH]",
    path: "file-in",
    required: true,
    describe:
      "training data: a .tokens file from `tokenize`/`chat-corpus`, or raw .txt corpus part(s), comma-separated; every raw part must be .txt",
  },
  {
    name: "out",
    type: "string",
    placeholder: "PATH",
    path: "file-out",
    required: true,
    describe: "where to write the GGUF (checkpoints overwrite it in place)",
  },
  {
    name: "steps",
    type: "number",
    required: true,
    describe: "optimizer steps to run; tokens seen = steps x batch x seq-len",
  },
  { name: "hidden", type: "number", default: 512, describe: "embedding width" },
  { name: "layers", type: "number", default: 6, describe: "transformer blocks" },
  { name: "head-dim", type: "number", default: 64, describe: "attention head dimension" },
  {
    name: "seq-len",
    type: "number",
    default: 1024,
    describe: "tokens per sequence during training",
  },
  {
    name: "max-seq",
    type: "number",
    placeholder: "N",
    describe: "context length declared in the GGUF (default: max(8192, seq-len))",
  },
  {
    name: "batch",
    type: "number",
    default: 8,
    describe: "sequences per step (gradient accumulation)",
  },
  {
    name: "lr",
    type: "number",
    default: 0.01,
    describe: "Muon learning rate for the matmuls; 0.01 is the proven stable peak, 0.02 diverged",
  },
  {
    name: "aux-lr",
    type: "number",
    default: 3e-3,
    describe: "AdamW learning rate for norms and embeddings",
  },
  {
    name: "resume",
    type: "string",
    placeholder: "PATH",
    path: "file-in",
    describe:
      "continue from an existing GGUF checkpoint; its architecture must match the flags above",
  },
  {
    name: "cold-optimizer",
    type: "boolean",
    describe: "ignore the resumed checkpoint's .optstate sidecar and start the optimizer fresh",
  },
  {
    name: "start-step",
    type: "number",
    default: 0,
    describe:
      "continue the run from the checkpoint printed as [ckpt @ N]: it trains on from step N + 1, on the recorded LR schedule; 0 starts a new schedule from these weights",
  },
  {
    name: "checkpoint-every",
    type: "number",
    placeholder: "N",
    describe: "write the GGUF every N steps (default: min(1000, steps/20))",
  },
  {
    name: "checkpoint-every-minutes",
    type: "number",
    placeholder: "MIN",
    describe: "also write it whenever this many minutes have passed since the last one",
  },
  {
    name: "eval-every",
    type: "number",
    placeholder: "N",
    describe:
      "score eval-loss's fixed held-out windows every N steps (and on the last); the <data>.holdout.tokens split when present, else the data's last 1%",
  },
  {
    name: "keep-checkpoints",
    type: "boolean",
    describe: "also keep each checkpoint under its own step number, for picking between them later",
  },
  {
    name: "checkpoint-precision",
    type: "string",
    placeholder: "f32|f16",
    default: "f32",
    choices: ["f32", "f16"],
    describe: "checkpoint storage precision; f32 resumes losslessly",
  },
  {
    name: "export-quants",
    type: "string",
    placeholder: "LIST",
    describe: "also write deployment copies at the final export, e.g. q8_0,q4_0",
  },
  {
    name: "name",
    type: "string",
    placeholder: "STR",
    describe: "general.name in the exported GGUF",
  },
  {
    name: "reclaim",
    type: "boolean",
    describe:
      "free each micro-batch's activations at the micro-batch boundary: 5.6x less peak GPU memory for 23% less throughput (measured), and the way to fit batch>=2 at long context on a small GPU",
  },
  {
    name: "lora-rank",
    type: "number",
    placeholder: "N",
    default: 0,
    describe:
      "train rank-N LoRA adapters on the hidden projections and freeze everything else, including the embeddings, norms and readout, instead of full fine-tuning (0 = full). Adapters train at --aux-lr and are merged into the weights on export, so the GGUF stays an ordinary dense checkpoint",
  },
  {
    name: "lora-alpha",
    type: "number",
    placeholder: "A",
    default: 16,
    describe: "LoRA scaling numerator; the update is (alpha/rank) * B*A",
  },
  {
    name: "grad-rank",
    type: "number",
    placeholder: "N",
    default: 0,
    describe:
      "train the hidden projections through a rank-N activation-fitted gradient basis and update the dense weights in that basis (0 = full fine-tune; mutually exclusive with --lora-rank)",
  },
  {
    name: "grad-refit-every",
    type: "number",
    placeholder: "N",
    default: 8,
    describe:
      "steps between --grad-rank activation-basis refits; the first step of each segment refits",
  },
  {
    name: "recompute",
    type: "boolean",
    describe:
      "recompute each layer's activations in backward instead of keeping them: much less activation memory for one extra forward pass (gradient checkpointing; named --recompute because a checkpoint here is a saved GGUF)",
  },
  {
    name: "loss-chunk",
    type: "number",
    placeholder: "N",
    default: 0,
    describe:
      "stream the readout+cross-entropy in vocab chunks of N instead of materializing [seq-len, vocab] logits: the way past the storage-buffer binding limit at a large vocab (0 = dense path)",
  },
];

const INJECT_FLAGS: Flag[] = [
  {
    name: "inject",
    type: "string",
    placeholder: "PATH",
    path: "file-in",
    describe:
      "second .tokens stream to mix in during the LR cooldown (the MiniCPM decay-phase trick)",
  },
  {
    name: "inject-fraction",
    type: "number",
    placeholder: "F",
    describe: "fraction of micro-batches drawn from --inject (0 to 1)",
  },
  {
    name: "inject-from-step",
    type: "number",
    placeholder: "N",
    describe: "step to start injecting at (default: the cooldown start)",
  },
];

const HOLDOUT_FLAG: Flag = {
  name: "holdout",
  type: "number",
  default: 0,
  placeholder: "P",
  describe:
    "raw .txt input only: percent of the stream (not a fraction) to move into <stem>.holdout.tokens and leave out of training, for eval-loss --holdout 1; 0 = no split",
};

const STOP_DETAILS = `Ctrl+C (SIGINT) stops the run cleanly: it finishes the current step, writes a
checkpoint the same way a scheduled one is written, prints its [ckpt @ N] line and exits
with code 2. Resume with --resume <out> --start-step N and the same --steps: it trains on
from step N + 1 and ends where the uninterrupted run would have. A request during the first
step of a new run is acted on after step 1, since --start-step 0 starts a new schedule and
could not continue a checkpoint after step 0. A stop that
lands on the last step, or after it, finishes the run as usual (sample, final export,
exit 0), since nothing is left to resume. A second Ctrl+C exits at once and keeps the last
checkpoint that was fully written. Before training starts, a stop exits at once.

The same works without a signal, on every OS (Windows has no signals between processes):
set ${STOP_FILE_ENV}=<path> to a file that does not exist yet. Creating that file is the
first Ctrl+C; writing "now" into it is the second. It is checked every 250 ms. A stop file
already there at start is a stop when it is newer than the run (exit 2, nothing to save)
and a leftover when it is older (exit 1).`;

export const pretrainCommand: Command = {
  name: "pretrain",
  group: "train",
  gpu: true,
  summary: "Train a base model from scratch, or continue one with --resume.",
  details: `Full-sequence next-token loss on unlabeled text. Every token is a target.

Raw .txt input may be one file or comma-separated parts. Each part is read separately;
comma-separated parts must all be .txt files; mixed .tokens and text lists are refused.
derived .tokens and .tokenizer.json files use the first part's stem. The inline tokenizer
reserves CURRICULUM_SPECIALS. --holdout P moves the last P percent of that stream into
<stem>.holdout.tokens before training, as tokenize --holdout does.

To CONTINUE an existing model (for example the published Minueza-3-95M-Base), pass --resume
and repeat that checkpoint's architecture flags exactly; a mismatch aborts before any
compute with the field that differs. Every checkpoint records its run schedule under
gguf_trainer.run.*; a continuation refuses a different --steps, --start-step, --lr or
--aux-lr before any compute. An unfinished run resumed without --start-step prints the exact
flags that continue it; --start-step 0 starts a new schedule from these weights, and a
finished run starts one without the flag. A checkpoint written after the last step is a
finished run: it holds every step. A mode change on a continuation or an unfinished
resume is refused, and a tokenizer fingerprint mismatch is refused before the GPU adapter.
Put the checkpoint's .optstate sidecar next to it and the optimizer resumes warm.

The run writes its GGUF every --checkpoint-every steps, atomically, so an interrupted run
always leaves a loadable model plus an .optstate to resume from. Add
--checkpoint-every-minutes to write on wall clock as well, which is the cadence to set when
you care about how much work an interruption costs rather than how many steps it costs.

${STOP_DETAILS}`,
  examples: [
    "pretrain --data corpus.tokens --out model.gguf --steps 20000 --hidden 640 --layers 12",
    "pretrain --data more.tokens --out continued.gguf --steps 5000 --hidden 640 --layers 12 --resume Minueza-3-95M-Base.F32.gguf",
    "pretrain --dry-run --data corpus.tokens --out model.gguf --steps 20000 --hidden 640 --layers 12 --bench-report shapes.json",
  ],
  flags: [...SHARED_FLAGS, ...mergedArchFlags().flags, ...INJECT_FLAGS, HOLDOUT_FLAG],
  run: (v) => withJsonLines(v.bool("json"), progressObject, () => run(v, "pretrain")),
};

export const finetuneCommand: Command = {
  name: "finetune",
  group: "train",
  gpu: true,
  summary: "Fine-tune a checkpoint on chat data, supervising only the assistant turns.",
  details: `The same training loop as \`pretrain\`, with two differences that make it SFT:
--mask restricts the loss to assistant turns, and --template embeds the chat template in
the exported GGUF so llama.cpp renders turns the way the model was trained on them. Both
files come from \`chat-corpus\`.

--resume is required: fine-tuning starts from a base model. A new fine-tune cold-starts by
default; a continuation of the same fine-tune loads its .optstate sidecar unless
--cold-optimizer is passed (a new schedule via --start-step 0 stays cold).

Use a learning rate around a tenth of the pretraining peak: SFT nudges a base model, it
does not reshape it.

${STOP_DETAILS}`,
  examples: [
    "finetune --data chat.tokens --mask chat.mask --template chat.template.txt --resume base.gguf --out instruct.gguf --steps 300 --lr 0.001 --hidden 640 --layers 12",
  ],
  flags: [
    ...SHARED_FLAGS,
    ...mergedArchFlags().flags,
    {
      name: "mask",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "assistant-only supervision mask from `chat-corpus` (this is what makes it SFT)",
    },
    {
      name: "template",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe:
        "chat template to embed in the exported GGUF (the .template.txt from `chat-corpus`)",
    },
  ],
  run: (v) => withJsonLines(v.bool("json"), progressObject, () => run(v, "finetune")),
};
