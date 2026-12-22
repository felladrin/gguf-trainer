// Held-out validation loss for a pretrain checkpoint: the trend signal the
// per-step training loss can't give you (that's a single noisy batch) and the
// parity probe was never meant to be (it's a 16-token trust gate at init).
//
// Scores a GGUF checkpoint on a FIXED, seeded set of windows drawn from a token
// stream: same seed -> same windows every run, so the mean loss is directly
// comparable across checkpoints. Forward-only, on the GPU, using the trainer's
// own model: the exact proven pattern of the pretrain parity probe, so it never
// touches the running trainer. It is safe to run against a checkpoint a live run
// is still writing, because every checkpoint is written atomically.
//
// --holdout scores only the LAST fraction of the stream. Against the training
// corpus that is an in-distribution slice: the trend is honest, the absolute
// number is optimistic, because the model has seen those tokens. Pass a SEPARATE
// .tokens file with --holdout 1 for a true generalization number, such as the
// <prefix>.holdout.tokens that `tokenize --holdout` writes.
//
// Keep --seed fixed across checkpoints. That is what makes the curve comparable.
//
// Watch a live run's curve (a new number as each checkpoint lands):
//   while true; do
//     bun cli.ts eval-loss --model out/base.gguf --data data/blend.tokens --windows 64
//     sleep 600
//   done

import { basename } from "node:path";
import { loadModelFromGGUFFile } from "../export/load-gguf.ts";
import { readGGUFFileHeader } from "../gguf/gguf.ts";
import { readRunRecord } from "../train/run-record.ts";
import { freezeForScoring, lossChunkModelError, lossChunkValueError } from "../train/loss.ts";
import { heldOutFrom, heldOutStarts, holdoutKind, mean, scoreWindows } from "../eval/held-out.ts";
import { formatScore } from "../train/progress.ts";
import {
  assertCorpusFitsVocab,
  checkTokenFileWidth,
  diskTokenSource,
  tokenBytes,
} from "../data/tokens.ts";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";
import { JSON_FLAG, withJsonOutput, writeJson } from "../cli/json-output.ts";
import { requireGPU } from "../backend/webgpu.ts";

function die(msg: string): never {
  throw new UsageError(msg);
}

function run(v: Values): Promise<void> {
  return withJsonOutput(v.bool("json"), () => evalLoss(v));
}

async function evalLoss(v: Values) {
  const modelPath = v.str("model");
  const tokensPath = v.str("data");
  const windows = v.num("windows");
  const seqLen = v.num("seq-len");
  const holdout = v.num("holdout");
  const seed = v.num("seed");
  if (!(holdout > 0 && holdout <= 1)) die(`--holdout must be in (0, 1], got ${holdout}`);
  const lossChunk = v.num("loss-chunk");
  // Before the checkpoint read: a typo'd width should not cost a multi-GB load.
  const badChunk = lossChunkValueError(lossChunk);
  if (badChunk) die(badChunk);

  const { model, cfg } = await loadModelFromGGUFFile(modelPath);
  // Scoring never runs backward, and a gradient buffer per parameter would be
  // allocated once and staged back to the host on every window.
  freezeForScoring(model);
  // Which checkpoint was scored: --out is overwritten at every save, so the
  // path alone does not say. Text output is unchanged; the JSON carries it.
  const record = readRunRecord(await readGGUFFileHeader(modelPath));
  if (record.kind === "invalid") console.log(`${record.message}; the result records no step`);
  const step = record.kind === "record" ? record.record.step : null;
  if (seqLen > cfg.maxSeq) die(`--seqLen ${seqLen} exceeds model ctx ${cfg.maxSeq}`);
  const badForModel = lossChunkModelError(lossChunk, cfg.vocabSize, cfg.arch, model);
  if (badForModel) die(badForModel);

  // Width only, which is all this command can check. It has a tokenizer, since
  // loadModelFromGGUFFile returns one, but a GGUF-derived export() is not guaranteed
  // equal to the json-derived one the stamp was written from: on export
  // token_type is assigned by the shape of the token text, and on import
  // specials are recovered from token_type in vocab order rather than from a
  // declared list, so a foreign base round-trips to a different `specials`. A
  // fingerprint gate here would refuse correct corpora. The width cannot:
  // bytesPerToken is a pure function of the vocab size both sides already agree
  // on, and it is exactly the mismatch assertCorpusFitsVocab catches only by
  // luck, when some low half of a 4-byte id happens to exceed the vocab.
  const width = await checkTokenFileWidth(tokensPath, tokenBytes(cfg.vocabSize));
  if (width.status === "mismatch") die(width.message);
  if (width.status === "unstamped") {
    console.log(
      `Token file: ${tokensPath} predates the .id stamp, so its id width cannot be checked ` +
        `against this checkpoint. Rebuild it to get the check.`,
    );
  }
  const src = await diskTokenSource(tokensPath, tokenBytes(cfg.vocabSize));
  // Held-out region: the last `holdout` fraction of the stream, through the
  // windows every scoring command shares (src/eval/held-out.ts).
  const lo = heldOutFrom(src.length, holdout);
  // FIXED windows: seeded once, so every checkpoint is scored on the same tokens.
  const starts = heldOutStarts(src.length, { windows, seqLen, holdout, seed });
  if (typeof starts === "string") die(starts);

  // Up front, not on whichever window happens to hold the bad id: the whole
  // score is meaningless if the corpus and the checkpoint disagree. Only over
  // [lo, length), which is exactly what gets scored, since every window start is
  // >= lo and every read ends by length. The command's own header describes a
  // watch loop re-running this every ten minutes against a live run's corpus,
  // and a full pass over a FineWeb-scale file each time would evict more cache
  // than it warms.
  const scanned = assertCorpusFitsVocab(src, cfg.vocabSize, tokensPath, { from: lo });
  console.log(
    `Corpus: ${(scanned / 1e6).toFixed(1)}M tokens in the scored region fit vocab ` +
      `${cfg.vocabSize} ✓`,
  );

  const gpu = await requireGPU("eval-loss");
  gpu.install();
  gpu.uploadParams(model.params());
  let losses: number[];
  try {
    losses = await scoreWindows(gpu, model, src, starts, seqLen, lossChunk);
  } finally {
    gpu.uninstall();
    src.close();
  }
  const loss = mean(losses);
  console.log(formatScore({
    loss,
    windows,
    seqLen,
    kind: holdoutKind(holdout),
    seed,
    file: basename(modelPath),
  }));
  if (v.bool("json")) {
    writeJson({
      model: modelPath,
      step,
      data: tokensPath,
      windows,
      seqLen,
      holdout,
      seed,
      lossChunk,
      region: holdout >= 1 ? "file" : "tail",
      // The region the windows are drawn from, and the target positions scored
      // in it: windows may overlap, so the second counts positions, not distinct tokens.
      regionTokens: scanned,
      scoredTokens: windows * seqLen,
      losses,
      loss,
      perplexity: Math.exp(loss),
    });
  }
}

export const evalLossCommand: Command = {
  name: "eval-loss",
  group: "evaluate",
  gpu: true,
  summary: "Held-out validation loss for a checkpoint, on a fixed set of windows.",
  details: `The trend signal the training loss cannot give you: per-step loss is one noisy batch,
this is a fixed, seeded sample of held-out windows, so the number is directly comparable
across checkpoints of the same run.

Keep --seed and --windows constant across checkpoints, or the curve is not a curve.

By default it scores the last 1% of the token stream. Against the training corpus that
region was still seen during training, so the trend is honest but the absolute value is
optimistic; pass a separate token file with --holdout 1 for a true generalization number,
such as the <prefix>.holdout.tokens that tokenize --holdout or raw-text pretrain --holdout
writes. Their --holdout is a percent; this one is a fraction of the file.`,
  examples: [
    "eval-loss --model model.gguf --data data/blend.tokens",
    "eval-loss --model model.gguf --data data/blend.holdout.tokens --holdout 1 --windows 128",
    "eval-loss --model model.gguf --data data/blend.holdout.tokens --holdout 1 --json",
  ],
  flags: [
    {
      name: "model",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the GGUF to score",
    },
    {
      name: "data",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: ".tokens file to sample windows from",
    },
    { name: "windows", type: "number", default: 64, describe: "how many windows to average" },
    {
      name: "seq-len",
      type: "number",
      default: 512,
      describe: "tokens per window; must fit the model's context",
    },
    {
      name: "holdout",
      type: "number",
      default: 0.01,
      describe: "evaluate only the last fraction of the stream (1 = the whole file)",
    },
    {
      name: "seed",
      type: "number",
      default: 1234,
      describe: "window-sampling seed; keep it fixed across checkpoints",
    },
    {
      name: "loss-chunk",
      type: "number",
      default: 0,
      placeholder: "N",
      describe:
        "stream the readout and the loss in vocab chunks of N instead of materializing [seq-len, vocab] logits: the way to score a large-vocab model at long context (0 = dense)",
    },
    JSON_FLAG,
  ],
  run: run,
};
