// Choose between two candidate corpora with a short run on each, before committing a day-long
// run to one. Both train the Tiny shape for the same capped number of tokens, with the same
// argv except --data and --out, and every kept checkpoint of both is scored on the same fixed
// windows of a separate held-out .tokens file: two held-out curves, and which is lower at the
// cap.

import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { requireGPU } from "../backend/webgpu.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";
import {
  assertCorpusFitsVocab,
  checkTokenFileId,
  diskTokenSource,
  tokenBytes,
  tokenizerFingerprint,
} from "../data/tokens.ts";
import { modelFromGGUF } from "../export/load-gguf.ts";
import { readGGUFFile } from "../gguf/gguf.ts";
import { readFileText, writeFileBytes } from "../io.ts";
import { mulberry32 } from "../model/autograd.ts";
import { BPETokenizer, type TokenizerData } from "../tokenizer/bpe.ts";
import { freezeForScoring, sequenceLoss } from "../train/loss.ts";
import { readRunRecord } from "../train/run-record.ts";

/** The app's Tiny size: two small layers, so a run takes minutes, not hours. */
export const AB_SHAPE = { hidden: 128, layers: 2, headDim: 32, seqLen: 128, batch: 2 };
/** The most tokens one candidate may train on. */
export const AB_MAX_TOKENS = 10_000_000;

/** The steps that cover `tokens` at the Tiny shape, or why `tokens` is refused. */
export function abSteps(tokens: number, points: number): number {
  if (!Number.isInteger(tokens) || tokens <= 0) {
    throw new UsageError(`--tokens must be a positive integer, got ${tokens}`);
  }
  if (tokens > AB_MAX_TOKENS) {
    throw new UsageError(
      `--tokens ${tokens} is over the cap of ${AB_MAX_TOKENS}: compare-corpora is a short run ` +
        `on each candidate. Train the corpus you pick with pretrain.`,
    );
  }
  if (!Number.isInteger(points) || points < 1) {
    throw new UsageError(`--points must be a positive integer, got ${points}`);
  }
  const steps = Math.ceil(tokens / (AB_SHAPE.batch * AB_SHAPE.seqLen));
  if (steps < points) {
    throw new UsageError(
      `--tokens ${tokens} is ${steps} steps at batch ${AB_SHAPE.batch} x seq-len ` +
        `${AB_SHAPE.seqLen}, fewer than --points ${points}`,
    );
  }
  return steps;
}

/** One candidate's pretrain argv: every flag is the same for both, except --data and --out. */
export function pretrainArgv(data: string, out: string, steps: number, every: number): string[] {
  return [
    "pretrain",
    "--data",
    data,
    "--out",
    out,
    "--steps",
    String(steps),
    "--hidden",
    String(AB_SHAPE.hidden),
    "--layers",
    String(AB_SHAPE.layers),
    "--head-dim",
    String(AB_SHAPE.headDim),
    "--seq-len",
    String(AB_SHAPE.seqLen),
    "--batch",
    String(AB_SHAPE.batch),
    "--checkpoint-every",
    String(every),
    "--keep-checkpoints",
  ];
}

export interface AbPoint {
  step: number;
  path: string;
  loss: number;
}

export interface AbResult {
  tokens: number;
  steps: number;
  shape: typeof AB_SHAPE;
  eval: { path: string; windows: number; seqLen: number; seed: number };
  tokenizer: string;
  candidates: { name: "a" | "b"; data: string; out: string; points: AbPoint[] }[];
  /** The candidate with the lower held-out loss at the cap, or "tie". */
  lower: "a" | "b" | "tie";
}

/** Which candidate is lower at the cap: the last point of each, which is the final export. */
export function lowerAtCap(a: AbPoint[], b: AbPoint[]): "a" | "b" | "tie" {
  const la = a.at(-1)!.loss;
  const lb = b.at(-1)!.loss;
  return la < lb ? "a" : lb < la ? "b" : "tie";
}

export function formatCompare(r: AbResult): string {
  const [a, b] = r.candidates;
  const steps = [...new Set([...a.points, ...b.points].map((p) => p.step))].sort((x, y) => x - y);
  const at = (pts: AbPoint[], s: number) => {
    const p = pts.find((q) => q.step === s);
    return p ? p.loss.toFixed(4) : "-";
  };
  const lines = [
    `held-out loss on ${r.eval.path} (${r.eval.windows} x ${r.eval.seqLen} tok, seed ${r.eval.seed})`,
    `a: ${a.data}`,
    `b: ${b.data}`,
    "",
    `${"step".padStart(8)}  ${"a".padStart(8)}  ${"b".padStart(8)}`,
    ...steps.map((s) =>
      `${String(s).padStart(8)}  ${at(a.points, s).padStart(8)}  ${at(b.points, s).padStart(8)}`
    ),
    "",
  ];
  const la = a.points.at(-1)!.loss;
  const lb = b.points.at(-1)!.loss;
  const cap = `at the cap (${r.steps} steps, ${r.tokens} tokens each)`;
  lines.push(
    r.lower === "tie"
      ? `${cap}: a and b tie at ${la.toFixed(4)}`
      : `${cap}: ${r.lower} is lower, ${Math.min(la, lb).toFixed(4)} against ${
        Math.max(la, lb).toFixed(4)
      }`,
  );
  return lines.join("\n");
}

/** The fingerprint pretrain records for a .tokens file: its sibling tokenizer's, as exported. */
async function candidateTokenizer(tokensPath: string): Promise<BPETokenizer> {
  if (!tokensPath.endsWith(".tokens")) {
    throw new UsageError(`${tokensPath} is not a .tokens file: run \`tokenize\` on it first`);
  }
  const jsonPath = tokensPath.replace(/\.tokens$/, ".tokenizer.json");
  const text = await readFileText(jsonPath).catch(
    unreadable(`no sibling tokenizer ${jsonPath} for ${tokensPath} (run \`tokenize\` first)`),
  );
  return BPETokenizer.fromData(JSON.parse(text) as TokenizerData);
}

/** Refuse a token file the tokenizer did not write, or one with no stamp to check. */
async function assertStamped(tokensPath: string, tok: BPETokenizer): Promise<void> {
  const verdict = await checkTokenFileId(
    tokensPath,
    tok.export(),
    tok.vocabSize,
    tokenBytes(tok.vocabSize),
  ).catch(unreadable(`cannot read ${tokensPath}`));
  if (verdict.status === "mismatch") throw new UsageError(verdict.message);
  if (verdict.status === "unstamped") {
    throw new UsageError(
      `${tokensPath} has no .id stamp, so nothing shows it shares the candidates' tokenizer. ` +
        `Rebuild it with \`tokenize\` to get one.`,
    );
  }
}

function pretrain(argv: string[]): Promise<void> {
  const cli = fileURLToPath(new URL("../../cli.ts", import.meta.url));
  return new Promise((done, fail) => {
    const child = spawn(process.execPath, ["--no-install", cli, ...argv], { stdio: "inherit" });
    child.on("error", fail);
    child.on(
      "close",
      (code) =>
        code === 0
          ? done()
          : fail(new Error(`pretrain on ${argv[2]} exited ${code}; its output is above`)),
    );
  });
}

async function run(v: Values) {
  const a = resolve(v.str("a"));
  const b = resolve(v.str("b"));
  const evalPath = resolve(v.str("eval"));
  const outDir = resolve(v.str("out-dir"));
  const tokens = v.num("tokens");
  const points = v.num("points");
  const windows = v.num("windows");
  const seed = v.num("seed");
  const steps = abSteps(tokens, points);
  // By device and inode, not by path: a symlink or a hard link is the same file under another name.
  const file = (p: string) => {
    const st = statSync(p, { throwIfNoEntry: false });
    if (!st) throw new UsageError(`cannot read ${p}`);
    return `${st.dev}:${st.ino}`;
  };
  if (file(a) === file(b)) throw new UsageError(`--a and --b are the same file, ${a}`);
  for (const [flag, path] of [["--a", a], ["--b", b]]) {
    if (file(evalPath) === file(path)) {
      throw new UsageError(
        `--eval ${evalPath} is also ${flag}: that candidate would be scored on its own training ` +
          `data. Pass a separate held-out .tokens file.`,
      );
    }
  }
  if (!Number.isInteger(windows) || windows < 1) {
    throw new UsageError(`--windows must be a positive integer, got ${windows}`);
  }

  // Every refusal before the first run, which takes minutes.
  const tokA = await candidateTokenizer(a);
  const tokB = await candidateTokenizer(b);
  const fingerprint = await tokenizerFingerprint(tokA.export());
  if (await tokenizerFingerprint(tokB.export()) !== fingerprint) {
    throw new UsageError(
      `${a} and ${b} were tokenized with different tokenizers, so their held-out losses ` +
        `measure different things. Retokenize one with the other's tokenizer.json.`,
    );
  }
  for (const p of [a, b, evalPath]) await assertStamped(p, tokA);
  const width = tokenBytes(tokA.vocabSize);
  for (const p of [a, b]) {
    const src = await diskTokenSource(p, width);
    src.close();
    if (src.length <= AB_SHAPE.seqLen + 1) {
      throw new UsageError(`${p} holds ${src.length} tokens, too few for one training window`);
    }
  }
  const names = ["a.gguf", "b.gguf", "compare.json"];
  const old = existsSync(outDir)
    ? readdirSync(outDir).filter((f) => names.includes(f) || /^[ab]-step\d+\.gguf$/.test(f))
    : [];
  if (old.length) {
    throw new UsageError(
      `--out-dir ${outDir} already holds ${old.join(", ")}: a new comparison would mix with ` +
        `them. Pick an empty folder.`,
    );
  }
  mkdirSync(outDir, { recursive: true });

  // Same windows for every checkpoint of both runs: eval-loss's draw, --holdout 1.
  const src = await diskTokenSource(evalPath, width);
  const hi = src.length - AB_SHAPE.seqLen - 1;
  if (hi <= 0) {
    src.close();
    throw new UsageError(`${evalPath} holds ${src.length} tokens, too few for one window`);
  }
  assertCorpusFitsVocab(src, tokA.vocabSize, evalPath);
  const rng = mulberry32(seed);
  const starts = Array.from({ length: windows }, () => Math.floor(rng() * hi));
  src.close();

  const every = Math.max(1, Math.floor(steps / points));
  const candidates: AbResult["candidates"] = [];
  for (const [name, data] of [["a", a], ["b", b]] as const) {
    const out = join(outDir, `${name}.gguf`);
    console.log(`compare-corpora: training ${name} on ${data}, ${steps} steps`);
    await pretrain(pretrainArgv(data, out, steps, every));
    candidates.push({ name, data, out, points: [] });
  }

  const evalSrc = await diskTokenSource(evalPath, width);
  try {
    for (const c of candidates) {
      const kept = readdirSync(outDir)
        .filter((f) => new RegExp(`^${c.name}-step\\d+\\.gguf$`).test(f))
        .map((f) => join(outDir, f));
      for (const path of [...kept, c.out]) {
        // The step and tokenizer from the read the weights come from.
        const file = await readGGUFFile(path).catch(unreadable(`cannot read ${path}`));
        const record = readRunRecord(file);
        if (record.kind !== "record" || record.record.tokenizer !== fingerprint) {
          throw new Error(`${path} is not a checkpoint of this comparison's ${c.name} run`);
        }
        const { model } = modelFromGGUF(file);
        freezeForScoring(model);
        const gpu = await requireGPU("compare-corpora");
        gpu.install();
        gpu.uploadParams(model.params());
        let sum = 0;
        try {
          for (const start of starts) {
            const loss = sequenceLoss(
              model,
              evalSrc.window(start, AB_SHAPE.seqLen),
              evalSrc.window(start + 1, AB_SHAPE.seqLen),
              0,
            );
            await gpu.sync([loss]);
            sum += loss.data[0];
          }
        } finally {
          gpu.uninstall();
          gpu.destroy();
        }
        c.points.push({ step: record.record.step, path, loss: sum / windows });
        console.error(`compare-corpora: ${basename(path)} step ${record.record.step}`);
      }
      c.points.sort((x, y) => x.step - y.step);
    }
  } finally {
    evalSrc.close();
  }

  const [ca, cb] = candidates;
  const result: AbResult = {
    tokens,
    steps,
    shape: AB_SHAPE,
    eval: { path: evalPath, windows, seqLen: AB_SHAPE.seqLen, seed },
    tokenizer: fingerprint,
    candidates,
    lower: lowerAtCap(ca.points, cb.points),
  };
  await writeFileBytes(
    join(outDir, "compare.json"),
    new TextEncoder().encode(`${JSON.stringify(result, null, 2)}\n`),
  );
  console.log(formatCompare(result));
}

export const compareCorporaCommand: Command = {
  name: "compare-corpora",
  group: "prepare data",
  gpu: true,
  summary: "Train a short run on each of two corpora and compare their held-out loss curves.",
  details: `Picks between two candidate corpora before a long run. Each trains the Tiny shape
(hidden ${AB_SHAPE.hidden}, ${AB_SHAPE.layers} layers, head-dim ${AB_SHAPE.headDim}, seq-len ${AB_SHAPE.seqLen}, batch ${AB_SHAPE.batch}) for --tokens, at
most ${AB_MAX_TOKENS}, through pretrain with the same flags except --data and --out, so the
shape, the seeds, the schedule and the token cap match and only the corpus differs.

Every kept checkpoint of both runs is scored on the same --windows windows of --eval, a
separate .tokens file scored whole (eval-loss with --holdout 1 and the same --seed): a tail of
a training file would be text the model trained on. --a, --b and --eval must carry .id stamps
from one tokenizer; that is checked before the first run.

Writes <out-dir>/a.gguf and b.gguf with their step checkpoints, and compare.json with every
point; prints the two curves side by side and which is lower at the cap.`,
  examples: [
    "compare-corpora --a web.tokens --b books.tokens --eval heldout.tokens --tokens 2000000 --out-dir ab",
  ],
  flags: [
    {
      name: "a",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "candidate A: a .tokens file from `tokenize`, with its .tokenizer.json beside it",
    },
    {
      name: "b",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "candidate B, tokenized with the same tokenizer as A",
    },
    {
      name: "eval",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "held-out .tokens file, same tokenizer, scored whole",
    },
    {
      name: "tokens",
      type: "number",
      required: true,
      placeholder: "N",
      describe: `training tokens per candidate, at most ${AB_MAX_TOKENS}`,
    },
    {
      name: "out-dir",
      type: "string",
      placeholder: "DIR",
      path: "dir-out",
      required: true,
      describe: "an empty folder for both runs' checkpoints and compare.json",
    },
    {
      name: "points",
      type: "number",
      default: 10,
      describe: "checkpoints per run to score, besides the final one",
    },
    { name: "windows", type: "number", default: 64, describe: "held-out windows per checkpoint" },
    {
      name: "seed",
      type: "number",
      default: 1234,
      describe: "window-sampling seed, as in eval-loss",
    },
  ],
  run,
};
