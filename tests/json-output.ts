// `--json` on tokenize, eval-loss and eval-choice: one JSON document on stdout,
// the human progress on stderr, and the text output unchanged without the flag.
//
// The shapes are snapshots: a field renamed, dropped or retyped fails here
// rather than in the desktop app or a caller's script. When a shape changes on
// purpose, update its snapshot in the same commit.
//
// tokenize runs end to end (no GPU). eval-loss runs end to end on a 2-step
// model when a GPU adapter exists, and is skipped otherwise unless
// GGUF_TRAINER_REQUIRE_GPU=1. eval-choice downloads its benchmark, so its shape
// is checked through the function that builds its document.
// Run: bun --no-install tests/json-output.ts

import process from "node:process";
import { mkdtemp, rm, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import { initWebGPU } from "../src/backend/webgpu.ts";
import { newRecipeState, recipes, stepArgv, tokenCount } from "../app/src/shared/recipes.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema as cliSchema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

async function cli(args: string[]): Promise<{ code: number; out: string; err: string }> {
  const proc = Bun.spawn(["bun", "--no-install", "cli.ts", ...args], {
    cwd: import.meta.dir + "/..",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [code, out, err] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { code, out, err };
}

/** The type of every field, recursively; an array is described by its first element. */
function shape(x: unknown): unknown {
  if (x === null) return "null";
  if (Array.isArray(x)) return x.length === 0 ? ["empty"] : [shape(x[0])];
  if (typeof x === "object") {
    return Object.fromEntries(
      Object.entries(x as Record<string, unknown>).map(([k, v]) => [k, shape(v)]),
    );
  }
  return typeof x;
}

/** stdout must be exactly one JSON document, nothing before or after it. */
function oneDocument(name: string, out: string): Record<string, unknown> | null {
  try {
    const doc = JSON.parse(out);
    check(`${name}: stdout is one JSON object`, typeof doc === "object" && doc !== null);
    return doc;
  } catch (e) {
    check(`${name}: stdout is one JSON object`, false, `${e}; stdout began ${out.slice(0, 80)}`);
    return null;
  }
}

function snapshot(name: string, doc: unknown, want: unknown) {
  const got = JSON.stringify(shape(doc));
  check(`${name}: shape matches the snapshot`, got === JSON.stringify(want), got);
}

const TOKENIZE_SHAPE = {
  tokensPath: "string",
  tokenizerPath: "string",
  tokenizerSource: "string",
  bytesPerToken: "number",
  parts: [{ path: "string", chars: "number", docs: "number", tokens: "number" }],
  tokenCount: "number",
  chars: "number",
  docs: "number",
  textBytesPerToken: "number",
  vocabCoverage: "number",
  // Every special of the tokenizer, here the default one only.
  specialCounts: { "<|endoftext|>": "number" },
  duplicateDocs: "number",
  holdout: "null",
  seconds: "number",
};

const EVAL_LOSS_SHAPE = {
  model: "string",
  step: "number",
  data: "string",
  windows: "number",
  seqLen: "number",
  holdout: "number",
  seed: "number",
  lossChunk: "number",
  region: "string",
  regionTokens: "number",
  scoredTokens: "number",
  losses: ["number"],
  loss: "number",
  perplexity: "number",
};

const EVAL_CHOICE_SHAPE = {
  model: "string",
  step: "number",
  task: "string",
  shots: "number",
  limit: "number",
  chance: "number",
  items: "number",
  correct: "number",
  correctNorm: "number",
  acc: "number",
  accNorm: "number",
  seconds: "number",
};

// pretrain/finetune --json: one object per line on stdout, so a caller can read
// a run while it goes. Each progress object is its text line's parsed fields.
const STEP_SHAPE = {
  type: "string",
  step: "number",
  loss: "number",
  rate: "number",
  minutes: "number",
  eta: "string",
  tokPerSec: "number",
  auxGradNorm: "number", // pretrain always clips the AdamW group, so the norm is never null here
  memMB: "number",
};
const CKPT_SHAPE = {
  type: "string",
  step: "number",
  file: "string",
  sizeMB: "number",
  optstateMB: "number",
  loss: "number",
  rate: "number",
  eta: "string",
  memMB: "number",
  poolMB: "number",
  stateMB: "number",
};
const EVAL_SHAPE = {
  type: "string",
  step: "number",
  baseline: "boolean",
  loss: "number",
  windows: "number",
  seqLen: "number",
  kind: "string",
  seed: "number",
  file: "string",
  data: "string",
  holdout: "number",
  regionTokens: "number",
};
const RESULT_SHAPE = {
  type: "string",
  mode: "string",
  out: "string",
  step: "number",
  bytes: "number",
  optstateBytes: "number",
  firstLoss: "number",
  lastLoss: "number",
  seconds: "number",
  tokensPerSecond: "number",
};

const dir = await mkdtemp(join(tmpdir(), "gguf-json-"));
try {
  // --- tokenize ---
  const textPath = join(dir, "corpus.txt");
  await writeFile(
    textPath,
    "hello world, this is a tiny corpus\n<|endoftext|>\nanother small document here\n".repeat(60),
  );
  const base = new BPETokenizer();
  base.train("hello world this is a tiny corpus another small document here", 300);
  const basePath = join(dir, "base.tokenizer.json");
  await writeFile(basePath, JSON.stringify(base.export()));

  const text = await cli([
    "tokenize",
    "--text",
    textPath,
    "--out",
    join(dir, "a"),
    "--tokenizer",
    basePath,
  ]);
  check("tokenize text: exit 0", text.code === 0, text.err);
  check(
    "tokenize text: prose on stdout",
    text.out.includes("running total "),
    text.out.slice(0, 80),
  );
  check("tokenize text: no JSON on stdout", !text.out.trimStart().startsWith("{"));

  const json = await cli([
    "tokenize",
    "--text",
    textPath,
    "--out",
    join(dir, "b"),
    "--tokenizer",
    basePath,
    "--json",
  ]);
  check("tokenize --json: exit 0", json.code === 0, json.err);
  const tdoc = oneDocument("tokenize --json", json.out);
  if (tdoc) {
    snapshot("tokenize --json", tdoc, TOKENIZE_SHAPE);
    const running = Number(/running total (\d+)/.exec(text.out)?.[1]);
    check(
      "tokenize --json: tokenCount equals the text run's running total",
      tdoc.tokenCount === running,
      `${tdoc.tokenCount} vs ${running}`,
    );
    check("tokenize --json: progress moved to stderr", json.err.includes("running total "));
    // The desktop app reads the corpus size from this document, not from prose.
    check(
      "app: tokenCount reads the tokenize --json document",
      tokenCount(json.out.split("\n")) === tdoc.tokenCount,
    );
  }
  check(
    "app: tokenCount of prose is unknown, not guessed",
    tokenCount(text.out.split("\n")) === null,
  );
  const schema = parseSchema(JSON.parse(JSON.stringify(cliSchema(COMMANDS, "bun cli.ts"))));
  let tokenizeSteps = 0;
  for (const r of recipes()) {
    for (const step of r.steps) {
      if (step.kind !== "job" || step.command !== "tokenize") continue;
      tokenizeSteps++;
      const { argv } = stepArgv(step, newRecipeState("t", r, "p", 0), schema);
      check(
        `app: recipe ${r.id} runs tokenize with --json`,
        argv.includes("--json"),
        argv.join(" "),
      );
    }
  }
  check("app: at least one recipe runs tokenize", tokenizeSteps > 0);

  // --- eval-choice: the document builder ---
  const { evalChoiceResult } = await import("../src/commands/eval-choice.ts");
  const choice = evalChoiceResult({
    model: "m.gguf",
    step: 40,
    task: "piqa",
    shots: 0,
    limit: 4,
    chance: 50,
    items: 4,
    correct: 3,
    correctNorm: 2,
    seconds: 1.5,
  });
  snapshot("eval-choice --json", choice, EVAL_CHOICE_SHAPE);
  check(
    "eval-choice --json: rates and chance are fractions",
    choice.acc === 0.75 && choice.accNorm === 0.5 && choice.chance === 0.5,
    JSON.stringify(choice),
  );
  const none = evalChoiceResult({ ...choice, chance: 25, items: 0, correct: 0, correctNorm: 0 });
  check("eval-choice --json: zero items gives zero rates", none.acc === 0 && none.accNorm === 0);

  // --- eval-loss, end to end on a 2-step model ---
  const loadError = gpuRuntimeLoadError();
  const gpu = loadError ? null : await initWebGPU();
  if (!gpu) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      check("eval-loss --json: a GPU adapter exists", false, String(loadError ?? "no adapter"));
    } else {
      console.log("  SKIP eval-loss --json: no GPU adapter found");
    }
  } else {
    const model = join(dir, "m.gguf");
    const pre = await cli([
      "pretrain",
      "--arch",
      "qwen3",
      "--data",
      textPath,
      "--out",
      model,
      "--steps",
      "2",
      "--hidden",
      "64",
      "--layers",
      "1",
      "--seq-len",
      "32",
      "--batch",
      "1",
    ]);
    check("eval-loss setup: pretrain exit 0", pre.code === 0, pre.err.slice(-300));

    // --- pretrain --json, end to end on the same tiny shape ---
    // Its own, larger corpus: --eval-every scores 32-token windows from the
    // last 1%, which the shared one is too small to hold.
    const runText = join(dir, "run.txt");
    await writeFile(
      runText,
      "hello world, this is a tiny corpus\n<|endoftext|>\nanother small document here\n".repeat(
        600,
      ),
    );
    const runJson = await cli([
      "pretrain",
      "--arch",
      "qwen3",
      "--data",
      runText,
      "--out",
      join(dir, "j.gguf"),
      "--steps",
      "4",
      "--checkpoint-every",
      "2",
      "--eval-every",
      "2",
      "--hidden",
      "64",
      "--layers",
      "1",
      "--seq-len",
      "32",
      "--batch",
      "1",
      "--json",
    ]);
    check(
      "pretrain --json: exit 0",
      runJson.code === 0,
      runJson.err.split("\n").filter((l) => l.startsWith("error")).join(" | ") ||
        runJson.err.slice(-300),
    );
    const objects: Record<string, unknown>[] = [];
    const notJson: string[] = [];
    for (const line of runJson.out.split("\n").filter((l) => l !== "")) {
      try {
        objects.push(JSON.parse(line));
      } catch {
        notJson.push(line);
      }
    }
    check(
      "pretrain --json: every stdout line is one JSON object",
      notJson.length === 0,
      notJson[0],
    );
    const byType = (t: string) => objects.filter((o) => o.type === t);
    check(
      "pretrain --json: step objects, then ckpt objects, then one result, last",
      byType("step").length > 0 && byType("ckpt").length > 0 && byType("result").length === 1 &&
        objects.at(-1)?.type === "result",
      objects.map((o) => o.type).join(","),
    );
    if (byType("step").length) snapshot("pretrain --json step", byType("step")[0], STEP_SHAPE);
    if (byType("ckpt").length) snapshot("pretrain --json ckpt", byType("ckpt")[0], CKPT_SHAPE);
    check(
      "pretrain --json --eval-every 2: eval objects at steps 2 and 4",
      JSON.stringify(byType("eval").map((o) => o.step)) === "[2,4]",
      JSON.stringify(byType("eval").map((o) => o.step)),
    );
    if (byType("eval").length) snapshot("pretrain --json eval", byType("eval")[0], EVAL_SHAPE);
    const result = byType("result")[0];
    if (result) {
      snapshot("pretrain --json result", result, RESULT_SHAPE);
      check(
        "pretrain --json: the result names the file and its step",
        result.out === join(dir, "j.gguf") && result.step === 4 && result.mode === "pretrain",
        JSON.stringify(result),
      );
    }
    check(
      "pretrain --json: the text, step lines included, moved to stderr",
      runJson.err.includes("Wrote ") && /^ {2}step +\d+ {2}loss /m.test(runJson.err),
    );
    // A resumed run's baseline (issue #146) is an eval object, before the first
    // step. --seq-len 4: this corpus's last 1% holds 9 tokens, one 5-token window.
    const resumed = await cli([
      "pretrain",
      "--arch",
      "qwen3",
      "--data",
      join(dir, "corpus.tokens"),
      "--out",
      join(dir, "r.gguf"),
      "--steps",
      "2",
      "--hidden",
      "64",
      "--layers",
      "1",
      "--seq-len",
      "4",
      "--batch",
      "1",
      "--resume",
      model,
      "--json",
    ]);
    check("pretrain --resume --json: exit 0", resumed.code === 0, resumed.err.slice(-300));
    const rObjects = resumed.out.split("\n").filter((l) => l !== "").map((l) => JSON.parse(l));
    const evalAt = rObjects.findIndex((o) => o.type === "eval");
    const ev = rObjects[evalAt];
    check(
      "pretrain --resume --json: the baseline is an eval object, before the first step",
      ev?.baseline === true && ev.step === 2 && ev.windows === 64 && ev.seqLen === 4 &&
        ev.seed === 1234 && ev.holdout === 0.01 && ev.file === model &&
        typeof ev.loss === "number" && evalAt < rObjects.findIndex((o) => o.type === "step"),
      JSON.stringify(ev ?? rObjects.map((o) => o.type)),
    );
    check(
      "pretrain --resume --json: its text line moved to stderr",
      /^ {2}\[eval @ 2, baseline\] val loss /m.test(resumed.err),
    );
    const tokens = join(dir, "corpus.tokens");
    const args = [
      "eval-loss",
      "--model",
      model,
      "--data",
      tokens,
      "--windows",
      "4",
      "--seq-len",
      "32",
      "--holdout",
      "1",
    ];
    const etext = await cli(args);
    check("eval-loss text: exit 0", etext.code === 0, etext.err.slice(-300));
    check("eval-loss text: val loss line on stdout", /^val loss \S+ {2}ppl /m.test(etext.out));
    const ejson = await cli([...args, "--json"]);
    check("eval-loss --json: exit 0", ejson.code === 0, ejson.err.slice(-300));
    const edoc = oneDocument("eval-loss --json", ejson.out);
    if (edoc) {
      snapshot("eval-loss --json", edoc, EVAL_LOSS_SHAPE);
      const printed = Number(/^val loss (\S+)/m.exec(etext.out)?.[1]);
      check(
        "eval-loss --json: loss matches the text run",
        Number((edoc.loss as number).toFixed(4)) === printed,
        `${edoc.loss} vs ${printed}`,
      );
      check(
        "eval-loss --json: one loss per window, mean of them",
        (edoc.losses as number[]).length === 4 &&
          Math.abs(
              (edoc.losses as number[]).reduce((a, b) => a + b, 0) / 4 - (edoc.loss as number),
            ) < 1e-9,
      );
      check("eval-loss --json: progress moved to stderr", ejson.err.includes("fit vocab"));
      check(
        "eval-loss --json: step is the checkpoint's recorded step",
        edoc.step === 2,
        String(edoc.step),
      );
      check(
        "eval-loss --json: scoredTokens is the target positions scored, windows x seqLen",
        edoc.scoredTokens === 4 * 32,
        String(edoc.scoredTokens),
      );
      // --holdout 1 draws from the whole file; the tiny corpus's vocab fits 2-byte ids.
      const fileTokens = (await stat(tokens)).size / 2;
      check(
        "eval-loss --json: regionTokens is the region the windows are drawn from",
        edoc.regionTokens === fileTokens,
        `${edoc.regionTokens} vs ${fileTokens}`,
      );
    }
  }
} finally {
  await rm(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\njson-output: all checks passed" : `\njson-output: ${failures} FAILURES`,
);
if (failures > 0) throw new Error(`${failures} json-output failures`);
