// `--eval-every N` (issue #145): the held-out score a run prints every N steps
// is eval-loss's measurement of the file that records that step (the periodic
// checkpoint, or --out for the last score), it never changes the run, and it
// scores the held-out split when one exists.
//
// The refusals run anywhere; the rest trains tiny models on the GPU and SKIPs
// without an adapter unless GGUF_TRAINER_REQUIRE_GPU=1.
// Run: bun --no-install tests/eval-every.ts

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import { initWebGPU } from "../src/backend/webgpu.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { readGGUFFileHeader } from "../src/gguf/gguf.ts";
import { readRunRecord } from "../src/train/run-record.ts";
import {
  type EvalLine,
  parseCkptLine,
  parseEvalLine,
  parseStepLine,
} from "../src/train/progress.ts";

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
const lines = (s: string) => s.split("\n");
/** The step a checkpoint's run record carries, or null without a record. */
async function recordedStep(file: string): Promise<number | null> {
  const rec = readRunRecord(await readGGUFFileHeader(file));
  return rec.kind === "record" ? rec.record.step : null;
}
const evals = (out: string) =>
  lines(out).map(parseEvalLine).filter((e): e is EvalLine => e !== null);
/** `val loss 3.4567` from eval-loss's result line. */
const evalLossValue = (out: string) => /val loss (\S+)/.exec(out)?.[1];

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-eval-every-"));
try {
  // Varied words, so the fitted vocab keeps them apart and the 1% tail holds
  // more than one window (a repeated line collapses into a handful of tokens).
  const words = "the a fox dog runs sleeps over under near big small red blue cat sees bird tree"
    .split(" ");
  const rng = mulberry32(3);
  const text = Array.from(
    { length: 4000 },
    (_, i) =>
      words[Math.floor(rng() * words.length)] + (i % 40 === 39 ? ".\n<|endoftext|>\n" : " "),
  ).join("");
  const corpus = path.join(dir, "corpus.txt");
  fs.writeFileSync(corpus, text);
  const shape = [
    "--arch",
    "qwen3",
    "--hidden",
    "64",
    "--layers",
    "1",
    "--seq-len",
    "32",
    "--batch",
    "1",
  ];

  console.log("=== refusals ===");
  for (const bad of ["0", "1.5", "-2"]) {
    const r = cli(
      "pretrain",
      "--data",
      corpus,
      "--out",
      path.join(dir, "r.gguf"),
      "--steps",
      "4",
      ...shape,
      "--eval-every",
      bad,
    );
    check(
      `--eval-every ${bad} is a usage error`,
      r.code === 1 && r.err.includes("--eval-every must be a whole number of steps above 0"),
      `exit ${r.code}: ${r.err.trim().split("\n").at(-1)}`,
    );
  }

  const loadError = gpuRuntimeLoadError();
  const gpu = loadError ? null : await initWebGPU();
  if (!gpu) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      check("a GPU adapter exists", false, String(loadError ?? "no adapter"));
    } else {
      console.log("  SKIP the training checks: no GPU adapter found");
    }
  } else {
    console.log("=== the tail of the training data, every 2 of 5 steps ===");
    const a = path.join(dir, "a.gguf");
    const runA = cli(
      "pretrain",
      "--data",
      corpus,
      "--out",
      a,
      "--steps",
      "5",
      ...shape,
      "--checkpoint-every",
      "2",
      "--keep-checkpoints",
      "--eval-every",
      "2",
    );
    check("pretrain --eval-every 2: exit 0", runA.code === 0, runA.err.slice(-300));
    const ea = evals(runA.out);
    check(
      "scores at steps 2 and 5 (every 2, and the last, labelled as the final file is)",
      JSON.stringify(ea.map((e) => e.step)) === "[2,5]",
      JSON.stringify(ea.map((e) => e.step)),
    );
    const tokens = path.join(dir, "corpus.tokens");
    const length = fs.statSync(tokens).size / 2; // the fitted vocab fits 2-byte ids
    check(
      "eval-loss's defaults at the run's seq-len, on the tail of the training tokens",
      ea.every((e) =>
        !e.baseline && e.windows === 64 && e.seqLen === 32 && e.seed === 1234 &&
        e.holdout === 0.01 &&
        e.kind === "in-distribution tail 1.0%" && e.data === tokens && e.file === a &&
        e.regionTokens === length - Math.floor(length * 0.99)
      ),
      JSON.stringify(ea[0]),
    );
    // The last score's weights are --out's, and --out records the step count;
    // the others are the periodic checkpoints, which record their own step.
    for (const e of ea) {
      const file = e === ea.at(-1) ? a : path.join(dir, `a-step${e.step}.gguf`);
      const r = cli("eval-loss", "--model", file, "--data", tokens, "--seq-len", "32");
      const recorded = fs.existsSync(file) ? await recordedStep(file) : null;
      check(
        `step ${e.step}: ${
          path.basename(file)
        } records that step, and eval-loss on it gives the score`,
        recorded === e.step && r.code === 0 && evalLossValue(r.out) === e.loss.toFixed(4),
        `recorded ${recorded}; ${e.loss.toFixed(4)} vs ${evalLossValue(r.out)} (exit ${r.code})`,
      );
    }

    console.log("=== scoring never changes the run ===");
    const b = path.join(dir, "b.gguf");
    const runB = cli(
      "pretrain",
      "--data",
      corpus,
      "--out",
      b,
      "--steps",
      "5",
      ...shape,
      "--checkpoint-every",
      "2",
      "--keep-checkpoints",
    );
    check("the same run without --eval-every: exit 0", runB.code === 0, runB.err.slice(-300));
    const stepLosses = (out: string) =>
      lines(out).flatMap((l) => {
        const s = parseStepLine(l) ?? parseCkptLine(l);
        return s ? [s.loss] : [];
      });
    check(
      "every step and checkpoint loss is the same",
      stepLosses(runA.out).length > 0 &&
        JSON.stringify(stepLosses(runA.out)) === JSON.stringify(stepLosses(runB.out)),
      `${JSON.stringify(stepLosses(runA.out))} vs ${JSON.stringify(stepLosses(runB.out))}`,
    );
    check(
      "the final model is byte-identical",
      Buffer.compare(fs.readFileSync(a), fs.readFileSync(b)) === 0,
    );
    check(
      "and so is its .optstate sidecar",
      fs.existsSync(`${a}.optstate`) &&
        Buffer.compare(fs.readFileSync(`${a}.optstate`), fs.readFileSync(`${b}.optstate`)) === 0,
    );
    check("and prints no score", evals(runB.out).length === 0);

    console.log("=== the held-out split, when the run has one ===");
    const c = path.join(dir, "c.gguf");
    const corpusC = path.join(dir, "split.txt");
    fs.writeFileSync(corpusC, text);
    const runC = cli(
      "pretrain",
      "--data",
      corpusC,
      "--out",
      c,
      "--steps",
      "4",
      ...shape,
      "--holdout",
      "10",
      "--checkpoint-every",
      "2",
      "--keep-checkpoints",
      "--eval-every",
      "2",
    );
    check("pretrain --holdout 10 --eval-every 2: exit 0", runC.code === 0, runC.err.slice(-300));
    const split = path.join(dir, "split.holdout.tokens");
    const ec = evals(runC.out);
    check(
      "it scores the whole held-out file, at step 2 and at the end, 4",
      JSON.stringify(ec.map((e) => e.step)) === "[2,4]" &&
        ec.every((e) =>
          e.data === split && e.holdout === 1 && e.kind === "held-out file" &&
          e.regionTokens === fs.statSync(split).size / 2
        ),
      JSON.stringify(ec),
    );
    if (ec.length > 0) {
      const r = cli(
        "eval-loss",
        "--model",
        path.join(dir, "c-step2.gguf"),
        "--data",
        split,
        "--holdout",
        "1",
        "--seq-len",
        "32",
      );
      check(
        "and equals eval-loss --holdout 1 on that checkpoint",
        r.code === 0 && evalLossValue(r.out) === ec[0].loss.toFixed(4),
        `${ec[0].loss.toFixed(4)} vs ${evalLossValue(r.out)}`,
      );
      // A resumed run's baseline (#146) scores the same windows as --eval-every,
      // so the two read as one series: here the held-out file, not the tail.
      const resumed = cli(
        "pretrain",
        "--data",
        path.join(dir, "split.tokens"),
        "--out",
        path.join(dir, "c2.gguf"),
        "--resume",
        path.join(dir, "c-step2.gguf"),
        "--start-step",
        "2",
        "--steps",
        "4",
        ...shape,
        "--eval-every",
        "2",
      );
      const er = evals(resumed.out);
      const set = (e: EvalLine) => JSON.stringify([e.data, e.holdout, e.windows, e.seqLen, e.seed]);
      check(
        "a resumed run's baseline scores the held-out file, as its --eval-every scores do",
        resumed.code === 0 && er.length > 1 && er[0].baseline && er[0].step === 2 &&
          er.every((e) => set(e) === set(ec[0])),
        `exit ${resumed.code}: ${JSON.stringify(er)} ${resumed.err.slice(-300)}`,
      );
      check(
        "and the baseline is the step-2 score of the run that wrote that checkpoint",
        er.length > 0 && er[0].loss.toFixed(4) === ec[0].loss.toFixed(4),
        `${er[0]?.loss} vs ${ec[0].loss}`,
      );
    }

    console.log("=== a tail too short for one window is refused before training ===");
    const tiny = path.join(dir, "tiny.txt");
    fs.writeFileSync(tiny, text.slice(0, 6000));
    const r = cli(
      "pretrain",
      "--data",
      tiny,
      "--out",
      path.join(dir, "t.gguf"),
      "--steps",
      "2",
      ...shape,
      "--eval-every",
      "1",
    );
    check(
      "exit 1 naming the region, and no step ran",
      r.code !== 0 && r.err.includes("--eval-every") &&
        r.err.includes("holdout region too small") &&
        !lines(r.out).some((l) => parseStepLine(l) !== null),
      `exit ${r.code}: ${r.err.trim().split("\n").at(-1)}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\neval-every: all checks passed" : `\neval-every: ${failures} FAILURES`,
);
if (failures > 0) throw new Error(`${failures} eval-every failures`);
