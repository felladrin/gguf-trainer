// The eval comparison (app/src/shared/compare.ts): recorded `--json` results of
// eval-loss and eval-choice jobs, side by side per checkpoint.
//
// What it must never do is compare unlike results. Two scores share a column
// only when every setting that changes the number is equal; anything it cannot
// read is listed with the reason, not dropped.
// Run: bun --no-install tests/app-compare.ts

import { newJob } from "../app/src/shared/jobs.ts";
import type { JobState } from "../app/src/shared/jobs.ts";
import { compareScores, type EvalScore, scoreFromJob, trend } from "../app/src/shared/compare.ts";
import { newRecipeState, recipes, stepArgv } from "../app/src/shared/recipes.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema as cliSchema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

let n = 0;
function job(command: string, argv: string[], status: JobState["status"] = "succeeded"): JobState {
  n++;
  return {
    ...newJob({ id: `j${n}`, command, argv, gpu: true, cwd: "/w", paths: [], queuedAt: n }),
    status,
    endedAt: 1000 + n,
  };
}

const lossDoc = (over: Record<string, unknown> = {}) => ({
  model: "out/base.gguf",
  step: 100,
  data: "data/heldout.tokens",
  windows: 64,
  seqLen: 256,
  holdout: 1,
  seed: 1234,
  lossChunk: 0,
  region: "file",
  regionTokens: 50000,
  scoredTokens: 64 * 256,
  losses: [5.1, 4.9],
  loss: 5.0,
  perplexity: Math.exp(5.0),
  ...over,
});
const choiceDoc = (over: Record<string, unknown> = {}) => ({
  model: "out/base.gguf",
  step: 100,
  task: "piqa",
  shots: 0,
  limit: 200,
  chance: 0.5,
  items: 200,
  correct: 110,
  correctNorm: 120,
  acc: 0.55,
  accNorm: 0.6,
  seconds: 30,
  ...over,
});
const out = (doc: unknown) => JSON.stringify(doc, null, 2).split("\n");

function read(command: string, doc: unknown, argv = ["--json"], status?: JobState["status"]) {
  return scoreFromJob(job(command, argv, status), out(doc));
}
function score(command: string, doc: unknown): EvalScore {
  const r = read(command, doc);
  if (!r || !r.ok) throw new Error(`fixture did not read: ${JSON.stringify(r)}`);
  return r.score;
}

console.log("=== reading a job ===");
check("a training job is not an eval", scoreFromJob(job("pretrain", []), []) === null);
{
  const r = read("eval-loss", lossDoc());
  check("eval-loss --json reads", r?.ok === true);
  if (r?.ok) {
    check(
      "value is the mean loss, lower is better",
      r.score.value === 5 && !r.score.higherIsBetter,
    );
    check(
      "the checkpoint file and its step are kept",
      r.score.model === "out/base.gguf" && r.score.step === 100,
    );
  }
  const c = read("eval-choice", choiceDoc());
  check(
    "eval-choice --json reads, value is accNorm, higher is better",
    c?.ok === true && c.score.value === 0.6 && c.score.higherIsBetter,
  );
}
{
  const r = read("eval-loss", lossDoc(), []);
  check(
    "a run without --json is listed with the reason",
    r?.ok === false && /--json/.test(r.reason),
    JSON.stringify(r),
  );
  const f = read("eval-loss", lossDoc(), ["--json"], "failed");
  check(
    "a failed run is listed, not read",
    f?.ok === false && /failed/.test(f.reason),
    JSON.stringify(f),
  );
  const bad = read("eval-loss", { ...lossDoc(), loss: "5" });
  check(
    "a document with a wrong field type is refused by name",
    bad?.ok === false && /loss/.test(bad.reason),
    JSON.stringify(bad),
  );
  const missing = scoreFromJob(job("eval-loss", ["--json"]), ["not json"]);
  check("stdout that is not a document is refused", missing?.ok === false, JSON.stringify(missing));
  const noStep = read("eval-loss", lossDoc({ step: null }));
  check(
    "a model without a run record reads with step null",
    noStep?.ok === true && noStep.score.step === null,
  );
}

console.log("=== like with like ===");
{
  const base = score("eval-loss", lossDoc());
  const variants: [string, Record<string, unknown>][] = [
    ["data", { data: "data/other.tokens" }],
    ["holdout", { holdout: 0.01, region: "tail" }],
    ["windows", { windows: 128 }],
    ["seqLen", { seqLen: 512 }],
    ["seed", { seed: 7 }],
    ["regionTokens (a rebuilt file under the same name)", { regionTokens: 49999 }],
  ];
  for (const [field, over] of variants) {
    const other = score("eval-loss", lossDoc({ model: "out/ft.gguf", ...over }));
    check(`eval-loss: a different ${field} is a different set`, other.set !== base.set);
  }
  const chunked = score("eval-loss", lossDoc({ model: "out/ft.gguf", lossChunk: 8192 }));
  check(
    "eval-loss: --loss-chunk does not change the set (same number, less memory)",
    chunked.set === base.set,
  );
  const cbase = score("eval-choice", choiceDoc());
  for (
    const [field, over] of [["task", { task: "arc" }], ["shots", { shots: 5 }], ["limit", {
      limit: 0,
    }], ["items", { items: 199 }]] as [string, Record<string, unknown>][]
  ) {
    const other = score("eval-choice", choiceDoc({ model: "out/ft.gguf", ...over }));
    check(`eval-choice: a different ${field} is a different set`, other.set !== cbase.set);
  }
  check("eval-loss and eval-choice never share a set", base.set !== cbase.set);
}

console.log("=== the table ===");
{
  const scores = [
    score("eval-loss", lossDoc({ model: "out/base.gguf", step: 100, loss: 5.0 })),
    score("eval-loss", lossDoc({ model: "out/base.gguf", step: 200, loss: 4.5 })),
    score("eval-loss", lossDoc({ model: "out/ft.gguf", step: 50, loss: 4.0 })),
    score("eval-choice", choiceDoc({ model: "out/base.gguf", step: 200, accNorm: 0.6 })),
    // The same checkpoint and set scored twice: the later one is shown, and counted.
    score("eval-loss", lossDoc({ model: "out/base.gguf", step: 200, loss: 4.4 })),
    score("eval-loss", lossDoc({ model: "out/old.gguf", step: null, loss: 6.0 })),
    score("eval-loss", lossDoc({ model: "out/old.gguf", step: null, loss: 6.1 })),
  ];
  const t = compareScores(scores);
  check(
    "two sets: one eval-loss, one eval-choice",
    t.sets.length === 2,
    JSON.stringify(t.sets.map((s) => s.label)),
  );
  const row = (model: string, step: number | null) =>
    t.rows.filter((r) => r.model === model && r.step === step);
  check("one row per checkpoint file and step", row("out/base.gguf", 200).length === 1);
  const lossSet = t.sets.find((s) => s.command === "eval-loss")!;
  check(
    "a rescored checkpoint shows its latest score",
    row("out/base.gguf", 200)[0]?.cells[lossSet.key]?.value === 4.4,
  );
  check("the rescore is counted, not hidden", t.replaced === 1, String(t.replaced));
  check(
    "a checkpoint not scored on a set has no cell there",
    row("out/ft.gguf", 50)[0]?.cells[t.sets.find((s) => s.command === "eval-choice")!.key] ===
      undefined,
  );
  check(
    "scores without a step are never merged: each is its own row",
    row("out/old.gguf", null).length === 2,
  );
  check(
    "rows are ordered by file, then step",
    JSON.stringify(t.rows.map((r) => [r.model, r.step])) ===
      JSON.stringify([["out/base.gguf", 100], ["out/base.gguf", 200], ["out/ft.gguf", 50], [
        "out/old.gguf",
        null,
      ], ["out/old.gguf", null]]),
    JSON.stringify(t.rows.map((r) => [r.model, r.step])),
  );
  check("the best cell per set is marked", lossSet.best === 4.0, String(lossSet.best));
  const lines = trend(t, lossSet.key);
  check(
    "the trend has one line per file, by step, without the step-less scores",
    JSON.stringify(lines) ===
      JSON.stringify([
        { model: "out/base.gguf", points: [{ step: 100, value: 5.0 }, { step: 200, value: 4.4 }] },
        { model: "out/ft.gguf", points: [{ step: 50, value: 4.0 }] },
      ]),
    JSON.stringify(lines),
  );
  const none = compareScores([
    score("eval-loss", lossDoc({ model: "a.gguf" })),
    score("eval-loss", lossDoc({ model: "b.gguf", seed: 9 })),
  ]);
  check(
    "checkpoints with no set in common are flagged",
    none.sets.every((s) => s.scored === 1) && none.noCommonSet === true,
  );
  check("a shared set clears the flag", t.noCommonSet === false);
}

console.log("=== the guided evals record a result ===");
{
  const schema = parseSchema(JSON.parse(JSON.stringify(cliSchema(COMMANDS, "bun cli.ts"))));
  let steps = 0;
  for (const r of recipes()) {
    for (const step of r.steps) {
      if (step.kind !== "job" || !["eval-loss", "eval-choice"].includes(step.command)) continue;
      steps++;
      const { argv } = stepArgv(step, newRecipeState("t", r, "p", 0), schema);
      check(
        `recipe ${r.id} runs ${step.command} with --json`,
        argv.includes("--json"),
        argv.join(" "),
      );
    }
  }
  check("at least one recipe runs each eval", steps >= 2, String(steps));
}

console.log(
  failures === 0 ? "\napp-compare: all checks passed" : `\napp-compare: ${failures} FAILURES`,
);
if (failures > 0) throw new Error(`${failures} app-compare failures`);
