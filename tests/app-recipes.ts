// The desktop app's guided recipes and run-view logic, against the real CLI.
//
// A recipe names CLI commands and flags in code the CLI does not see, so a flag
// renamed in a command module would break a recipe silently. This checks every
// step against the schema `help --json` prints, then walks the recipes through
// their chaining, and covers the pure run-view functions: the resume argv, the
// edit-and-run inverse of buildArgv, and the chart's decimation.
//
// Run:  bun tests/app-recipes.ts
import { readFileSync } from "node:fs";
import { buildArgv } from "../app/src/shared/argv.ts";
import {
  archFlags,
  budget,
  completeStep,
  corpusParts,
  type JobStep,
  newRecipeState,
  previewArgv,
  type Recipe,
  recipes,
  resumeFlagsArgv,
  SIZE_PRESETS,
  stepArgv,
  tokenCount,
} from "../app/src/shared/recipes.ts";
import {
  argvToValues,
  branchOut,
  checkpointPrune,
  checkpointsFromFiles,
  checkpointsFromLog,
  decimate,
  defaultSmoothing,
  flagValue,
  heldOutFromLines,
  leastSquares,
  lossAxisValue,
  optimizerSidecarPath,
  parseRunLine,
  resumeArgv,
  type Series,
  seriesFromLines,
  smooth,
  smoothingAlpha,
  smoothingPosition,
  stepCheckpointPath,
  stepFromCheckpointPath,
  stepStats,
  stepTimes,
  timeAnchors,
  wsdPhases,
  xAxis,
  xLabel,
} from "../app/src/shared/runs.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema as cliSchema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";
import { stepCheckpointPath as engineStepPath } from "../src/commands/pretrain.ts";
import {
  formatCkptLine,
  formatEvalLine,
  formatStepLine,
  parseStepLine,
} from "../src/train/progress.ts";
import { decideRunVerdict, type RunRecord } from "../src/train/run-record.ts";
import { wsdSchedule } from "../src/train/schedule.ts";

const RECORD: RunRecord = {
  mode: "pretrain",
  step: 0,
  steps: 30,
  lr: 0.01,
  auxLr: 0.003,
  batch: 8,
  seqLen: 512,
  loraRank: 0,
  data: "d.tokens",
  dataBytes: 4,
  tokenizer: "a".repeat(64),
  holdout: 0,
};

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const schema = parseSchema(JSON.parse(JSON.stringify(cliSchema(COMMANDS, "bun cli.ts"))));
const flagsOf = (name: string) =>
  new Set(schema.commands.find((c) => c.name === name)?.flags.map((f) => f.name) ?? []);
const flagNames = (argv: string[]) =>
  argv.filter((t) => t.startsWith("--")).map((t) => t.slice(2).replace(/^no-/, ""));

// Every output key a later step might read, so each prefill runs with all its inputs present.
const ALL_OUTPUTS = {
  text: "p/corpus/corpus.txt",
  tokens: "p/data/corpus.tokens",
  tokenizer: "p/data/corpus.tokenizer.json",
  corpusTokens: "1000",
  base: "/models/base.gguf",
  resume:
    "--arch llama --hidden 576 --layers 30 --head-dim 64 --heads 9 --kv-heads 3 --ffn-dim 1536 --max-seq 8192",
  chatml: "true",
  chatTokens: "p/data/chat.tokens",
  chatMask: "p/data/chat.mask",
  chatTemplate: "p/data/chat.template.txt",
  model: "p/models/p.gguf",
};

console.log("=== every step names a real command and real flags ===");
for (const r of recipes()) {
  for (const step of r.steps) {
    if (step.kind !== "job") continue;
    const where = `${r.id}/${step.id}`;
    const flags = flagsOf(step.command);
    check(
      `${where}: the CLI has ${step.command}`,
      flags.size > 0 || schema.commands.some((c) => c.name === step.command),
    );
    for (const size of SIZE_PRESETS.map((p) => p.id)) {
      const state = { ...newRecipeState("t", r, "p", 0, { ...ALL_OUTPUTS, size }) };
      const ctx = { project: "p", outputs: state.outputs, schema };
      const used = [
        ...Object.keys(step.prefill(ctx)),
        ...step.main(ctx),
        ...flagNames(step.locked?.(ctx)?.argv ?? []),
      ];
      const unknown = used.filter((f) => !flags.has(f));
      if (size === "tiny" || unknown.length) {
        check(
          `${where}: every flag it sets, shows or locks exists on ${step.command}`,
          unknown.length === 0,
          unknown.join(", "),
        );
      }
      const { argv } = stepArgv(step, state, schema);
      const names = flagNames(argv);
      if (size === "tiny" || names.length !== new Set(names).size) {
        check(
          `${where}: its argv names each flag once`,
          names.length === new Set(names).size,
          argv.join(" "),
        );
      }
    }
  }
}
const pretrainFlags = flagsOf("pretrain");
check(
  "every size preset sets only pretrain flags",
  SIZE_PRESETS.every((p) => Object.keys(p.values).every((f) => pretrainFlags.has(f))),
);
check(
  "the Custom size offers the core architecture flags",
  ["arch", "hidden", "layers", "head-dim"].every((f) => archFlags(schema).includes(f)),
);

console.log("\n=== outputs feed the next step ===");
const byId = (id: string) => recipes().find((r) => r.id === id)!;
const job = (r: Recipe, id: string) => r.steps.find((s) => s.id === id) as JobStep;
{
  const r = byId("scratch");
  let s = newRecipeState("1", r, "fox", 0);
  const text = stepArgv(
    job(r, "text"),
    { ...s, steps: { text: { values: { parts: "3" } } } },
    schema,
  );
  s = completeStep(r, s, 0, { values: text.values, stdout: [] }, 1);
  check(
    "corpus with --parts 3 hands pretrain the part files as text",
    s.outputs.text === "fox/corpus/corpus-p1.txt,fox/corpus/corpus-p2.txt,fox/corpus/corpus-p3.txt",
    s.outputs.text,
  );
  s = completeStep(r, s, 1, { preset: "tiny" }, 2);
  const pre = stepArgv(job(r, "pretrain"), s, schema);
  check(
    "pretrain trains on the text with the Tiny shape",
    pre.argv.includes(
      "fox/corpus/corpus-p1.txt,fox/corpus/corpus-p2.txt,fox/corpus/corpus-p3.txt",
    ) &&
      pre.argv.join(" ").includes("--hidden 128 --layers 2"),
    pre.argv.join(" "),
  );
  check(
    "scratch pretrain holds out 1% of the text for evaluation",
    pre.argv.join(" ").includes("--holdout 1"),
    pre.argv.join(" "),
  );
  const scratchNote = job(r, "pretrain").note ?? "";
  check(
    "scratch pretrain offers --keep-checkpoints (off by default, real disk cost in the recipe note)",
    !pre.argv.includes("--keep-checkpoints") && pre.values["keep-checkpoints"] === undefined &&
      scratchNote.includes("--keep-checkpoints") &&
      scratchNote.includes("Each kept save adds one GGUF copy") &&
      scratchNote.includes("the single .optstate sidecar is overwritten in place"),
    `${pre.argv.join(" ")} | ${scratchNote}`,
  );
  const b = budget(30, 2, 128, 1000, null);
  check(
    "the budget is steps x batch x seq-len, and its epochs",
    b.tokens === 7680 && b.epochs === 7.68 && b.tokensPerParam === null,
  );
}
{
  const source = readFileSync(new URL("../app/src/bun/selftest.ts", import.meta.url), "utf8");
  check(
    "scratch selftest follows text, size and pretrain without the deleted tokenize step",
    !source.includes("Run this step (tokenize)") &&
      source.includes('stepDone("text", "2."') &&
      source.includes('panelTitle() === "3. Train"'),
    "scenario d must use text(1), size(2), pretrain(3)",
  );
}
{
  const r = byId("continue");
  let s = completeStep(r, newRecipeState("2", r, "more", 0), 0, { file: "/m/base.gguf" }, 1);
  const ins = stepArgv(job(r, "inspect"), s, schema);
  check(
    "inspect writes the vocab where tokenize --out will find it",
    ins.values["dump-tokenizer"] === "more/data/corpus.tokenizer.json" &&
      ins.argv.includes("--json"),
    ins.argv.join(" "),
  );
  const resume =
    "--arch gemma3 --hidden 640 --layers 12 --head-dim 64 --window 1024 --max-seq 8192";
  s = completeStep(r, s, 1, {
    values: ins.values,
    stdout: ["{", `"resume": "${resume}",`, '"chatml": true', "}"],
  }, 2);
  s = completeStep(r, s, 2, { file: "/t/more.txt" }, 3);
  const tok = stepArgv(job(r, "tokenize"), s, schema);
  check(
    "tokenize uses the dumped vocab's prefix and passes the base tokenizer",
    tok.values.out === "more/data/corpus" && tok.values.text === "/t/more.txt" &&
      tok.values.tokenizer === "more/data/corpus.tokenizer.json" &&
      tok.argv.includes("--tokenizer") && tok.argv.includes("more/data/corpus.tokenizer.json"),
    tok.argv.join(" "),
  );
  check(
    "continue tokenize holds out 1% of the text for evaluation",
    tok.argv.join(" ").includes("--holdout 1"),
    tok.argv.join(" "),
  );
  check(
    "after a split, the corpus size is the train part's, not the unsplit total",
    tokenCount([
      JSON.stringify({
        tokenCount: 990,
        holdout: { percent: 1, path: "more/data/corpus.holdout.tokens", tokenCount: 10 },
      }),
    ]) === 990,
  );
  s = completeStep(r, s, 3, { values: tok.values, stdout: [] }, 4);
  const users = {
    ...s,
    steps: { ...s.steps, pretrain: { values: { hidden: "999", steps: "100" } } },
  };
  const pre = stepArgv(job(r, "pretrain"), users, schema);
  check(
    "pretrain --resume carries inspect's flags exactly, once, even if a value was edited",
    pre.argv.join(" ").endsWith(resume) && pre.argv.filter((t) => t === "--hidden").length === 1 &&
      pre.argv.includes("/m/base.gguf") && !pre.argv.includes("999"),
    pre.argv.join(" "),
  );
  const continueNote = job(r, "pretrain").note ?? "";
  check(
    "continue pretrain offers --keep-checkpoints with the real disk cost",
    !pre.argv.includes("--keep-checkpoints") && pre.values["keep-checkpoints"] === undefined &&
      continueNote.includes("--keep-checkpoints") &&
      continueNote.includes("Each kept save adds one GGUF copy") &&
      continueNote.includes("the single .optstate sidecar is overwritten in place"),
    `${pre.argv.join(" ")} | ${continueNote}`,
  );
  check(
    "resume flags parse to argv",
    same(resumeFlagsArgv(" --arch llama  --hidden 576 "), ["--arch", "llama", "--hidden", "576"]),
  );
}
{
  const r = byId("chat");
  let s = completeStep(r, newRecipeState("3", r, "c", 0), 0, { file: "/m/b.gguf" }, 1);
  const ins = stepArgv(job(r, "inspect"), s, schema);
  const blocked = completeStep(r, s, 1, {
    values: ins.values,
    stdout: ['{"resume": "--arch llama --hidden 8", "chatml": false}'],
  }, 2);
  check(
    "a base without ChatML stops the recipe at inspect, with the reason",
    blocked.current === 1 && blocked.steps.inspect.status === "blocked" &&
      /ChatML/.test(blocked.steps.inspect.blocked ?? ""),
  );
  s = completeStep(r, s, 1, {
    values: ins.values,
    stdout: ['{"resume": "--arch llama --hidden 8", "chatml": true}'],
  }, 2);
  const cc = stepArgv(job(r, "chat-corpus"), s, schema);
  s = completeStep(r, s, 2, { values: cc.values, stdout: [] }, 3);
  const ft = stepArgv(job(r, "finetune"), s, schema);
  const pretrainLr = schema.commands.find((c) => c.name === "pretrain")!.flags.find((f) =>
    f.name === "lr"
  )!.default as number;
  check(
    "finetune gets the mask, the template and a tenth of pretraining's learning rate",
    ft.values.mask === "c/data/chat.mask" && ft.values.template === "c/data/chat.template.txt" &&
      Number(ft.values.lr) === pretrainLr / 10,
    `lr ${ft.values.lr}`,
  );
}
{
  const ev = job(byId("evaluate"), "eval-loss");
  const ctx = { project: "", outputs: { base: "/m/b.gguf" }, schema };
  check(
    "the evaluate step scores a whole held-out file, and says which file that is",
    ev.prefill(ctx).holdout === "1" && ev.main(ctx).includes("holdout") &&
      (ev.note ?? "").includes(".holdout.tokens"),
    JSON.stringify(ev.prefill(ctx)),
  );
}
{
  // The data steps offer a preview of the corpus they read, through `preview`.
  const ctx = {
    project: "p",
    outputs: { ...ALL_OUTPUTS, chatTokens: "p/data/chat.tokens" },
    schema,
  };
  const want: [string, string, string][] = [
    ["scratch", "pretrain", ALL_OUTPUTS.text],
    ["continue", "tokenize", ALL_OUTPUTS.text],
    ["chat", "finetune", "p/data/chat.tokens"],
  ];
  for (const [rid, sid, path] of want) {
    const step = job(byId(rid), sid);
    check(
      `${rid}/${sid} previews the corpus it reads`,
      step.preview?.(ctx) === path,
      String(step.preview?.(ctx)),
    );
  }
  const argv = previewArgv("p/corpus/corpus.txt", "12");
  check(
    "the preview runs the CLI's preview command with real flags",
    same(argv, ["preview", "--data", "p/corpus/corpus.txt", "--samples", "12"]) &&
      argv.filter((t) => t.startsWith("--")).every((f) => flagsOf("preview").has(f.slice(2))),
    argv.join(" "),
  );
}
check(
  "corpus part names match the CLI's (agents.md: blend-p1.txt, blend-p2.txt)",
  same(corpusParts("corpus/blend.txt", 2), ["corpus/blend-p1.txt", "corpus/blend-p2.txt"]) &&
    same(corpusParts("a.b/blend", 2), ["a.b/blend-p1", "a.b/blend-p2"]),
);

console.log("\n=== resume, run again, edit and run ===");
{
  // A raw-text run that held out a tail records its --holdout, and the
  // run-record gate refuses a continuation on another split, so a resume must
  // carry the flag through.
  const raw = ["--data", "c/corpus.txt", "--out", "/o/r.gguf", "--steps", "1000", "--holdout", "1"];
  const plan = resumeArgv("pretrain", raw, 400);
  const gate = (argv: string[]) =>
    decideRunVerdict({
      file: "/o/r.gguf",
      mode: "pretrain",
      record: { ...RECORD, step: 400, steps: 1000, data: "c/corpus.tokens", holdout: 1 },
      startStepGiven: true,
      startStep: Number(flagValue(argv, "start-step")),
      steps: Number(flagValue(argv, "steps")),
      lr: RECORD.lr,
      auxLr: RECORD.auxLr,
      holdout: Number(flagValue(argv, "holdout") ?? 0),
    }).kind;
  const argv = plan.ok ? plan.argv : [];
  const dropped = argv.filter((t, i) => t !== "--holdout" && argv[i - 1] !== "--holdout");
  check(
    "resuming a raw-text run keeps its --holdout, and the run-record gate continues it",
    flagValue(argv, "holdout") === "1" && gate(argv) === "continue",
    plan.ok ? `${argv.join(" ")} -> ${gate(argv)}` : plan.reason,
  );
  check(
    "the same resume without --holdout is refused by the gate",
    gate(dropped) === "refuse",
    `${dropped.join(" ")} -> ${gate(dropped)}`,
  );
}
const trained = ["--data", "d.tokens", "--out", "/o/m.gguf", "--steps", "1000", "--hidden", "128"];
{
  const plan = resumeArgv("pretrain", trained, 400);
  check(
    "resume adds --resume <out> and --start-step <ckpt>, keeps --steps",
    plan.ok && same(plan.argv, [...trained, "--resume", "/o/m.gguf", "--start-step", "400"]),
    plan.ok ? plan.argv.join(" ") : plan.reason,
  );
  const again = plan.ok ? resumeArgv("pretrain", plan.argv, 800) : plan;
  check(
    "resuming a resumed run replaces both flags instead of appending",
    again.ok && same(again.argv, [...trained, "--resume", "/o/m.gguf", "--start-step", "800"]),
    again.ok ? again.argv.join(" ") : again.reason,
  );
  const fromOther = resumeArgv("pretrain", [
    "--resume",
    "/base.gguf",
    ...trained,
    "--start-step",
    "0",
  ], 50);
  check(
    "a run that itself resumed a base now resumes its own --out",
    fromOther.ok &&
      fromOther.argv.join(" ") === `--resume /o/m.gguf ${trained.join(" ")} --start-step 50`,
  );
  const none = resumeArgv("pretrain", trained, null);
  check(
    "no checkpoint yet means no resume, with the reason",
    !none.ok && /first checkpoint/.test(none.reason),
  );
  const resumed = [...trained, "--resume", "/o/m.gguf", "--start-step", "400"];
  const early = resumeArgv("pretrain", resumed, null);
  check(
    "a resumed run that stopped before its own first checkpoint resumes from its parent's",
    early.ok && same(early.argv, resumed),
    early.ok ? early.argv.join(" ") : early.reason,
  );
  check("a command without checkpoints cannot resume", !resumeArgv("tokenize", trained, 5).ok);

  const older = resumeArgv("pretrain", trained, 400, "/o/m-step400.gguf");
  check(
    "resume from a chosen checkpoint points --resume at that file and --start-step at its step",
    older.ok &&
      same(older.argv, [...trained, "--resume", "/o/m-step400.gguf", "--start-step", "400"]),
    older.ok ? older.argv.join(" ") : older.reason,
  );
  const tuned = [
    "--resume",
    "/b/base.gguf",
    "--data",
    "c.tokens",
    "--mask",
    "c.mask",
    "--template",
    "t.txt",
    "--out",
    "/o/t.gguf",
    "--steps",
    "300",
    "--lr",
    "0.001",
  ];
  const ft = resumeArgv("finetune", tuned, 100, "/o/t-step100.gguf");
  check(
    "a finetune resumes from the chosen file with its original flags and --steps",
    ft.ok && ft.argv.join(" ") ===
        "--resume /o/t-step100.gguf --data c.tokens --mask c.mask --template t.txt --out /o/t.gguf --steps 300 --lr 0.001 --start-step 100",
    ft.ok ? ft.argv.join(" ") : ft.reason,
  );
  const ftBranch = resumeArgv(
    "finetune",
    tuned,
    100,
    "/o/t-step100.gguf",
    "/o/t-from100.gguf",
  );
  check(
    "a finetune branch changes the output as well as the resume flags",
    ftBranch.ok && ftBranch.argv.join(" ") ===
        "--resume /o/t-step100.gguf --data c.tokens --mask c.mask --template t.txt --out /o/t-from100.gguf --steps 300 --lr 0.001 --start-step 100",
    ftBranch.ok ? ftBranch.argv.join(" ") : ftBranch.reason,
  );

  // Resuming into a new file: the same resume, with --out moved beside the
  // parent so the parent's GGUF, sidecar and kept step files stay untouched.
  check(
    "branchOut names the parent's stem plus -from-<step>",
    branchOut("/o/m.gguf", 400) === "/o/m-from400.gguf" &&
      branchOut("model", 400) === "model-from400.gguf",
    `${branchOut("/o/m.gguf", 400)} ${branchOut("model", 400)}`,
  );
  check(
    "branchOut preserves dotted and non-GGUF output suffixes",
    branchOut("model.gguf.bak", 40) === "model.gguf.bak-from40.gguf" &&
      branchOut("m.model", 10) === "m.model-from10.gguf",
    `${branchOut("model.gguf.bak", 40)} ${branchOut("m.model", 10)}`,
  );
  const kept = [
    "--data",
    "d.tokens",
    "--out",
    "/o/m.gguf",
    "--steps",
    "1000",
    "--keep-checkpoints",
  ];
  const branch = resumeArgv(
    "pretrain",
    kept,
    400,
    "/o/m-step400.gguf",
    branchOut("/o/m.gguf", 400),
  );
  check(
    "a kept step file branches with --resume at the step file and --out at the branch",
    branch.ok && same(branch.argv, [
      "--data",
      "d.tokens",
      "--out",
      "/o/m-from400.gguf",
      "--steps",
      "1000",
      "--keep-checkpoints",
      "--resume",
      "/o/m-step400.gguf",
      "--start-step",
      "400",
    ]),
    branch.ok ? branch.argv.join(" ") : branch.reason,
  );
  const canonical = resumeArgv("pretrain", kept, 1000, "/o/m.gguf", branchOut("/o/m.gguf", 1000));
  check(
    "the canonical row branches with --resume at --out and --out at the branch",
    canonical.ok && flagValue(canonical.argv, "resume") === "/o/m.gguf" &&
      flagValue(canonical.argv, "out") === "/o/m-from1000.gguf" &&
      flagValue(canonical.argv, "start-step") === "1000",
    canonical.ok ? canonical.argv.join(" ") : canonical.reason,
  );
  const sameOut = resumeArgv("pretrain", kept, 400, "/o/m-step400.gguf");
  check(
    "without a new --out, resume still writes back to the run's own --out",
    sameOut.ok && flagValue(sameOut.argv, "out") === "/o/m.gguf",
    sameOut.ok ? sameOut.argv.join(" ") : sameOut.reason,
  );
}
for (const c of schema.commands) {
  const values = Object.fromEntries(
    c.flags.map((
      f,
    ) => [
      f.name,
      f.type === "boolean"
        ? !(f.default === true)
        : f.choices
        ? f.choices.at(-1)!
        : f.type === "number"
        ? "7"
        : `v ${f.name}`,
    ]),
  );
  const argv = buildArgv(c, values);
  const back = buildArgv(c, argvToValues(c, argv));
  if (!same(argv, back)) {
    check(`${c.name}: edit and run rebuilds the same argv`, false, argv.join(" "));
  }
}
check("every command's argv survives the edit-and-run round trip", true);
check(
  "an argv with an unknown flag is refused, not dropped",
  (() => {
    try {
      argvToValues(schema.commands[0], ["--nope", "1"]);
      return false;
    } catch {
      return true;
    }
  })(),
);

{
  // The chat box stores its prompt inline (--prompt=<text>), so "Edit and run"
  // on a chat run reads it back; the value is everything after the first "=".
  const gen = schema.commands.find((c) => c.name === "generate")!;
  let values: Record<string, string | boolean> = {};
  let err = "";
  try {
    values = argvToValues(gen, ["--model", "m.gguf", "--prompt=a=b - c", "--completion-only"]);
  } catch (e) {
    err = (e as Error).message;
  }
  check(
    "edit and run reads an inline --prompt=<text> from a chat run",
    values.prompt === "a=b - c" && values.model === "m.gguf" && values["completion-only"] === true,
    err || JSON.stringify(values),
  );
}

console.log("\n=== the chart and the checkpoints ===");
{
  const n = 100_000;
  const s: Series = { steps: [], losses: [] };
  for (let i = 0; i < n; i++) {
    s.steps.push(i);
    s.losses.push(5 - i / n + (i === 54_321 ? 9 : 0) - (i === 77_777 ? 4 : 0));
  }
  const t0 = performance.now();
  const picked = decimate(s, 0, n, 800);
  const ms = performance.now() - t0;
  check(
    "100k points decimate to at most 3 per pixel column",
    picked.length <= 2400,
    `${picked.length} points in ${ms.toFixed(1)} ms`,
  );
  check("a spike and a dip survive decimation", picked.includes(54_321) && picked.includes(77_777));
  check("the points stay in step order", picked.every((v, i) => i === 0 || v > picked[i - 1]));
  check("a short run is drawn whole", same(decimate(s, 10, 15, 800), [10, 11, 12, 13, 14]));
}

console.log("\n=== loss chart controls ===");
{
  const losses = [4, 2, 3, 1];
  check("smoothing position 0 is off", smoothingAlpha(0) === null);
  check(
    "a smoothing position round-trips through its factor",
    [1, 17, 50, 77, 100].every((p) => smoothingPosition(smoothingAlpha(p)!) === p),
  );
  check(
    "the slider starts at the run-length default factor",
    [30, 1000, 100_000].every((n) =>
      Math.abs(smoothingAlpha(smoothingPosition(defaultSmoothing(n)))! - defaultSmoothing(n)) <
        defaultSmoothing(n) * 0.05
    ),
  );
  check(
    "smooth with the default factor matches smooth with no factor",
    same(smooth(losses), smooth(losses, defaultSmoothing(losses.length))),
  );
  check(
    "the log axis takes log10 of the loss and has no value for a loss at or below zero",
    lossAxisValue(100, true) === 2 && lossAxisValue(3, false) === 3 &&
      Number.isNaN(lossAxisValue(0, true)) && Number.isNaN(lossAxisValue(-1, true)),
  );

  const fit = leastSquares([0, 1, 2, 3], [1, 3, 5, 7]);
  check(
    "the trendline is the least-squares line",
    fit !== null && Math.abs(fit.slope - 2) < 1e-12 && Math.abs(fit.intercept - 1) < 1e-12,
    JSON.stringify(fit),
  );
  const noisy = leastSquares([0, 1, 2, 3], [1, 2, 1, 2]);
  check(
    "a noisy fit minimizes the squared error (slope 0.2, intercept 1.2)",
    noisy !== null && Math.abs(noisy.slope - 0.2) < 1e-12 &&
      Math.abs(noisy.intercept - 1.2) < 1e-12,
    JSON.stringify(noisy),
  );
  check(
    "no fit for fewer than two distinct x values, and non-finite points are skipped",
    leastSquares([1], [2]) === null && leastSquares([1, 1], [2, 3]) === null &&
      leastSquares([0, 1, 2], [1, Number.NaN, 5])?.slope === 2,
  );

  const runLine = "Run: 20000 x 8 x 2048 = 328M tokens (2.5 epochs of 131M), eos=2";
  const run = parseRunLine(runLine);
  check(
    "the CLI's Run line gives steps, batch, seq-len and epochs",
    same(run, { steps: 20000, batch: 8, seqLen: 2048, epochs: 2.5 }),
    JSON.stringify(run),
  );
  check(
    "a resumed run's Run line parses the same",
    same(parseRunLine(`${runLine}, resuming @ step 4000`), run) &&
      parseRunLine("Device:") === null,
  );
  const tokens = xAxis("tokens", run, []);
  const epochs = xAxis("epochs", run, []);
  check(
    "tokens seen are step x batch x seq-len, and epochs scale with the stated epoch count",
    typeof tokens === "function" && tokens(4000) === 4000 * 8 * 2048 &&
      typeof epochs === "function" && epochs(4000) === 0.5 && epochs(20000) === 2.5,
  );
  const stepsAxis = xAxis("steps", null, []);
  check(
    "steps need nothing; tokens and epochs need the Run line, and say so",
    typeof stepsAxis === "function" && stepsAxis(7) === 7 &&
      typeof xAxis("tokens", null, []) === "string" &&
      typeof xAxis("epochs", null, []) === "string",
  );

  const times = stepTimes([{ step: 0, at: 1000 }, { step: 100, at: 61_000 }, {
    step: 200,
    at: 81_000,
  }]);
  check(
    "wall clock interpolates between checkpoint times, in seconds since the first",
    times !== null && times(0) === 0 && times(50) === 30 && times(150) === 70 && times(200) === 80,
  );
  check(
    "after the last time it continues at the last segment's rate",
    times !== null && times(300) === 100,
  );
  check("one time is not enough for a clock axis", stepTimes([{ step: 0, at: 5 }]) === null);
  check(
    "the time axis is unavailable without two times, and says so",
    typeof xAxis("time", run, [{ step: 0, at: 5 }]) === "string",
  );
  const job = {
    argv: ["--steps", "300", "--start-step", "100"],
    startedAt: 1000,
    endedAt: 9000,
    lastStep: { step: 250 },
    checkpoints: [{ step: 200, at: 5000 }],
  };
  check(
    "anchors are the start at --start-step, each checkpoint, and the end at the last step",
    same(timeAnchors(job), [{ step: 100, at: 1000 }, { step: 200, at: 5000 }, {
      step: 250,
      at: 9000,
    }]),
    JSON.stringify(timeAnchors(job)),
  );
  check(
    "a running run's anchors end at its last checkpoint: its last step has no known time",
    same(timeAnchors({ ...job, endedAt: null }).at(-1), { step: 200, at: 5000 }),
  );

  // The engine's schedule, built with pretrain's own options. The source check
  // keeps this copy honest: if pretrain changes them, this fails.
  const ENGINE_OPTIONS = [
    "warmupSteps: Math.max(1, Math.round(steps * 0.1)),",
    "stableSteps: Math.max(0, steps - Math.round(steps * 0.1) - Math.round(steps * 0.2)),",
    "cooldownSteps: Math.max(1, Math.round(steps * 0.2)),",
    "minScale: 0.1,",
  ];
  const pretrainSource = readFileSync(
    new URL("../src/commands/pretrain.ts", import.meta.url),
    "utf8",
  );
  check(
    "pretrain still builds its schedule with the options mirrored here",
    pretrainSource.includes(
      `wsdSchedule({\n${ENGINE_OPTIONS.map((o) => `    ${o}\n`).join("")}  });`,
    ),
  );
  for (const steps of [1, 2, 3, 4, 10, 30, 999, 20000]) {
    const lr = wsdSchedule({
      warmupSteps: Math.max(1, Math.round(steps * 0.1)),
      stableSteps: Math.max(0, steps - Math.round(steps * 0.1) - Math.round(steps * 0.2)),
      cooldownSteps: Math.max(1, Math.round(steps * 0.2)),
      minScale: 0.1,
    });
    const { warmupEnd, cooldownStart } = wsdPhases(steps);
    check(
      `phase markers at ${steps} steps: warmup ends where the lr first holds, cooldown starts where it first drops`,
      lr(warmupEnd - 1) === 1 && (warmupEnd < 2 || lr(warmupEnd - 2) < 1) &&
        lr(cooldownStart - 1) === 1 && lr(cooldownStart) < 1,
      `${warmupEnd} ${cooldownStart}`,
    );
  }
  check(
    "x labels read in each unit",
    same(
      [
        xLabel("steps", 950),
        xLabel("steps", 20000),
        xLabel("tokens", 2.5e6),
        xLabel("tokens", 1.5e9),
        xLabel("epochs", 0.25),
        xLabel("time", 45),
        xLabel("time", 90),
        xLabel("time", 4800),
        xLabel("time", 7200),
      ],
      ["950", "20k", "2.5M", "1.5B", "0.25", "45s", "1m 30s", "1h 20m", "2h"],
    ),
  );
  check(
    "the markers sit at 10% and 80% of --steps",
    same(wsdPhases(20000), { warmupEnd: 2000, cooldownStart: 16000 }),
  );
}
{
  const mem = { pool: 1e6, state: 1e6, total: 2e6 };
  const lines = [
    formatStepLine(1, 6.5, 0.1, 1, 10),
    formatCkptLine({
      step: 10,
      file: "m.gguf",
      bytes: 2e6,
      optBytes: 3e6,
      loss: 5.5,
      rate: 0.1,
      etaSec: 5,
      mem,
    }),
    formatStepLine(12, Number.NaN, 0.1, 1, 10),
    formatCkptLine({
      step: 20,
      file: "m.gguf",
      bytes: 2e6,
      optBytes: 3e6,
      loss: 5.1,
      rate: 0.1,
      etaSec: 5,
      mem,
    }),
  ];
  check(
    "the series keeps finite losses only",
    same(seriesFromLines(lines), { steps: [1], losses: [6.5] }),
  );
  const score = (step: number, loss: number, over: Record<string, unknown> = {}) =>
    formatEvalLine({
      step,
      baseline: false,
      loss,
      windows: 64,
      seqLen: 32,
      kind: "in-distribution tail 1.0%",
      seed: 1234,
      file: "/o/m.gguf",
      data: "/d/c.tokens",
      holdout: 0.01,
      regionTokens: 400,
      ...over,
    });
  const held = heldOutFromLines([
    score(0, 6.2, { baseline: true }),
    ...lines,
    score(2, 6.0),
    formatStepLine(3, 5.9, 1, 1, 10),
    score(4, 5.8),
  ]);
  check(
    "held-out scores of one set form one line, a same-set baseline included, step lines left out",
    same(held.steps, [0, 2, 4]) && same(held.losses, [6.2, 6, 5.8]),
    JSON.stringify(held),
  );
  const switched = heldOutFromLines([
    score(2, 6.0),
    score(4, 5.8, { data: "/d/c.holdout.tokens", holdout: 1, kind: "held-out file" }),
  ]);
  check(
    "a score of another eval set starts the line over: two sets never share a line",
    same(switched.steps, [4]) && same(switched.losses, [5.8]),
    JSON.stringify(switched),
  );
  check("no score lines: an empty line", heldOutFromLines(lines).steps.length === 0);
  const plain = checkpointsFromLog(["--out", "/o/m.gguf"], lines);
  check(
    "without --keep-checkpoints, every checkpoint is the same file and only the last is current",
    plain.length === 2 && plain.every((c) => c.path === "/o/m.gguf") &&
      same(plain.map((c) => c.current), [false, true]) &&
      same(plain.map((c) => c.exists), [false, true]),
  );
  const kept = checkpointsFromLog(["--out", "/o/m.gguf", "--keep-checkpoints"], lines);
  check(
    "with it, each has its own file, named as pretrain names it",
    same(kept.map((c) => c.path), ["/o/m-step10.gguf", "/o/m-step20.gguf"]) &&
      [["/o/m.gguf", 10], ["/o/m", 3], ["x.gguf.bak", 4]].every(([p, n]) =>
        stepCheckpointPath(p as string, n as number) === engineStepPath(p as string, n as number)
      ),
  );

  check(
    "the only sidecar the CLI writes is beside --out",
    optimizerSidecarPath("/o/m.gguf") === "/o/m.gguf.optstate",
  );
  const roundTrips = [
    ["out/lamb-rp.gguf", 200],
    ["out/lamb-rp", 200],
    ["out/v1.5/model.gguf", 0],
    ["m.model", 10],
    ["model.gguf.bak", 40],
  ] as const;
  check(
    "step paths round-trip for every CLI --out shape, including a dotted non-.gguf suffix",
    roundTrips.every(([p, n]) =>
      stepFromCheckpointPath(p, stepCheckpointPath(p, n)) === n &&
      stepCheckpointPath(p, n) === engineStepPath(p, n)
    ),
    JSON.stringify(roundTrips.map(([p, n]) => [p, stepCheckpointPath(p, n)])),
  );
  check(
    "a kept checkpoint file name gives its step and rejects lookalikes",
    stepFromCheckpointPath("/o/m.gguf", "/o/m-step10.gguf") === 10 &&
      stepFromCheckpointPath("/o/m.gguf", "/o/m-step10.gguf.optstate") === null &&
      stepFromCheckpointPath("/o/m.gguf", "/o/other-step10.gguf") === null &&
      stepFromCheckpointPath("/o/m.gguf", "/o/m-step10.gguf.bak") === null &&
      stepFromCheckpointPath("model.gguf.bak", "model-step40.gguf") === null &&
      stepFromCheckpointPath("model.gguf.bak", "model.gguf.bak-step40.gguf.optstate") === null,
  );

  const diskRows = checkpointsFromFiles(["--out", "/o/m.gguf"], lines, [
    { path: "/o/m-step10.gguf", sizeMB: 2, step: 10 },
    { path: "/o/m-step20.gguf", sizeMB: 2, step: 20 },
    { path: "/o/m-step15.gguf", sizeMB: 2, step: 15 }, // hand-copied / extra kept file
  ]);
  check(
    "disk rows include kept and hand-copied checkpoint files with log metadata",
    same(diskRows.map((c) => [c.step, c.path, c.exists, c.loss]), [
      [10, "/o/m-step10.gguf", true, 5.5],
      [15, "/o/m-step15.gguf", true, null],
      [20, "/o/m-step20.gguf", true, 5.1],
    ]),
    JSON.stringify(diskRows),
  );

  const keepFiles = [
    { path: "/o/m.gguf", sizeMB: 2, step: null },
    { path: "/o/m-step10.gguf", sizeMB: 2, step: 10 },
    { path: "/o/m-step20.gguf", sizeMB: 2, step: 20 },
  ];
  const keepRows = checkpointsFromFiles(
    ["--out", "/o/m.gguf", "--keep-checkpoints"],
    lines,
    keepFiles,
  );
  const reversedKeepRows = checkpointsFromFiles(
    ["--out", "/o/m.gguf", "--keep-checkpoints"],
    lines,
    [...keepFiles].reverse(),
  );
  check(
    "a keep run has one row per step, with canonical out as the latest step regardless of scan order",
    same(keepRows.map((c) => [c.step, c.path]), [
      [10, "/o/m-step10.gguf"],
      [20, "/o/m.gguf"],
    ]) &&
      same(reversedKeepRows.map((c) => [c.step, c.path]), keepRows.map((c) => [c.step, c.path])),
    JSON.stringify({ keepRows, reversedKeepRows }),
  );
  const plainDisk = checkpointsFromFiles(["--out", "/o/m.gguf"], lines, [
    { path: "/o/m.gguf", sizeMB: 2, step: null },
  ]);
  check(
    "without keep, the canonical out file is the current row and gone log rows stay marked gone",
    same(plainDisk.map((c) => [c.step, c.path, c.current, c.exists]), [
      [10, "/o/m.gguf", false, false],
      [20, "/o/m.gguf", true, true],
    ]),
    JSON.stringify(plainDisk),
  );
  const plainWithCopies = checkpointsFromFiles(["--out", "/o/m.gguf"], lines, keepFiles);
  check(
    "a plain run keeps one row per step, prefers canonical out at the latest step, and includes older copies",
    same(plainWithCopies.map((c) => [c.step, c.path, c.exists]), [
      [10, "/o/m-step10.gguf", true],
      [20, "/o/m.gguf", true],
    ]),
    JSON.stringify(plainWithCopies),
  );
  const plainWithLatestCopy = checkpointsFromFiles(["--out", "/o/m.gguf"], lines, [
    { path: "/o/m.gguf", sizeMB: 2, step: null },
    { path: "/o/m-step20.gguf", sizeMB: 2, step: 20 },
  ]);
  check(
    "a hand-copied latest step does not duplicate the canonical row",
    same(plainWithLatestCopy.filter((c) => c.step === 20).map((c) => [c.path, c.exists]), [
      ["/o/m.gguf", true],
    ]) && new Set(plainWithLatestCopy.map((c) => c.step)).size === plainWithLatestCopy.length,
    JSON.stringify(plainWithLatestCopy),
  );
  check(
    "the one-checkpoint keep layout has nothing to prune",
    checkpointPrune(
      checkpointsFromFiles(
        ["--out", "/o/m.gguf", "--keep-checkpoints"],
        [lines[3]],
        keepFiles.filter((f) => f.path !== "/o/m-step10.gguf"),
      ),
      "/o/m.gguf",
    ).doomed.length === 0,
  );
  const prune = checkpointPrune(keepRows, "/o/m.gguf");
  check(
    "prune keeps canonical out and sidecar, deleting only older step files",
    prune.latest?.path === "/o/m.gguf" &&
      prune.latest.step === 20 &&
      same(prune.doomed.map((c) => c.path), ["/o/m-step10.gguf"]),
    JSON.stringify(prune),
  );

  // A succeeded run: after the last checkpoint at 20, the CLI writes its final
  // export to --out at --steps (30) and prints the Wrote line. Each file's run
  // record holds the step it was written at.
  const done = [
    ...lines,
    "",
    "Wrote /o/m.gguf (2 MB, 10 tensors, gemma3 ✓, ctx 8192) + m.gguf.optstate (3 MB). Next stage resumes with --resume.",
    "=== pretrain complete ===",
  ];
  const doneArgv = [
    "--data",
    "d.tokens",
    "--out",
    "/o/m.gguf",
    "--keep-checkpoints",
    "--steps",
    "30",
  ];
  const recordStep: Record<string, number> = {
    "/o/m.gguf": 30,
    "/o/m-step10.gguf": 10,
    "/o/m-step20.gguf": 20,
  };
  const doneRows = checkpointsFromFiles(doneArgv, done, keepFiles);
  check(
    "a succeeded keep run shows the kept step 20 file and the final export at step 30",
    same(doneRows.map((c) => [c.step, c.path]), [
      [10, "/o/m-step10.gguf"],
      [20, "/o/m-step20.gguf"],
      [30, "/o/m.gguf"],
    ]),
    JSON.stringify(doneRows),
  );
  const verdicts = doneRows.map((c) => {
    const plan = c.final ? null : resumeArgv("pretrain", doneArgv, c.step, c.path);
    if (!plan?.ok) return [c.step, "no resume"];
    const v = decideRunVerdict({
      file: c.path,
      mode: "pretrain",
      record: { ...RECORD, step: recordStep[c.path], steps: 30 },
      startStepGiven: true,
      startStep: Number(flagValue(plan.argv, "start-step")),
      steps: Number(flagValue(plan.argv, "steps")),
      lr: RECORD.lr,
      auxLr: RECORD.auxLr,
    });
    return [c.step, v.kind === "refuse" ? v.message : v.kind];
  });
  check(
    "every Resume a succeeded run offers passes the run-record gate, and the final export offers none",
    same(verdicts, [[10, "continue"], [20, "continue"], [30, "no resume"]]),
    JSON.stringify(verdicts),
  );
  const defaultSteps = checkpointsFromFiles(
    ["--out", "/o/m.gguf"],
    ["Run: 30 x 8 x 512 = 0M tokens (1.0 epochs of 0M), eos=2", ...done],
    [{ path: "/o/m.gguf", sizeMB: 2, step: null }],
  );
  check(
    "without --steps in the argv, the final export's step comes from the Run line",
    same(defaultSteps.at(-1)?.step, 30) && defaultSteps.at(-1)?.final === true,
    JSON.stringify(defaultSteps),
  );
  const donePlain = checkpointsFromFiles(["--out", "/o/m.gguf", "--steps", "30"], done, [
    { path: "/o/m.gguf", sizeMB: 2, step: null },
  ]);
  check(
    "a succeeded plain run: both logged checkpoints were overwritten by the final export",
    same(donePlain.map((c) => [c.step, c.exists, c.final === true]), [
      [10, false, false],
      [20, false, false],
      [30, true, true],
    ]),
    JSON.stringify(donePlain),
  );
}

console.log("\n=== the run page's step stats ===");
{
  const mem = { pool: 6_000_000, state: 2_400_000, total: 8_400_000 };
  const old = parseStepLine(formatStepLine(120, 3.25, 0.25, 480, 3600))!;
  const now = parseStepLine(
    formatStepLine(120, 3.25, 0.25, 480, 3600, { tokPerSec: 4096, gradNorm: 0.8123, mem }),
  )!;
  const off = parseStepLine(
    formatStepLine(120, 3.25, 0.25, 480, 3600, { tokPerSec: 4096, gradNorm: null, mem }),
  )!;
  check(
    "a line from before #147 shows step, loss, rate and time left only",
    same(stepStats(old, 1000), [
      ["step", "120 of 1000"],
      ["loss", "3.2500"],
      ["rate", "0.250 steps/s"],
      ["time left", "0:01:00:00"],
    ]),
    JSON.stringify(stepStats(old, 1000)),
  );
  check(
    "a line with the run fields adds tokens/s, the aux grad norm and GPU memory",
    same(stepStats(now, null).slice(3), [
      ["time left", "0:01:00:00"],
      ["tokens/s", "4,096"],
      ["aux grad norm", "0.8123"],
      ["GPU memory", "8 MB"],
    ]) && same(stepStats(now, null)[0], ["step", "120"]),
    JSON.stringify(stepStats(now, null)),
  );
  check(
    "with the clip off the grad norm says so instead of a number",
    same(stepStats(off, null).find(([k]) => k === "aux grad norm"), [
      "aux grad norm",
      "not computed (clip off)",
    ]),
  );
}

console.log(
  failures === 0 ? "\n=== app recipe checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} app recipe failures`);
