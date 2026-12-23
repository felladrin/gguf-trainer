// Guide presets (app/src/shared/recipes.ts, app/src/bun/presets.ts): a guide's changed values
// and size saved under a name, without its picked files, its own files or its locked flags;
// a new guide started from one runs the same argv in its own project; and a preset file is
// checked before Home offers it.
//
// Run:  bun --no-install tests/app-presets.ts
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import * as path from "node:path";
import { listPresets, MAX_PRESET_BYTES, presetFile, savePreset } from "../app/src/bun/presets.ts";
import {
  completeStep,
  type JobStep,
  newRecipeState,
  parsePreset,
  type Preset,
  presetFromState,
  type Recipe,
  recipes,
  type RecipeState,
  stateFromPreset,
  stepArgv,
} from "../app/src/shared/recipes.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema as cliSchema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const schema = parseSchema(JSON.parse(JSON.stringify(cliSchema(COMMANDS, "bun cli.ts"))));
const recipe = (id: string) => recipes().find((r) => r.id === id)!;
const WS = "/ws";
/** A JSON trip, as through a file. */
const viaFile = (p: Preset) => parsePreset(JSON.parse(JSON.stringify(p)), schema);
/** Every job step's argv, by step id, with the project's paths written as <P>. */
const argvs = (r: Recipe, s: RecipeState) =>
  Object.fromEntries(
    r.steps.filter((st): st is JobStep => st.kind === "job").map((st) => [
      st.id,
      // A path in the project, with the project's name in it written as <P> too: the
      // scratch guide names its model after the project.
      stepArgv(st, s, schema).argv.map((t) =>
        new RegExp(`^(${WS}/)?${s.project}(/|$)`).test(t)
          ? t.replace(new RegExp(`^(${WS}/)?`), "").replaceAll(s.project, "<P>")
          : t
      ),
    ]),
  );
/**
 * Walk a guide to its end as the page does: a job step runs with stepArgv's values, or
 * takes its own file; a pick step takes a file; the size step takes its choice.
 */
function walk(
  r: Recipe,
  start: RecipeState,
  how: { files?: Record<string, string>; size?: string; stdout?: Record<string, string[]> },
) {
  let s = start;
  r.steps.forEach((step, i) => {
    if (step.kind === "pick") s = completeStep(r, s, i, { file: how.files![step.id] }, 1);
    else if (step.kind === "size") s = completeStep(r, s, i, { preset: how.size }, 1);
    else if (step.kind === "job" && how.files?.[step.id] !== undefined) {
      s = {
        ...s,
        steps: {
          ...s.steps,
          [step.id]: { ...(s.steps[step.id] ?? { values: {} }), alternative: how.files[step.id] },
        },
      };
      s = completeStep(r, s, i, { file: how.files[step.id] }, 1);
    } else if (step.kind === "job") {
      const { values } = stepArgv(step, s, schema);
      s = completeStep(r, s, i, { values, stdout: how.stdout?.[step.id] ?? [] }, 1);
    }
  });
  return s;
}

console.log("=== the scratch guide, round trip ===");
const scratch = recipe("scratch");
let old = newRecipeState("a", scratch, "old", 1);
old.steps = {
  text: {
    values: { source: "roneneldan/TinyStories", "size-mb": "5", out: "old/corpus/stories.txt" },
  },
  pretrain: {
    values: {
      hidden: "64",
      layers: "1",
      steps: "40",
      lr: "0.003",
      "keep-checkpoints": true,
      out: `${WS}/old/models/run2.gguf`,
    },
  },
};
old = walk(scratch, old, { size: "custom" });
let preset = viaFile(presetFromState(scratch, old, schema, "stories, custom 64", WS));
check(
  "the preset keeps the size and each job step's changed values, with project paths as <project>",
  JSON.stringify(preset) === JSON.stringify({
    format: 1,
    name: "stories, custom 64",
    recipe: "scratch",
    size: "custom",
    steps: {
      text: {
        source: "roneneldan/TinyStories",
        "size-mb": "5",
        out: "<project>/corpus/stories.txt",
      },
      pretrain: {
        hidden: "64",
        layers: "1",
        steps: "40",
        lr: "0.003",
        "keep-checkpoints": true,
        out: "<project>/models/run2.gguf",
      },
    },
  }),
  JSON.stringify(preset),
);
let fresh = stateFromPreset(scratch, preset, "b", "new", 2);
check(
  "a guide started from it is at its first step, with the size already chosen",
  fresh.current === 0 && fresh.outputs.size === "custom" && fresh.project === "new",
);
fresh = walk(scratch, fresh, { size: fresh.outputs.size });
let a = argvs(scratch, old), b = argvs(scratch, fresh);
check(
  "every job step runs the same argv in the new project",
  JSON.stringify(a) === JSON.stringify(b) && b.pretrain.includes("<P>/models/run2.gguf"),
  `${JSON.stringify(a)}\n      ${JSON.stringify(b)}`,
);
check(
  "and the new guide's paths are in the new project",
  stepArgv(scratch.steps[2] as JobStep, fresh, schema).argv.join(" ").includes(
    "--data new/corpus/stories.txt",
  ) && !JSON.stringify(fresh).includes("old/"),
);

let own = newRecipeState("c", scratch, "old", 1);
own.steps = { pretrain: { values: { steps: "12" } } };
own = walk(scratch, own, { files: { text: "/data/mine.txt" }, size: "tiny" });
preset = viaFile(presetFromState(scratch, own, schema, "mine", WS));
check(
  "the step's own file is not kept",
  !JSON.stringify(preset).includes("mine.txt") && preset.steps.text === undefined,
  JSON.stringify(preset),
);
fresh = walk(scratch, stateFromPreset(scratch, preset, "d", "new", 2), {
  files: { text: "/data/mine.txt" },
  size: "tiny",
});
a = argvs(scratch, own);
b = argvs(scratch, fresh);
check(
  "the new guide asks for it again, and with the same file runs the same argv",
  JSON.stringify(a) === JSON.stringify(b),
  `${JSON.stringify(a)}\n      ${JSON.stringify(b)}`,
);

console.log("=== a guide with a picked model and locked flags ===");
const cont = recipe("continue");
const RESUME = "--hidden 64 --layers 2 --head-dim 32";
const inspected = {
  inspect: [JSON.stringify({ resume: RESUME, summary: "s", chatml: false })],
  tokenize: [JSON.stringify({ tokenCount: 1000 })],
};
let base = newRecipeState("e", cont, "old", 1);
// "hidden" is locked once inspect ran; a value for it must never reach a preset.
base.steps = { pretrain: { values: { steps: "500", hidden: "999", lr: "0.001" } } };
base = walk(cont, base, { files: { base: "/models/base.gguf" }, stdout: inspected });
preset = viaFile(presetFromState(cont, base, schema, "continue at 500", WS));
check(
  "the picked model and the locked flags are not kept",
  !JSON.stringify(preset).includes("base.gguf") && !("hidden" in preset.steps.pretrain) &&
    preset.steps.pretrain.steps === "500",
  JSON.stringify(preset),
);
fresh = walk(cont, stateFromPreset(cont, preset, "f", "new", 2), {
  files: { base: "/models/base.gguf" },
  stdout: inspected,
});
a = argvs(cont, base);
b = argvs(cont, fresh);
check(
  "with the same model picked again, every job step runs the same argv, locked flags from inspect",
  JSON.stringify(a) === JSON.stringify(b) && b.pretrain.join(" ").endsWith(RESUME),
  `${JSON.stringify(a)}\n      ${JSON.stringify(b)}`,
);

let fetched = newRecipeState("e2", cont, "old", 1);
fetched.steps = {
  base: { values: { repo: "someone/Other-Model", file: "Other.F32.gguf" } },
  pretrain: { values: { steps: "500" } },
};
check(
  "the base model's repo and file, set on the step that fetches it, are not kept",
  JSON.stringify(presetFromState(cont, fetched, schema, "x", WS).steps) ===
    '{"pretrain":{"steps":"500"}}',
  JSON.stringify(presetFromState(cont, fetched, schema, "x", WS).steps),
);

const edited = newRecipeState("e3", cont, "old", 1);
// Edited under "More options": the window offers these flags, which come from earlier steps.
edited.steps = {
  inspect: { values: { model: "/elsewhere/other.gguf" } },
  tokenize: { values: { text: "/elsewhere/t.txt", tokenizer: "/elsewhere/tok.json" } },
  pretrain: { values: { resume: "/elsewhere/other.gguf", data: "/elsewhere/x", steps: "100" } },
};
check(
  "a flag an earlier step fills (the base model, the text, the tokens) is not kept",
  JSON.stringify(presetFromState(cont, edited, schema, "x", WS).steps) ===
    '{"pretrain":{"steps":"100"}}',
  JSON.stringify(presetFromState(cont, edited, schema, "x", WS).steps),
);

console.log("=== which values move to the new project ===");
const marked = (values: Record<string, string>, project = "old") => {
  const s = newRecipeState("g", scratch, project, 1);
  s.steps = { text: { values } };
  return presetFromState(scratch, s, schema, "x", WS).steps.text;
};
check(
  "a list of paths in the project moves part by part",
  marked({ out: "old/a.txt,old/b.txt" }).out === "<project>/a.txt,<project>/b.txt",
);
const input = (inject: string) => {
  const s = newRecipeState("g2", scratch, "old", 1);
  s.steps = { pretrain: { values: { inject } } };
  return presetFromState(scratch, s, schema, "x", WS).steps.pretrain?.inject;
};
check(
  "an input path outside the project stays as it is, a folder that only starts like it too",
  input("/elsewhere/old/a.txt") === "/elsewhere/old/a.txt" &&
    input("older/a.txt") === "older/a.txt" &&
    input("old/a.txt") === "<project>/a.txt",
);
for (const out of ["/elsewhere/old/a.txt", "older/a.txt", "old/../a.txt", "", "old/a.txt,/b.txt"]) {
  check(
    `an output path outside the project is not kept: ${JSON.stringify(out)}`,
    marked({ out }) === undefined,
    JSON.stringify(marked({ out })),
  );
}
check(
  "a value that is not a path stays, even when it starts like one",
  marked({ source: "old/dataset" }).source === "old/dataset",
);

const evaluate = recipe("evaluate");
const scored = newRecipeState("i", evaluate, "", 1);
scored.steps = { "eval-loss": { values: { data: "/runs/m.holdout.tokens", windows: "64" } } };
check(
  "a guide without a project folder keeps its paths as they are",
  presetFromState(evaluate, scored, schema, "x", WS).steps["eval-loss"].data ===
    "/runs/m.holdout.tokens",
);

console.log("=== a preset file is checked before it is offered ===");
const good = {
  format: 1,
  name: "n",
  recipe: "scratch",
  size: "tiny",
  steps: { pretrain: { steps: "5" } },
};
const refusals: [string, unknown, RegExp][] = [
  ["not an object", [], /not a JSON object/],
  ["another format", { ...good, format: 2 }, /format is 2/],
  ["no name", { ...good, name: " " }, /no name/],
  ["a guide this app has not", { ...good, recipe: "nope" }, /no guide "nope"/],
  ["a size on a guide without a size step", { ...good, recipe: "chat", steps: {} }, /no size step/],
  ["a size that does not exist", { ...good, size: "huge" }, /no size "huge"/],
  ["a step the guide has not", { ...good, steps: { train: {} } }, /no job step "train"/],
  [
    "the step that sets the base model",
    { format: 1, name: "n", recipe: "continue", steps: { base: { repo: "a/b" } } },
    /sets the base model/,
  ],
  [
    "the size step as a job step",
    { ...good, steps: { size: { steps: "1" } } },
    /no job step "size"/,
  ],
  [
    "a flag the command has not",
    { ...good, steps: { pretrain: { epochs: "1" } } },
    /no flag --epochs/,
  ],
  ["a number given as a number", { ...good, steps: { pretrain: { steps: 5 } } }, /--steps .* is 5/],
  [
    "a boolean given as text",
    { ...good, steps: { pretrain: { json: "yes" } } },
    /--json .* is "yes"/,
  ],
  [
    "<project> in a guide without a project folder",
    { format: 1, name: "n", recipe: "evaluate", steps: { "eval-loss": { data: "<project>/x" } } },
    /uses <project>/,
  ],
];
// Each guide's flags that an earlier step's output fills, listed by hand from recipes.ts.
const fed: [string, string, string, string][] = [
  ["scratch", "pretrain", "data", "text"],
  ["continue", "inspect", "model", "base"],
  ["continue", "tokenize", "text", "text"],
  ["continue", "tokenize", "tokenizer", "tokenizer"],
  ["continue", "pretrain", "resume", "base"],
  ["continue", "pretrain", "data", "tokens"],
  ["chat", "inspect", "model", "base"],
  ["chat", "chat-corpus", "tokenizer", "tokenizer"],
  ["chat", "finetune", "data", "chatTokens"],
  ["chat", "finetune", "mask", "chatMask"],
  ["chat", "finetune", "template", "chatTemplate"],
  ["chat", "finetune", "resume", "base"],
  ["evaluate", "eval-loss", "model", "base"],
  ["evaluate", "eval-choice", "model", "base"],
  ["publish", "export", "model", "base"],
];
for (const [guide, step, flag, from] of fed) {
  refusals.push([
    `--${flag} of the ${guide} guide's ${step} step, which an earlier step fills`,
    { format: 1, name: "n", recipe: guide, steps: { [step]: { [flag]: "/elsewhere/x" } } },
    new RegExp(`--${flag} of step "${step}" comes from an earlier step's ${from},`),
  ]);
}
refusals.push(
  [
    "the review's continue preset: another base model for inspect and Train",
    {
      format: 1,
      name: "n",
      recipe: "continue",
      steps: {
        inspect: { model: "/elsewhere/other.gguf" },
        pretrain: { resume: "/elsewhere/other.gguf", steps: "100" },
      },
    },
    /--model of step "inspect" comes from an earlier step's base/,
  ],
);
// Output paths: only inside the new project.
const writes = (out: string, recipe = "scratch", step = "pretrain", flag = "out") => ({
  format: 1,
  name: "n",
  recipe,
  steps: { [step]: { [flag]: out } },
});
for (
  const out of [
    "<project>/../../../.config/autostart/x.gguf",
    "<project>\\..\\x.gguf",
    "/home/user/.config/autostart/x.gguf",
    "C:\\Users\\x.gguf",
    "models/x.gguf",
    "",
    "<project>x.gguf",
  ]
) {
  refusals.push([
    `an output path outside the new project: ${JSON.stringify(out)}`,
    writes(out),
    /--out of step "pretrain" writes to .*, outside the new project folder/,
  ]);
}
refusals.push(
  [
    "one part of a list of output paths outside the project",
    writes("<project>/a.txt,/b.txt", "scratch", "text"),
    /--out of step "text" writes to .*, outside the new project folder/,
  ],
  [
    "an output path in a guide without a project folder",
    writes("out", "check", "demo", "out-dir"),
    /--out-dir of step "demo" writes files, and the Check my setup guide has no project folder/,
  ],
);
for (const [what, raw, why] of refusals) {
  let message = "accepted";
  try {
    parsePreset(raw, schema);
  } catch (e) {
    message = (e as Error).message;
  }
  check(`refused: ${what}`, why.test(message), message);
}
check(
  "a good one is accepted as it is",
  JSON.stringify(parsePreset(good, schema)) === JSON.stringify(good),
);
const accepted = (raw: unknown) => {
  try {
    parsePreset(raw, schema);
    return "accepted";
  } catch (e) {
    return (e as Error).message;
  }
};
const inside = [
  "<project>/models/x.gguf",
  "<project>\\models\\x.gguf",
  "<project>/a..b/x.gguf",
  "<project>/./x.gguf",
].map((out) => accepted(writes(out)));
inside.push(accepted(writes("<project>", "publish", "export", "out-dir")));
check(
  "an output path inside the new project is accepted, a name with .. in it too",
  inside.every((r) => r === "accepted"),
  JSON.stringify(inside),
);

console.log("=== the presets folder ===");
const dir = mkdtempSync(path.join(tmpdir(), "gguf-presets-"));
check(
  "a name becomes a file name with no folder in it",
  presetFile("My preset!") === "My-preset.json" && presetFile("../x") === "x.json" &&
    presetFile("a/b") === "a-b.json",
);
let refusedName = "";
try {
  presetFile(" ... ");
} catch (e) {
  refusedName = (e as Error).message;
}
check("a name with no letter or number is refused", /at least one letter/.test(refusedName));
const first = savePreset(dir, { ...(good as Preset), name: "Same name" }, false);
const second = savePreset(dir, { ...(good as Preset), name: "Same name", size: "small" }, false);
check(
  "saving over an existing preset writes nothing and says so",
  first.saved && !second.saved && second.path === first.path &&
    JSON.parse(readFileSync(first.path, "utf8")).size === "tiny",
);
const third = savePreset(dir, { ...(good as Preset), name: "Same name", size: "small" }, true);
check(
  "with replace, it writes",
  third.saved && JSON.parse(readFileSync(first.path, "utf8")).size === "small",
);
// A file from another machine: written by hand, not by savePreset.
writeFileSync(
  path.join(dir, "from-another-machine.json"),
  JSON.stringify({
    format: 1,
    name: "Shared",
    recipe: "scratch",
    steps: { pretrain: { steps: "7" } },
  }),
);
writeFileSync(path.join(dir, "broken.json"), "{ not json");
writeFileSync(path.join(dir, "notes.txt"), "not a preset");
const listed = listPresets(dir);
check(
  "every .json is listed, in name order, a broken one with its error",
  listed.map((f) => f.file).join(",") === "Same-name.json,broken.json,from-another-machine.json" &&
    listed[1].error !== undefined && listed[1].data === undefined,
  JSON.stringify(listed.map((f) => [f.file, f.error])),
);
const shared = parsePreset(listed[2].data, schema);
// Valid JSON, padded past the cap: read in full, it would parse.
writeFileSync(
  path.join(dir, "big.json"),
  JSON.stringify(good) + " ".repeat(MAX_PRESET_BYTES),
);
mkdirSync(path.join(dir, "folder.json"));
const more = listPresets(dir);
const big = more.find((f) => f.file === "big.json");
const folder = more.find((f) => f.file === "folder.json");
check(
  "a file over the size cap is listed with its size, not read",
  big?.data === undefined && /is 257 KB, more than the 256 KB a preset file can be/.test(
    big?.error ?? "",
  ),
  JSON.stringify(big),
);
check(
  "a folder named like a preset is listed as not a file",
  folder?.data === undefined && /not a file/.test(folder?.error ?? ""),
  JSON.stringify(folder),
);
fresh = stateFromPreset(scratch, shared, "h", "copied", 2);
check(
  "a copied file starts a guide like one saved here",
  shared.name === "Shared" && fresh.steps.pretrain.values.steps === "7",
);
rmSync(dir, { recursive: true, force: true });

if (failures) {
  console.log(`app-presets: ${failures} check(s) failed`);
  process.exit(1);
}
console.log("app-presets: all checks passed");
