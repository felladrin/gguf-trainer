// The guided recipes: agents.md "Recipes" as steps a person can click through.
//
// Every step runs one CLI command, or asks for a file or a choice; the app has
// no second way to do anything. Each step's files feed the next step's flags,
// and the paths are relative to the workspace folder, under one project folder
// per recipe, so the main process resolves them the same way for every step.

import { buildArgv, type FormValues } from "./argv.ts";
import type { CliCommand, CliSchema, PathKind } from "./schema.ts";

export type Outputs = Record<string, string>;

export interface RecipeCtx {
  project: string;
  outputs: Outputs;
  schema: CliSchema;
}

export interface SizePreset {
  id: string;
  label: string;
  blurb: string;
  values: FormValues;
  /** Parameters, when a published model documents them; otherwise pretrain prints them at start. */
  params: number | null;
}

interface BaseStep {
  id: string;
  title: string;
  /** Why this step exists, in plain words. */
  purpose: string;
  /** A warning or a reason from agents.md, shown beside the step. */
  note?: string;
  /** A step that may be skipped (the evaluation steps). */
  optional?: boolean;
}

export interface JobStep extends BaseStep {
  kind: "job";
  command: string;
  /** Flags shown up front; the rest sit under "More options". */
  main: (ctx: RecipeCtx) => string[];
  prefill: (ctx: RecipeCtx) => FormValues;
  /** Flags the recipe sets and nobody may edit, with the reason shown beside them. */
  locked?: (ctx: RecipeCtx) => { argv: string[]; reason: string } | null;
  /** Instead of running the command, the user can hand in a file of their own. */
  alternative?: {
    label: string;
    /** The file field's label and the help line under it. */
    fieldLabel: string;
    help: string;
    pathKind: PathKind;
    output: string;
    placeholder: string;
    /** The step opens on the own file, with the command as the other choice. */
    first?: boolean;
  };
  /**
   * A list to pick one flag's value from, read by a quick query (runQuick) that
   * writes nothing: the .gguf files of a model repo, for fetch-model's --file.
   */
  choose?: {
    flag: string;
    label: string;
    argv: (values: FormValues) => string[];
    choices: (stdout: string) => { value: string; label: string }[];
  };
  /** What this step hands to later steps, from its values and its stdout. */
  outputs?: (values: FormValues, stdout: string[]) => Outputs;
  /** After the step: a reason to stop the recipe here, or null to go on. */
  gate?: (outputs: Outputs) => string | null;
  /** The corpus this step reads, offered to `preview` before the step runs. */
  preview?: (ctx: RecipeCtx) => string;
}

export interface PickStep extends BaseStep {
  kind: "pick";
  label: string;
  pathKind: PathKind;
  output: string;
  placeholder: string;
}

export interface SizeStep extends BaseStep {
  kind: "size";
  presets: SizePreset[];
}

export interface ChatStep extends BaseStep {
  kind: "chat";
}

export type RecipeStep = JobStep | PickStep | SizeStep | ChatStep;

export interface Recipe {
  id: string;
  title: string;
  blurb: string;
  /** Whether the recipe asks for a project folder name (every recipe that writes files). */
  project: boolean;
  steps: RecipeStep[];
}

const val = (v: FormValues, k: string) => (typeof v[k] === "string" ? (v[k] as string).trim() : "");

/** The text files `corpus` writes: --out itself, or -p1 … -pN before the extension. */
export function corpusParts(out: string, parts: number): string[] {
  if (parts <= 1) return [out];
  const dot = out.lastIndexOf(".");
  const slash = Math.max(out.lastIndexOf("/"), out.lastIndexOf("\\"));
  return Array.from(
    { length: parts },
    (_, p) => dot > slash ? `${out.slice(0, dot)}-p${p + 1}${out.slice(dot)}` : `${out}-p${p + 1}`,
  );
}

/** The `preview` query a data step runs on its corpus, through runQuick. */
export function previewArgv(data: string, samples: string): string[] {
  return ["preview", "--data", data, "--samples", samples];
}

/** The stdout of `inspect --json`, as the object it printed. */
export function inspectFromStdout(stdout: string[]): Record<string, unknown> {
  const text = stdout.join("\n");
  const start = text.indexOf("{");
  if (start < 0) throw new Error("inspect printed no JSON");
  return JSON.parse(text.slice(start));
}

/** The resume line `inspect` prints, as argv. Its values have no spaces. */
export function resumeFlagsArgv(resume: string): string[] {
  return resume.trim().split(/\s+/).filter(Boolean);
}

/** The corpus size in tokens, from the document `tokenize --json` printed. */
export function tokenCount(stdout: string[]): number | null {
  const text = stdout.join("\n").trim();
  // A run without --json printed prose: the size is then unknown, not guessed.
  if (!text.startsWith("{")) return null;
  const n = (JSON.parse(text) as { tokenCount?: unknown }).tokenCount;
  return typeof n === "number" ? n : null;
}

export interface Budget {
  tokens: number;
  /** Times the run reads the corpus, when its size is known. */
  epochs: number | null;
  tokensPerParam: number | null;
}

/** Tokens seen = steps x batch x seq-len (agents.md, invariant 5). */
export function budget(
  steps: number,
  batch: number,
  seqLen: number,
  corpusTokens: number | null,
  params: number | null,
): Budget {
  const tokens = steps * batch * seqLen;
  return {
    tokens,
    epochs: corpusTokens && corpusTokens > 0 ? tokens / corpusTokens : null,
    tokensPerParam: params && params > 0 ? tokens / params : null,
  };
}

const ARCH_FLAGS = [
  "arch",
  "hidden",
  "layers",
  "head-dim",
  "heads",
  "kv-heads",
  "ffn-dim",
  "window",
  "swa-pattern",
  "max-seq",
  "rms-eps",
  "rope-base",
  "rope-base-local",
  "untied-embeddings",
];

const command = (s: CliSchema, name: string): CliCommand => {
  const c = s.commands.find((x) => x.name === name);
  if (!c) throw new Error(`the CLI has no ${name} command`);
  return c;
};

/** The architecture flags `pretrain` has, for the Custom size. */
export const archFlags = (s: CliSchema) =>
  ARCH_FLAGS.filter((f) => command(s, "pretrain").flags.some((x) => x.name === f));

export const SIZE_PRESETS: SizePreset[] = [
  {
    id: "tiny",
    label: "Tiny (a quick test)",
    blurb:
      "Two small layers and 30 short steps. It learns almost nothing, but it shows the whole loop working in a few minutes.",
    values: {
      hidden: "128",
      layers: "2",
      "head-dim": "32",
      "seq-len": "128",
      batch: "2",
      steps: "30",
    },
    params: null,
  },
  {
    id: "small",
    label: "Small, 95M (the Minueza-3 shape: hidden 640, 12 layers)",
    blurb:
      "The shape of the published Minueza-3-95M-Base, with the settings agents.md uses to train it from scratch. A real run: days to weeks of training.",
    values: {
      hidden: "640",
      layers: "12",
      "seq-len": "2048",
      batch: "8",
      lr: "0.01",
      steps: "88000",
    },
    params: 94.7e6,
  },
  {
    id: "custom",
    label: "Custom",
    blurb: "Set every architecture flag yourself.",
    values: {},
    params: null,
  },
];

const BUDGET_NOTE =
  "Tokens seen = steps x batch x seq-len. 20 tokens per parameter is Chinchilla-optimal, and the " +
  "published Minueza-3 base saw 20.6; the strongest small models saw hundreds to thousands. " +
  "A quick experiment here is about 100M tokens (agents.md, Hardware reality).";
const LOCKED_REASON =
  "These are the exact flags inspect printed for this checkpoint. --resume needs every one of them " +
  "to match, or it stops before training (agents.md, invariant 2), so they cannot be edited here.";

function textStep(): JobStep {
  return {
    kind: "job",
    id: "text",
    title: "Get text",
    purpose:
      "Download and shuffle a text corpus from a Hugging Face dataset, or use a .txt file of your own.",
    command: "corpus",
    main: () => ["source", "size-mb", "parts"],
    prefill: (c) => ({ out: `${c.project}/corpus/corpus.txt` }),
    alternative: {
      label: "Use my own .txt file",
      fieldLabel: "Text file (.txt)",
      help: "Documents inside it can be separated by <|endoftext|> lines.",
      pathKind: "file-in",
      output: "text",
      placeholder: "PATH",
    },
    outputs: (v) => ({
      text: corpusParts(val(v, "out"), Number(val(v, "parts") || "1")).join(","),
    }),
  };
}

function tokenizeOutputs(v: FormValues, stdout: string[]): Outputs {
  const out = val(v, "out");
  const n = tokenCount(stdout);
  return {
    tokens: `${out}.tokens`,
    tokenizer: `${out}.tokenizer.json`,
    ...(n === null ? {} : { corpusTokens: String(n) }),
  };
}

const lockedFromInspect = (c: RecipeCtx) =>
  c.outputs.resume ? { argv: resumeFlagsArgv(c.outputs.resume), reason: LOCKED_REASON } : null;

function inspectStep(
  dump: (c: RecipeCtx) => string,
  purpose: string,
  gate?: JobStep["gate"],
): JobStep {
  return {
    kind: "job",
    id: "inspect",
    title: "Read the model",
    purpose,
    command: "inspect",
    main: () => [],
    prefill: (c) => ({ model: c.outputs.base ?? "", json: true, "dump-tokenizer": dump(c) }),
    outputs: (v, stdout) => {
      const j = inspectFromStdout(stdout);
      return {
        tokenizer: val(v, "dump-tokenizer"),
        resume: String(j.resume ?? ""),
        summary: String(j.summary ?? ""),
        chatml: String(j.chatml === true),
      };
    },
    gate,
  };
}

/** The `fetch-model --list --json` query for a repo, which downloads nothing. */
export const ggufListArgv = (repo: string) => ["fetch-model", "--repo", repo, "--list", "--json"];

/** The choices in what `fetch-model --list --json` printed: each .gguf with its size. */
export function ggufChoices(stdout: string): { value: string; label: string }[] {
  const doc = JSON.parse(stdout) as {
    ggufs: { file: string; bytes: number; optstateBytes: number | null }[];
  };
  const mb = (n: number) => `${(n / 1e6).toFixed(1)} MB`;
  return doc.ggufs.map((g) => ({
    value: g.file,
    label: `${g.file}, ${mb(g.bytes)}${
      g.optstateBytes === null ? "" : `, with its optimizer state (${mb(g.optstateBytes)})`
    }`,
  }));
}

/** The model file `fetch-model --json` downloaded, from the document it printed. */
export function fetchedModel(stdout: string[]): string {
  const text = stdout.join("\n");
  const start = text.indexOf("{");
  if (start < 0) throw new Error("fetch-model printed no JSON");
  const model = (JSON.parse(text.slice(start)) as { model?: unknown }).model;
  if (typeof model !== "string") throw new Error("fetch-model's JSON names no model");
  return model;
}

/**
 * The first step of the continue and chat guides: a .gguf of your own, or one
 * that fetch-model downloads from a Hugging Face model repo. The opposite of
 * the text step, where the own file is the other choice.
 */
const modelStep = (title: string, purpose: string): JobStep => ({
  kind: "job",
  id: "base",
  title,
  purpose,
  note:
    'The download works for public repos that already hold a .gguf. A safetensors checkpoint needs llama.cpp\'s convert_hf_to_gguf.py first (agents.md, "Fine-tune a downloaded checkpoint").',
  command: "fetch-model",
  main: () => ["repo", "file"],
  prefill: (c) => ({
    repo: "Felladrin/Minueza-3-95M-Base",
    file: "Minueza-3-95M-Base.F32.gguf",
    "out-dir": `${c.project}/base`,
    json: true,
  }),
  alternative: {
    label: "Use my own .gguf file",
    fieldLabel: "Model file (.gguf)",
    help: "Pick the file, or type its path.",
    pathKind: "file-in",
    output: "base",
    placeholder: "PATH",
    first: true,
  },
  choose: {
    flag: "file",
    label: "List the repo's .gguf files",
    argv: (v) => ggufListArgv(val(v, "repo")),
    choices: ggufChoices,
  },
  outputs: (_v, stdout) => ({ base: fetchedModel(stdout) }),
});

const pickModel = (title: string, purpose: string): PickStep => ({
  kind: "pick",
  id: "base",
  title,
  purpose,
  label: "Model file (.gguf)",
  pathKind: "file-in",
  output: "base",
  placeholder: "PATH",
});

export function recipes(): Recipe[] {
  return [
    {
      id: "check",
      title: "Check my setup",
      blurb: "Train a tiny model on your GPU for a few seconds and check every file it writes.",
      project: false,
      steps: [{
        kind: "job",
        id: "demo",
        title: "Run the install check",
        purpose:
          "This trains a tiny model on a toy corpus, exports it three ways and reads each file back. If it passes, the trainer works on this machine.",
        command: "demo",
        main: () => [],
        prefill: () => ({}),
      }],
    },
    {
      id: "scratch",
      title: "Train a new model from scratch",
      blurb: "From raw text to a base model: get text, pick a size, train.",
      project: true,
      steps: [
        textStep(),
        {
          kind: "size",
          id: "size",
          title: "Choose a model size",
          purpose:
            "The shape of the model. A bigger model needs more text and much more time to be worth training.",
          note: BUDGET_NOTE,
          presets: SIZE_PRESETS,
        },
        {
          kind: "job",
          id: "pretrain",
          title: "Train",
          purpose:
            "Train the model on the text. It builds a tokenizer with a fixed cap of 16384 tokens (smaller on a small sample), reserves curriculum specials, holds out the last 1% of the tokens as a .holdout.tokens file it never trains on, and writes checkpoints so a stopped run can resume.",
          note: BUDGET_NOTE +
            " Turn on --keep-checkpoints to keep every checkpoint file instead of overwriting one file. Each kept save adds one GGUF copy; the single .optstate sidecar is overwritten in place.",
          command: "pretrain",
          preview: (c) => c.outputs.text ?? "",
          main: (c) =>
            c.outputs.size === "custom"
              ? [...archFlags(c.schema), "steps", "seq-len", "batch", "keep-checkpoints"]
              : ["steps", "seq-len", "batch", "keep-checkpoints"],
          prefill: (c) => ({
            data: c.outputs.text ?? "",
            holdout: "1",
            out: `${c.project}/models/${c.project}.gguf`,
            ...SIZE_PRESETS.find((p) => p.id === c.outputs.size)?.values,
          }),
          outputs: (v) => ({ model: val(v, "out") }),
        },
      ],
    },
    {
      id: "continue",
      title: "Continue training a model",
      blurb: "Train a model you already have on more text, keeping its shape and its vocabulary.",
      project: true,
      steps: [
        modelStep(
          "Pick the model",
          "The GGUF to continue. Its optimizer state (.optstate) is used too when it sits beside the file.",
        ),
        inspectStep(
          (c) => `${c.project}/data/corpus.tokenizer.json`,
          "Read the model's shape, and write its vocabulary where the next steps will reuse it. Tokenizing new text with any other vocabulary breaks the model (agents.md, invariant 1).",
        ),
        textStep(),
        {
          kind: "job",
          id: "tokenize",
          title: "Tokenize the text with the model's vocabulary",
          purpose:
            "Turn the text into tokens with the vocabulary from the model itself, which the last step wrote beside the output prefix. The last 1% of the tokens goes to a .holdout.tokens file that training never reads, for the evaluate guide.",
          note:
            "agents.md calls this the step that goes wrong. Tokenize now requires the base tokenizer explicitly and aborts before training a fresh vocab when it is missing.",
          command: "tokenize",
          preview: (c) => c.outputs.text ?? "",
          main: () => ["tokenizer"],
          prefill: (c) => ({
            text: c.outputs.text ?? "",
            out: `${c.project}/data/corpus`,
            tokenizer: c.outputs.tokenizer ?? "",
            holdout: "1",
            json: true,
          }),
          outputs: tokenizeOutputs,
        },
        {
          kind: "job",
          id: "pretrain",
          title: "Train",
          purpose: "Continue training from the model's own weights and optimizer state.",
          note:
            "Keep --steps the same across resumes: the learning-rate schedule is derived from it (agents.md, invariant 6). " +
            "Turn on --keep-checkpoints to keep every checkpoint file instead of overwriting one file. Each kept save adds one GGUF copy; the single .optstate sidecar is overwritten in place.",
          command: "pretrain",
          main: () => ["steps", "seq-len", "batch", "lr", "keep-checkpoints"],
          prefill: (c) => ({
            resume: c.outputs.base ?? "",
            data: c.outputs.tokens ?? "",
            out: `${c.project}/models/${c.project}.gguf`,
          }),
          locked: lockedFromInspect,
          outputs: (v) => ({ model: val(v, "out") }),
        },
      ],
    },
    {
      id: "chat",
      title: "Fine-tune for chat",
      blurb: "Teach a base model to follow a conversation, from a chat dataset.",
      project: true,
      steps: [
        modelStep(
          "Pick the base model",
          "The GGUF to fine-tune. Its vocabulary has to carry the ChatML tokens.",
        ),
        inspectStep(
          (c) => `${c.project}/data/base.tokenizer.json`,
          "Read the model's shape and write its vocabulary, then check that the vocabulary carries ChatML.",
          (o) =>
            o.chatml === "true"
              ? null
              : 'This model\'s vocabulary does not carry ChatML (<|im_start|>, <|im_end|>, <|endoftext|>) as single tokens, so chat-corpus would refuse it. The base tokenizer must already carry ChatML; raw-text pretrain reserves CURRICULUM_SPECIALS inline when training a new base (agents.md, "Fine-tune a downloaded checkpoint").',
        ),
        {
          kind: "job",
          id: "chat-corpus",
          title: "Build the chat data",
          purpose:
            "Turn conversations into training tokens, plus a mask so the model only learns from the assistant's turns.",
          command: "chat-corpus",
          main: () => ["data", "max-rows"],
          prefill: (c) => ({
            data: "HuggingFaceTB/smol-smoltalk",
            tokenizer: c.outputs.tokenizer ?? "",
            out: `${c.project}/data/chat`,
          }),
          outputs: (v) => {
            const out = val(v, "out");
            return {
              chatTokens: `${out}.tokens`,
              chatMask: `${out}.mask`,
              chatTemplate: `${out}.template.txt`,
            };
          },
        },
        {
          kind: "job",
          id: "finetune",
          title: "Fine-tune",
          purpose: "Train the base on the conversations, supervising only the assistant turns.",
          note:
            'The learning rate starts at a tenth of pretraining\'s. Fine-tuning nudges a base model; at the pretraining rate it overwrites it (agents.md, "Fine-tune for chat").',
          command: "finetune",
          preview: (c) => c.outputs.chatTokens ?? "",
          main: () => ["steps", "lr", "seq-len", "batch"],
          prefill: (c) => {
            const lr = command(c.schema, "pretrain").flags.find((f) => f.name === "lr")?.default;
            return {
              data: c.outputs.chatTokens ?? "",
              mask: c.outputs.chatMask ?? "",
              template: c.outputs.chatTemplate ?? "",
              resume: c.outputs.base ?? "",
              out: `${c.project}/models/${c.project}-chat.gguf`,
              steps: "300",
              ...(typeof lr === "number" ? { lr: String(lr / 10) } : {}),
            };
          },
          locked: lockedFromInspect,
          outputs: (v) => ({ model: val(v, "out") }),
        },
      ],
    },
    {
      id: "evaluate",
      title: "Evaluate a model",
      blurb: "Score a checkpoint on held-out text and on a benchmark, or talk to it.",
      project: false,
      steps: [
        pickModel("Pick the model", "The GGUF to score."),
        {
          kind: "job",
          id: "eval-loss",
          title: "Loss on held-out text",
          purpose:
            "The average loss on fixed windows of a token file. Same seed, same windows: directly comparable across checkpoints.",
          note:
            'Pick the .holdout.tokens file that the scratch or continue guide wrote beside its token file (tokenize or pretrain --holdout): the model never trained on it, and --holdout 1 scores all of it. The tail of the training file is text the run has already seen (agents.md, "Evaluate").',
          optional: true,
          command: "eval-loss",
          main: () => ["data", "holdout", "windows"],
          // --json: the comparison view reads the recorded result.
          prefill: (c) => ({ model: c.outputs.base ?? "", holdout: "1", json: true }),
        },
        {
          kind: "job",
          id: "eval-choice",
          title: "A multiple-choice benchmark",
          purpose:
            "Score the model on a benchmark. At these sizes the scores sit near chance (25.0), so read the trend across checkpoints, not one number.",
          optional: true,
          command: "eval-choice",
          main: () => ["task", "limit"],
          prefill: (c) => ({ model: c.outputs.base ?? "", limit: "500", json: true }),
        },
        {
          kind: "chat",
          id: "chat",
          title: "Talk to it",
          purpose: "Type a prompt and read what the model writes after it.",
          optional: true,
        },
      ],
    },
    {
      id: "publish",
      title: "Publish a model",
      blurb: "Export a checkpoint under a release name, with smaller quantized copies.",
      project: true,
      steps: [
        pickModel("Pick the checkpoint", "The GGUF to release."),
        {
          kind: "job",
          id: "export",
          title: "Export",
          purpose:
            "Write the release files under their release name. The f32 copy is checked byte for byte against the checkpoint.",
          note:
            "--copy-optstate puts the optimizer state beside the F32 file, so others can continue training from the release.",
          command: "export",
          main: () => ["name", "quants", "copy-optstate"],
          prefill: (c) => ({
            model: c.outputs.base ?? "",
            name: c.project,
            "copy-optstate": true,
            "out-dir": `${c.project}/release`,
          }),
          outputs: (v) => ({ release: val(v, "out-dir") }),
        },
      ],
    },
  ];
}

// --- A recipe in progress --------------------------------------------------------

export interface StepState {
  /** What the user changed on top of the prefill. */
  values: FormValues;
  /** For a step with an alternative: the file the user handed in instead. */
  alternative?: string;
  jobId?: string;
  /** Every value the step's job ran with, prefill included: its outputs are read from these. */
  ran?: FormValues;
  status?: "done" | "skipped" | "blocked";
  /** Why the recipe stopped at this step. */
  blocked?: string;
}

export interface RecipeState {
  id: string;
  recipe: string;
  project: string;
  createdAt: number;
  updatedAt: number;
  current: number;
  outputs: Outputs;
  steps: Record<string, StepState>;
}

export function newRecipeState(
  id: string,
  recipe: Recipe,
  project: string,
  at: number,
  outputs: Outputs = {},
): RecipeState {
  return {
    id,
    recipe: recipe.id,
    project,
    createdAt: at,
    updatedAt: at,
    current: 0,
    outputs,
    steps: {},
  };
}

export const ctxOf = (state: RecipeState, schema: CliSchema): RecipeCtx => ({
  project: state.project,
  outputs: state.outputs,
  schema,
});

/**
 * The values and the argv a job step runs with: the prefill from earlier steps,
 * the user's changes on top, and the locked flags appended once. A locked flag
 * is removed from the values first, so it can never appear twice.
 */
export function stepArgv(
  step: JobStep,
  state: RecipeState,
  schema: CliSchema,
): { values: FormValues; argv: string[]; locked: string[] } {
  const ctx = ctxOf(state, schema);
  const cmd = command(schema, step.command);
  const values: FormValues = { ...step.prefill(ctx), ...state.steps[step.id]?.values };
  const locked = step.locked?.(ctx)?.argv ?? [];
  for (const t of locked) if (t.startsWith("--")) delete values[t.slice(2)];
  return { values, argv: [...buildArgv(cmd, values), ...locked], locked };
}

/**
 * The state after a step finished: its outputs merged in for later steps, and
 * the recipe moved on, or stopped at a gate. `stdout` is the job's output; an
 * alternative or a pick step passes the chosen file instead.
 */
export function completeStep(
  recipe: Recipe,
  state: RecipeState,
  index: number,
  result: { values?: FormValues; stdout?: string[]; file?: string; preset?: string },
  at: number,
): RecipeState {
  const step = recipe.steps[index];
  let outputs: Outputs = {};
  if (step.kind === "pick") outputs = { [step.output]: result.file ?? "" };
  else if (step.kind === "size") outputs = { size: result.preset ?? "" };
  else if (step.kind === "job" && result.file !== undefined && step.alternative) {
    outputs = { [step.alternative.output]: result.file };
  } else if (step.kind === "job" && step.outputs) {
    outputs = step.outputs(result.values ?? {}, result.stdout ?? []);
  }
  const merged = { ...state.outputs, ...outputs };
  const blocked = step.kind === "job" ? step.gate?.(merged) ?? null : null;
  const prev = state.steps[step.id] ?? { values: {} };
  return {
    ...state,
    updatedAt: at,
    outputs: merged,
    current: blocked ? index : Math.min(index + 1, recipe.steps.length - 1),
    steps: {
      ...state.steps,
      [step.id]: blocked
        ? { ...prev, status: "blocked", blocked }
        : { ...prev, status: "done", blocked: undefined },
    },
  };
}

/** The model a finished recipe produced or worked on, for the model page. */
export const recipeModel = (s: RecipeState): string | null =>
  s.outputs.model ?? s.outputs.base ?? null;

// --- Presets -----------------------------------------------------------------------

/** In a preset, the old project folder's name; a new guide puts its own project there. */
export const PROJECT_MARK = "<project>";

/**
 * A guide's settings, to start another guide of the same recipe with them: what
 * the user changed on each job step and the size step's choice. Never a picked
 * file, a step's own file (`alternative`), the step that sets the base model, a
 * flag an earlier step fills or a locked flag: those come from the new guide's
 * base and machine. Output paths are only ever inside the new project.
 */
export interface Preset {
  format: 1;
  name: string;
  recipe: string;
  /** The size step's choice, a SIZE_PRESETS id, for a recipe with a size step. */
  size?: string;
  /** Each job step's changed values. A path in the old project starts with PROJECT_MARK. */
  steps: Record<string, FormValues>;
}

/** A step that sets the base model: picks it, or fetches it with the own file as the other choice. */
const setsBase = (step: RecipeStep) =>
  step.kind === "pick" || (step.kind === "job" && step.alternative?.output === "base");

/**
 * The flags a job step fills from earlier steps' outputs (the base model, the
 * text, the token files), each with the output's name: the step's own prefill,
 * run on outputs that read as their names.
 */
function fedFlags(step: JobStep, schema: CliSchema): Map<string, string> {
  const outputs = new Proxy({}, {
    get: (_t, k) => (typeof k === "string" ? `<output:${k}>` : undefined),
  }) as Outputs;
  const fed = new Map<string, string>();
  for (const [flag, v] of Object.entries(step.prefill({ project: "", outputs, schema }))) {
    const from = typeof v === "string" ? /<output:([^>]+)>/.exec(v)?.[1] : undefined;
    if (from) fed.set(flag, from);
  }
  return fed;
}

/** Whether every comma-separated part is `<project>` or under it, with no ".." segment. */
const inProject = (value: string) =>
  value.split(",").every((part) => {
    const p = part.trim();
    return (p === PROJECT_MARK || p.startsWith(`${PROJECT_MARK}/`) ||
      p.startsWith(`${PROJECT_MARK}\\`)) && !p.split(/[\\/]/).includes("..");
  });

/** Each comma-separated path under `project` (workspace-relative or absolute), with PROJECT_MARK for it. */
function markProject(value: string, project: string, workspace: string): string {
  const roots = [project, `${workspace}/${project}`, `${workspace}\\${project}`];
  return value.split(",").map((part) => {
    const p = part.trim();
    for (const root of roots) {
      if (p === root) return PROJECT_MARK;
      if (p.startsWith(`${root}/`) || p.startsWith(`${root}\\`)) {
        return PROJECT_MARK + p.slice(root.length);
      }
    }
    return part;
  }).join(",");
}

/** The preset a guide's state makes. */
export function presetFromState(
  recipe: Recipe,
  s: RecipeState,
  schema: CliSchema,
  name: string,
  workspace: string,
): Preset {
  const ctx = ctxOf(s, schema);
  const steps: Record<string, FormValues> = {};
  for (const step of recipe.steps) {
    if (step.kind !== "job" || setsBase(step)) continue;
    const cmd = command(schema, step.command);
    const locked = new Set(
      (step.locked?.(ctx)?.argv ?? []).filter((t) => t.startsWith("--")).map((t) => t.slice(2)),
    );
    const fed = fedFlags(step, schema);
    const kept: FormValues = {};
    for (const [k, v] of Object.entries(s.steps[step.id]?.values ?? {})) {
      if (locked.has(k) || fed.has(k)) continue;
      const path = cmd.flags.find((f) => f.name === k)?.path;
      const value = typeof v === "string" && path && s.project
        ? markProject(v, s.project, workspace)
        : v;
      if (path?.endsWith("-out") && !(recipe.project && inProject(String(value)))) continue;
      kept[k] = value;
    }
    if (Object.keys(kept).length) steps[step.id] = kept;
  }
  const size = recipe.steps.some((st) => st.kind === "size") ? s.outputs.size : undefined;
  return { format: 1, name, recipe: recipe.id, ...(size ? { size } : {}), steps };
}

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/**
 * A preset file's JSON, checked against the recipes and the CLI this app has:
 * a file from another machine or another version can name a guide, a step or a
 * flag that is not here. Throws with what is wrong.
 */
export function parsePreset(raw: unknown, schema: CliSchema): Preset {
  if (!isObject(raw)) throw new Error("it is not a JSON object");
  if (raw.format !== 1) throw new Error(`its format is ${JSON.stringify(raw.format)}, not 1`);
  if (typeof raw.name !== "string" || !raw.name.trim()) throw new Error("it has no name");
  const recipe = recipes().find((r) => r.id === raw.recipe);
  if (!recipe) throw new Error(`this app has no guide "${raw.recipe}"`);
  if (raw.size !== undefined) {
    if (!recipe.steps.some((st) => st.kind === "size")) {
      throw new Error(`the ${recipe.title} guide has no size step`);
    }
    if (!SIZE_PRESETS.some((p) => p.id === raw.size)) {
      throw new Error(`there is no size "${raw.size}"`);
    }
  }
  if (!isObject(raw.steps)) throw new Error("its steps are not an object");
  const steps: Record<string, FormValues> = {};
  for (const [id, values] of Object.entries(raw.steps)) {
    const step = recipe.steps.find((st) => st.id === id);
    if (step?.kind !== "job") throw new Error(`the ${recipe.title} guide has no job step "${id}"`);
    if (setsBase(step)) {
      throw new Error(`step "${id}" sets the base model, which a preset leaves to the new guide`);
    }
    if (!isObject(values)) throw new Error(`step "${id}" is not an object`);
    const cmd = command(schema, step.command);
    const fed = fedFlags(step, schema);
    for (const [k, v] of Object.entries(values)) {
      const flag = cmd.flags.find((f) => f.name === k);
      if (!flag) throw new Error(`${cmd.name} has no flag --${k}`);
      if (typeof v !== (flag.type === "boolean" ? "boolean" : "string")) {
        throw new Error(`--${k} of step "${id}" is ${JSON.stringify(v)}`);
      }
      if (fed.has(k)) {
        throw new Error(
          `--${k} of step "${id}" comes from an earlier step's ${fed.get(k)}, ` +
            "which a preset leaves to the new guide",
        );
      }
      // A file from elsewhere writes only into the new project, never beside it.
      if (flag.path?.endsWith("-out")) {
        if (!recipe.project) {
          throw new Error(
            `--${k} of step "${id}" writes files, and the ${recipe.title} guide has no project folder`,
          );
        }
        if (!inProject(v as string)) {
          throw new Error(
            `--${k} of step "${id}" writes to ${JSON.stringify(v)}, outside the new project folder`,
          );
        }
      }
      if (!recipe.project && typeof v === "string" && v.includes(PROJECT_MARK)) {
        throw new Error(`--${k} uses ${PROJECT_MARK}, but the ${recipe.title} guide has none`);
      }
    }
    steps[id] = values as FormValues;
  }
  return {
    format: 1,
    name: raw.name.trim(),
    recipe: recipe.id,
    ...(typeof raw.size === "string" ? { size: raw.size } : {}),
    steps,
  };
}

/** A new guide's state with a preset's values in, its paths moved into `project`. */
export function stateFromPreset(
  recipe: Recipe,
  preset: Preset,
  id: string,
  project: string,
  at: number,
): RecipeState {
  const s = newRecipeState(id, recipe, project, at, preset.size ? { size: preset.size } : {});
  const reroot = (v: string | boolean) =>
    typeof v === "string"
      ? v.split(",").map((p) =>
        p.trim().startsWith(PROJECT_MARK) ? project + p.trim().slice(PROJECT_MARK.length) : p
      ).join(",")
      : v;
  for (const [stepId, values] of Object.entries(preset.steps)) {
    s.steps[stepId] = {
      values: Object.fromEntries(Object.entries(values).map(([k, v]) => [k, reroot(v)])),
    };
  }
  return s;
}
