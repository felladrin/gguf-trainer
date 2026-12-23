// `inspect`: what is actually inside a GGUF file.
//
// Answers the questions you need before resuming a checkpoint or filing a bug:
// which architecture, which shape, which quant, does it carry a chat template,
// and what does it think its EOS token is. --json exists because the usual
// caller is a script or an agent, not a person squinting at a table.

import { existsSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { readGGUFFileHeader } from "../gguf/gguf.ts";
import type { GGUFInfo } from "../gguf/gguf.ts";
import { QUANT_NAMES } from "../gguf/quantize.ts";
import { fileSize, writeFileBytes } from "../io.ts";
import { tokenizerFromGGUF } from "../export/load-gguf.ts";
import { CHATML_SPECIALS } from "../data/chat.ts";
import { archFromGGUF } from "../model/registry.ts";
import {
  continuationFlags,
  formatF32,
  readRunRecord,
  runFinished,
  type RunRecordRead,
} from "../train/run-record.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";

// The token and merge arrays are tens of thousands of entries; printing them
// buries everything else and helps nobody.
const BULKY = /^tokenizer\.ggml\.(tokens|merges|token_type|scores)$/;

function die(msg: string): never {
  throw new UsageError(msg);
}

async function run(v: Values) {
  const path = v.str("model");
  if (!v.has("card") && (v.has("evals") || v.has("data-card"))) {
    die("--evals and --data-card need --card: they only add to the model card");
  }
  // Before the header is read, as pretrain refuses a missing --out folder: the
  // write would end the run with a raw ENOENT, and nothing printed before it.
  for (const flag of ["dump-tokenizer", "card"]) {
    if (!v.has(flag)) continue;
    const outDir = dirname(resolve(v.str(flag)));
    if (!existsSync(outDir)) die(`the folder of --${flag} does not exist: ${outDir}`);
  }
  // The header alone: everything printed here is metadata, tensor names, dims
  // and types. The desktop app runs this on every model page view, and a full
  // read of a multi-GB checkpoint would load every weight to print none of them.
  const g = await readGGUFFileHeader(path).catch(unreadable(`cannot read ${path}`));
  const size = await fileSize(path);

  // The corpus commands reuse the base model's vocab verbatim (a new one would not
  // match the frozen embedding matrix), and they read it from a sibling
  // .tokenizer.json. A downloaded checkpoint carries its vocab in GGUF metadata
  // instead, so without this there is no way to get from one to the other.
  let dumped: Record<string, unknown> | undefined;
  if (v.has("dump-tokenizer")) {
    const out = v.str("dump-tokenizer");
    const t = tokenizerFromGGUF(g);
    await writeFileBytes(out, new TextEncoder().encode(JSON.stringify(t)));
    // chat-corpus refuses a vocab that cannot encode these three atomically, so
    // say now rather than after a dataset download. Same constant it checks.
    const atomic = CHATML_SPECIALS.filter((x) => t.specials?.includes(x));
    dumped = {
      path: out,
      tokens: t.tokens.length,
      merges: t.merges.length,
      specials: t.specials?.length ?? 0,
      eosId: t.eosId,
      chatml: atomic.length === CHATML_SPECIALS.length,
    };
    if (!v.bool("json")) {
      console.log(
        `wrote ${out}: ${t.tokens.length} tokens, ${t.merges.length} merges, ` +
          `${t.specials?.length ?? 0} specials, eos ${t.eosId}`,
      );
      console.log(
        atomic.length === CHATML_SPECIALS.length
          ? "ChatML present: this vocab can drive `chat-corpus`"
          : `ChatML incomplete (${atomic.join(" ") || "none"}): \`chat-corpus\` will refuse it`,
      );
    }
    // Deliberately no early return: the "Resume with:" line below is what the
    // fine-tune step needs, and a recipe that dumps the vocab wants both.
  }

  const meta: Record<string, unknown> = {};
  for (const [k, val] of g.metadata) {
    if (BULKY.test(k)) {
      meta[k] = `[${Array.isArray(val) ? val.length : "?"} entries, omitted]`;
    } else if (k === "tokenizer.chat_template") {
      meta[k] = v.bool("full") ? val : `[${String(val).length} chars, omitted]`;
    } else meta[k] = val;
  }

  let params = 0;
  for (const t of g.tensors) params += t.dims.reduce((a, b) => a * b, 1);
  const facts = modelFacts(g);

  if (v.has("card")) {
    const out = v.str("card");
    await writeFileBytes(out, new TextEncoder().encode(await modelCard(v, g, path, params, facts)));
    if (!v.bool("json")) console.log(`Wrote card ${out}`);
  }

  if (v.bool("json")) {
    // The scripts that drive a resume off --json need the same flags the text
    // branch prints; the gate that consumes them refuses to guess them.
    let resume: string | undefined;
    try {
      resume = resumeFlags(g);
    } catch {
      resume = undefined;
    }
    console.log(JSON.stringify(
      {
        file: path,
        bytes: size,
        ggufVersion: g.version,
        tensorCount: g.tensors.length,
        parameterCount: params,
        ...facts,
        metadata: meta,
        tensors: v.bool("tensors")
          ? g.tensors.map((t) => ({ name: t.name, dims: t.dims, type: t.type }))
          : undefined,
        dumpTokenizer: dumped,
        resume,
      },
      // A 64-bit metadata value no number holds exactly is a bigint, which
      // JSON cannot carry: it goes out as its exact decimal string.
      (_, x) => typeof x === "bigint" ? x.toString() : x,
      2,
    ));
    return;
  }

  console.log(`${path}: GGUF v${g.version}, ${(size / 1e6).toFixed(1)} MB`);
  console.log(`${g.tensors.length} tensors, ${(params / 1e6).toFixed(1)}M parameters\n`);
  for (const [k, val] of Object.entries(meta)) console.log(`  ${k} = ${val}`);

  // A checkpoint is only resumable if its architecture flags match exactly, so
  // print the flags that rebuild this exact shape. The architecture owns that
  // list, because only it knows which of its fields are load-bearing.
  try {
    const arch = archFromGGUF(g);
    console.log(`\n${arch.describe(arch.configFromGGUF(g))}`);
    console.log(`\nResume with:\n  ${resumeFlags(g)}`);
  } catch (e) {
    console.log(`\n(cannot resume this file: ${(e as Error).message})`);
  }

  if (v.bool("tensors")) {
    console.log("");
    for (const t of g.tensors) console.log(`  ${t.name.padEnd(40)}[${t.dims.join(", ")}]`);
  }
}

/**
 * The facts the text output prints in prose, as fields, so a caller (the
 * desktop app's model page, the model card) need not parse prose. Each is
 * undefined when the file cannot answer it, as --json's resume is.
 */
function modelFacts(g: GGUFInfo) {
  let architecture: string | undefined, summary: string | undefined;
  let contextLength: number | undefined;
  try {
    const arch = archFromGGUF(g);
    const cfg = arch.configFromGGUF(g);
    architecture = arch.name;
    summary = arch.describe(cfg);
    contextLength = cfg.maxSeq;
  } catch {
    architecture = undefined;
  }
  let vocabSize: number | undefined, chatml: boolean | undefined;
  try {
    const t = tokenizerFromGGUF(g);
    vocabSize = t.tokens.length;
    chatml = CHATML_SPECIALS.every((x) => t.specials?.includes(x));
  } catch {
    vocabSize = undefined;
  }
  return { architecture, summary, contextLength, vocabSize, chatml };
}

const n = (x: number) => x.toLocaleString("en-US");
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const code = (x: string) => `\`${x}\``;
const table = (rows: [string, string][]) =>
  ["| Field | Value |", "| --- | --- |", ...rows.map(([k, val]) => `| ${k} | ${val} |`)].join("\n");

async function readJson(file: string): Promise<Record<string, unknown>> {
  const text = await Bun.file(file).text().catch(unreadable(`cannot read ${file}`));
  try {
    const doc = JSON.parse(text);
    if (doc && typeof doc === "object" && !Array.isArray(doc)) return doc;
  } catch {
    // Refused below, with the same message as a JSON value that is not an object.
  }
  return die(`${file} is not a JSON object`);
}

/**
 * The data cards \`tokenize\` and \`corpus\` write beside a data file
 * (\`<file>.card.json\`), checked against the run record before any of them is
 * quoted: the record names the data only by file name and total size, so a
 * card for other data would otherwise pass for this model's.
 */
async function dataCards(files: string[], record: RunRecordRead, model: string) {
  if (record.kind !== "record") {
    die(
      `--data-card: ${basename(model)} has no run record to check a data card against` +
        (record.kind === "invalid" ? ` (${record.message})` : ""),
    );
  }
  const r = record.record;
  const cards: { file: string; card: Record<string, unknown> }[] = [];
  for (const file of files) {
    const card = await readJson(file);
    if (card.format !== 1 || (card.kind !== "tokens" && card.kind !== "text")) {
      die(
        `${file}: data card format ${card.format} kind ${card.kind} is not one this version reads (format 1, tokens or text)`,
      );
    }
    if (card.kind === "tokens" && card.tokenizer !== r.tokenizer) {
      die(`${file}: its tokenizer ${card.tokenizer} is not the run record's ${r.tokenizer}`);
    }
    cards.push({ file, card });
  }
  const named = cards.map((c) => String(c.card.file)).sort().join(",");
  const bytes = cards.reduce((sum, c) => sum + Number(c.card.bytes), 0);
  if (named !== r.data.split(",").sort().join(",") || bytes !== r.dataBytes) {
    die(
      `the data card(s) name ${named} (${bytes} bytes), which does not match the run record: ` +
        `${r.data} (${r.dataBytes} bytes)`,
    );
  }
  return cards;
}

type EvalRow = { file: string; cells: [string, string, string] };

/** One row per \`eval-loss --json\` or \`eval-choice --json\` result, refused if it scored another model. */
async function evalRows(files: string[], record: RunRecordRead, model: string): Promise<EvalRow[]> {
  const rows: EvalRow[] = [];
  for (const file of files) {
    const e = await readJson(file);
    const num = (k: string) => typeof e[k] === "number";
    const str = (k: string) => typeof e[k] === "string";
    const loss = str("model") && str("data") && str("region") && num("loss") &&
      num("perplexity");
    const choice = str("model") && str("task") && num("shots") && num("items") && num("acc") &&
      num("accNorm") && num("chance");
    if (!loss && !choice) die(`${file} is not an eval-loss or eval-choice --json result`);
    if (basename(e.model as string) !== basename(model)) {
      die(`${file}: it scored ${basename(e.model as string)}, not ${basename(model)}`);
    }
    // --out is overwritten at every checkpoint, so the name alone does not say
    // which weights were scored; a result that records its step must match, and
    // null (the scored file had no run record) cannot be this recorded checkpoint.
    if (e.step !== undefined) {
      const at = record.kind === "record" ? record.record.step : undefined;
      if ((e.step ?? undefined) !== at) {
        const scored = e.step === null ? "a file with no recorded step" : `step ${e.step}`;
        const here = at === undefined ? "no recorded step" : `step ${at}`;
        die(`${file}: it scored ${scored}, but ${basename(model)} is at ${here}`);
      }
    }
    rows.push({
      file,
      cells: loss
        ? [
          "eval-loss",
          // scoredTokens means positions scored only beside regionTokens; before
          // #160 named that field, scoredTokens held the region size, so a file
          // without it gets no count rather than the region shown as scored.
          num("regionTokens") && num("scoredTokens")
            ? `${code(basename(e.data as string))} (${e.region}, ${
              n(e.regionTokens as number)
            } tokens), ${n(e.scoredTokens as number)} positions scored`
            : `${code(basename(e.data as string))} (${e.region})`,
          `loss ${(e.loss as number).toFixed(4)}, perplexity ${
            (e.perplexity as number).toFixed(2)
          }`,
        ]
        : [
          "eval-choice",
          `${e.task}, ${e.shots}-shot, ${n(e.items as number)} items`,
          `acc ${pct(e.acc as number)}, acc_norm ${pct(e.accNorm as number)} (chance ${
            pct(e.chance as number)
          })`,
        ],
    });
  }
  return rows;
}

/**
 * The markdown model card. Every value is read from the file, its run record,
 * the files beside it, or the data cards and eval results named on the command
 * line; a value none of them holds says so instead of being filled in.
 */
async function modelCard(
  v: Values,
  g: GGUFInfo,
  model: string,
  params: number,
  facts: ReturnType<typeof modelFacts>,
): Promise<string> {
  const record = readRunRecord(g);
  // Every source is checked before the card is written, so a refusal leaves no card.
  const cards = v.has("data-card")
    ? await dataCards(v.str("data-card").split(","), record, model)
    : null;
  const evals = v.has("evals") ? await evalRows(v.str("evals").split(","), record, model) : [];

  const meta = (k: string) => g.metadata.get(k);
  const known = <T>(x: T | undefined, f: (x: T) => string) => x === undefined ? "unknown" : f(x);
  const name = typeof meta("general.name") === "string"
    ? meta("general.name") as string
    : undefined;
  const template = meta("tokenizer.chat_template");
  const eos = meta("tokenizer.ggml.eos_token_id");
  const out: string[] = [
    `# ${name ?? basename(model)}`,
    "",
    `Model card for ${
      code(basename(model))
    }, written by \`inspect --card\`. Every value comes from ` +
    "the file, its run record, the files beside it, or the data cards and eval results named " +
    'with `--data-card` and `--evals`. "Not recorded" and "unknown" mean none of them holds it.',
    "",
    "## Model",
    "",
    table([
      ["Architecture", facts.architecture ?? "unknown"],
      ["Shape", facts.summary ?? "unknown"],
      ["Parameters", n(params)],
      ["Context length", known(facts.contextLength, (x) => `${n(x)} tokens`)],
      ["Vocabulary", known(facts.vocabSize, (x) => `${n(x)} tokens`)],
      ["ChatML specials", known(facts.chatml, (x) => (x ? "yes" : "no"))],
      [
        "Chat template",
        typeof template === "string" ? `embedded (${n(template.length)} characters)` : "none",
      ],
      ["EOS token id", typeof eos === "number" ? String(eos) : "unknown"],
    ]),
    "",
    "## Training",
    "",
  ];
  if (record.kind === "record") {
    const r = record.record;
    out.push(table([
      ["Mode", r.mode],
      ["Step", `${n(r.step)} of ${n(r.steps)} (${runFinished(r) ? "finished" : "unfinished"})`],
      // A checkpoint's record names the step it was written after, and a final export's the
      // count, so either way the weights hold min(step + 1, steps) steps.
      [
        "Tokens seen",
        `${n(Math.min(r.step + 1, r.steps) * r.batch * r.seqLen)} ` +
        "(steps trained x batch x sequence length)",
      ],
      ["Batch", n(r.batch)],
      ["Sequence length", n(r.seqLen)],
      ["Learning rate", `${formatF32(r.lr)} (aux ${formatF32(r.auxLr)})`],
      ["LoRA rank", r.loraRank === 0 ? "0 (all weights trained)" : `${r.loraRank} (LoRA adapters)`],
      ["Data", `${r.data.split(",").map(code).join(", ")}, ${n(r.dataBytes)} bytes`],
      ["Tokenizer fingerprint", code(r.tokenizer)],
    ]));
  } else if (record.kind === "invalid") {
    out.push(`Not readable: ${record.message}.`);
  } else {
    out.push("Not recorded: this file has no gguf-trainer run record (`gguf_trainer.run.*`).");
  }

  out.push("", "## Data", "");
  if (!cards) {
    out.push(
      record.kind === "record"
        ? "Not recorded: no data card was passed with `--data-card`."
        : "Not recorded: no run record names the training data.",
    );
  }
  for (const { file, card } of cards ?? []) {
    const rows: [string, string][] = [
      ["File", code(String(card.file))],
      ["Kind", String(card.kind)],
      ["Bytes", n(Number(card.bytes))],
    ];
    if (card.kind === "tokens") {
      rows.push(["Tokens", typeof card.tokens === "number" ? n(card.tokens) : "not recorded"]);
      rows.push([
        "Vocabulary",
        typeof card.vocabSize === "number" ? `${n(card.vocabSize)} tokens` : "not recorded",
      ]);
    }
    // A tokens card quotes the text cards of its inputs; a text card carries its own corpus.
    const texts = card.kind === "tokens"
      ? ((card.inputs ?? []) as { card?: Record<string, unknown> | null }[]).map((i) =>
        i.card ?? undefined
      )
      : [card];
    const sources = texts.flatMap((
      t,
    ) => ((t?.corpus as { sources?: Record<string, unknown>[] } | undefined)?.sources ?? []));
    out.push(`From ${code(basename(file))}:`, "", table(rows), "");
    out.push(
      sources.length === 0 ? "Sources: not recorded." : [
        "| Dataset | License | Hub main commit at download |",
        "| --- | --- | --- |",
        ...sources.map((x) => `| ${x.id} | ${x.license} | ${code(String(x.hubMainSha))} |`),
      ].join("\n"),
      "",
    );
  }
  if (cards) out.pop();

  out.push("", "## Evaluation", "");
  out.push(
    evals.length === 0
      ? "Not recorded: no `eval-loss --json` or `eval-choice --json` result was passed with `--evals`."
      : [
        "| Eval | Data or task | Result | Source |",
        "| --- | --- | --- | --- |",
        ...evals.map((e) => `| ${e.cells.join(" | ")} | ${code(basename(e.file))} |`),
      ].join("\n"),
  );

  // export names each quant <name>.<QUANT>.gguf in one folder; the sizes are measured.
  const dir = dirname(model);
  const files = [model, ...QUANT_NAMES.map((q) => join(dir, `${name}.${q.toUpperCase()}.gguf`))]
    .filter((f, i) =>
      i === 0 || (name !== undefined && f !== join(dir, basename(model)) && existsSync(f))
    );
  out.push("", "## Files", "", "| File | Size |", "| --- | --- |");
  for (const f of files) out.push(`| ${code(basename(f))} | ${n(await fileSize(f))} bytes |`);
  return `${out.join("\n")}\n`;
}

/**
 * The exact flags that rebuild this checkpoint's shape, derived from its own
 * config so a new architecture gets this for free.
 */
export function resumeFlags(g: GGUFInfo): string {
  const arch = archFromGGUF(g);
  // oxlint-disable-next-line typescript/no-explicit-any
  const cfg = arch.configFromGGUF(g) as any;
  const parts = [`--arch ${arch.name}`, `--hidden ${cfg.hiddenSize}`, `--layers ${cfg.nLayers}`];
  const optional: [string, string][] = [
    ["head-dim", "headDim"],
    ["heads", "nHeads"],
    ["kv-heads", "nKVHeads"],
    ["ffn-dim", "ffnDim"],
    ["window", "slidingWindow"],
    ["swa-pattern", "swaPattern"],
    ["max-seq", "maxSeq"],
    ["rms-eps", "rmsEps"],
    ["rope-base", "ropeBase"],
    ["rope-base-local", "ropeBaseLocal"],
  ];
  const owned = new Set(arch.flags.map((f) => f.name));
  for (const [flag, key] of optional) {
    // Print a flag only when this architecture actually has that field and can
    // take it back: --window means nothing to an architecture without windows.
    if (cfg[key] !== undefined && (owned.has(flag) || flag === "head-dim" || flag === "max-seq")) {
      parts.push(`--${flag} ${cfg[key]}`);
    }
  }
  // Boolean knobs print only on the side the flag sets: tied is the default, so
  // a checkpoint with its own output head is the one that needs the flag.
  if (cfg.tieEmbeddings === false && owned.has("untied-embeddings")) {
    parts.push("--untied-embeddings");
  }
  // An unfinished run also needs its recorded schedule to continue rather than
  // start a new one (agents.md, invariant 6).
  const record = readRunRecord(g);
  if (record.kind === "record" && !runFinished(record.record)) {
    parts.push(continuationFlags(record.record));
  }
  return parts.join(" ");
}

export const inspectCommand: Command = {
  name: "inspect",
  group: "ship a model",
  gpu: false,
  summary: "Print a GGUF file's metadata, shape and resume flags; optionally extract its vocab.",
  details:
    `The "Resume with:" line is the point: it prints the exact architecture flags \`pretrain\`
and \`finetune\` need to continue that checkpoint, plus the recorded schedule flags when a
run record says the run is unfinished. A mismatch there is the most common reason a resume
aborts.

--dump-tokenizer writes that checkpoint's vocab out as a .tokenizer.json. Every corpus
command reuses the base model's vocab verbatim rather than training a new one, so this
is the step that makes a DOWNLOADED checkpoint usable: convert it to GGUF, dump its
tokenizer, then point \`chat-corpus --tokenizer\` at the result.

--card writes a markdown model card for a release: shape and tokenizer from the file, the
run from its run record, the quants beside it with their measured sizes, and the data card
(--data-card) and eval results (--evals, from \`eval-loss --json\` or \`eval-choice --json\`)
when passed, each checked against the file. A value no source holds says "not recorded".`,
  examples: [
    "inspect --model Minueza-3-95M-Base.F32.gguf",
    "inspect --model model.gguf --json",
    "inspect --model smollm2.gguf --dump-tokenizer data/smollm2.tokenizer.json",
    "inspect --model release/My-Model.F32.gguf --card release/README.md --evals piqa.json",
  ],
  flags: [
    {
      name: "model",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the GGUF file to read",
    },
    { name: "json", type: "boolean", describe: "machine-readable output" },
    {
      name: "dump-tokenizer",
      type: "string",
      placeholder: "PATH",
      path: "file-out",
      describe:
        "write the checkpoint's vocab as a .tokenizer.json, so `chat-corpus` and `finetune` can " +
        "encode a corpus against a downloaded model",
    },
    { name: "tensors", type: "boolean", describe: "also list every tensor name and shape" },
    {
      name: "full",
      type: "boolean",
      describe: "print the chat template in full instead of its length",
    },
    {
      name: "card",
      type: "string",
      placeholder: "PATH",
      path: "file-out",
      describe:
        "also write a markdown model card: shape, tokenizer, run record, data, evals and the " +
        "exports beside the file, each from a recorded or measured source",
    },
    {
      name: "data-card",
      type: "string",
      placeholder: "PATH[,PATH]",
      path: "file-in",
      describe:
        "the .card.json data card(s) of the training data, for --card; checked against the run record",
    },
    {
      name: "evals",
      type: "string",
      placeholder: "PATH[,PATH]",
      path: "file-in",
      describe: "eval-loss or eval-choice --json result(s) of this model, for --card",
    },
  ],
  run: run,
};
