// Build a varied, general-domain pretraining corpus for the FIRST *instructable*
// Gemma3 base: the blend that replaces TinyStories once the pipeline is proven.
// TinyStories teaches grammar on a toy vocabulary; it cannot support real instruct
// tuning. The mix here mirrors what open-weight models pretrain on: filtered web
// as the bulk, plus code, math, and synthetic-textbook density.
//
//   - web  (~58%)  allenai/c4 (en): Colossal Cleaned Common Crawl
//   - text (~18%)  HuggingFaceTB/cosmopedia-100k: synthetic Phi-style textbooks
//   - code (~14%)  code-search-net/code_search_net (python): transfers to general reasoning
//   - math (~10%)  open-web-math/open-web-math: math-dense web
//
// The code share is Python alone: CodeSearchNet's Python functions, collected from
// GitHub for its 2019 paper. Its card says it removed every repository with no
// license or one that does not permit redistribution, so copyleft code can be in
// it. Each row names its repository, path and URL, but not its license. The
// ungated multi-language code sets checked for it (the-stack-smol-xl, olmo-mix-1124's
// starcoder, Common Pile's stackv2) are converted to Parquet only in part and sorted
// by language, and this reader takes shards in order, so a share of one of them
// would be the first language or two (Ada, Assembly, C). Copies of The Stack with
// no repository per row are not used either: The Stack's terms ask users to follow
// each file's license and to take in opt-out removals, which needs the provenance.
//
// Rationale for a web-dominant blend with code+math+synthetic supplements:
// OLMo 2 / Dolma, Qwen2.5, Phi ("Textbooks Are All You Need"), and the WSD-decay
// data-injection trick from MiniCPM / Xmodel-2. This is compute-bound on one APU
// (~0.28 st/s), so we target a few-hundred-MB SLICE, not trillions of tokens. That is
// Phi's quality-over-quantity lever, not scale.
//
// Documents are shuffled and concatenated with the "<|endoftext|>" marker that
// `tokenize` and raw `pretrain` split on. Each part is kept under ~480 MB so the
// whole-file readers work unchanged (V8 caps a single string at ~512 MB); a multi-GB
// corpus is built as SEVERAL parts (-p1, -p2, …), each downloaded in one continuous
// pass (shards are fetched once; leftover docs roll into the next part). `tokenize
// --text` and raw `pretrain --data` accept the whole part list.
//
//   bun cli.ts corpus --size-mb 400 --out corpus/blend.txt --parts 1 --source id:config:field
//   bun cli.ts corpus --smoke                     # tiny end-to-end self-test
//
// --size-mb is PER PART. With --parts 1 the output is exactly --out; with more,
// the files are --out with -p1 … -pN inserted before the extension.
//
// Raw `pretrain` trains the shared tokenizer inline on a sample of part 1;
// `tokenize` reuses an existing tokenizer and never trains one. Shuffling makes
// that sample a representative cross-section of the whole blend, so the frozen
// vocab covers the real-world text the instruct stage will need. NOTE: blending a
// small fraction of ChatML instruct data into the WSD *decay* phase (the MiniCPM/Xmodel-2
// trick) is a training-wiring change in `pretrain` (see --inject), tracked separately,
// not done here.

import { asyncBufferFromUrl, parquetReadObjects } from "hyparquet";
import { fetchDatasetInfo, fetchParquetUrls, fetchRepoDataFiles } from "../data/hf.ts";
import { cardPath, type CardSource, fileSha256, writeCard } from "../data/card.ts";
import { fileSize, removeIfPresent } from "../io.ts";
import { basename } from "node:path";
import { parseDataFile, type Row } from "../data/parse.ts";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";
import { mulberry32 } from "../model/autograd.ts";

const DOC_SEP = "<|endoftext|>"; // boundary marker `tokenize` splits documents on
const MIN_DOC_CHARS = 100; // drop fragments; keeps the blend substantive
const V8_STRING_CAP_MB = 480; // stay under V8's ~512 MB single-string ceiling

export interface Source {
  id: string; // HF "owner/name"
  config: string; // HF config (subset)
  split: string; // usually "train"
  field: string; // text-bearing column
  weight: number; // fraction of the target size
}

/** Parse a `--source` list: `id:config:field[:weight]`, comma-separated.
 * Weights are relative (each source gets `weight / sum` of the part size),
 * and an entry without one is weight 1, as a single `--source` was. A
 * malformed entry, a non-positive or non-numeric weight, or a repeated
 * dataset and config is refused before any download. */
export function parseSources(arg: string): Source[] {
  if (!arg) die(`--source must be "id:config:field[:weight]", got ${JSON.stringify(arg)}`);
  const seen = new Set<string>();
  const sources = arg.split(",").map((entry) => {
    const parts = entry.split(":");
    const [id, config, field, weightArg] = parts;
    if (parts.length < 3 || parts.length > 4 || !id || !config || !field) {
      die(
        `--source entry ${JSON.stringify(entry)} in ${
          JSON.stringify(arg)
        } must be "id:config:field[:weight]"`,
      );
    }
    let weight = 1;
    if (weightArg !== undefined) {
      weight = Number(weightArg);
      if (!Number.isFinite(weight) || weight <= 0) {
        die(
          `--source entry ${JSON.stringify(entry)} has weight ${JSON.stringify(weightArg)}; ` +
            `a weight must be a number greater than 0`,
        );
      }
    }
    const key = `${id}:${config}`;
    if (seen.has(key)) {
      die(`--source lists dataset ${id} [${config}] twice`);
    }
    seen.add(key);
    return { id, config, split: "train", field, weight };
  });
  sourceWeightSum(sources);
  return sources;
}

function sourceWeightSum(sources: Source[]): number {
  const sum = sources.reduce((s, x) => s + x.weight, 0);
  if (!Number.isFinite(sum) || sum <= 0) {
    die("source weights must have a finite, positive sum");
  }
  return sum;
}

/** Char budget per source for a part of `targetMB` MB: `weight / sum` of it. */
export function sourceBudgets(sources: Source[], targetMB: number): number[] {
  const wsum = sourceWeightSum(sources);
  return sources.map((s) => targetMB * 1e6 * (s.weight / wsum));
}

// The default blend (weights sum to 1). Each is parquet-served with small enough
// shards to pull incrementally; the loop stops once a source meets its budget.
export const BLEND: Source[] = [
  { id: "allenai/c4", config: "en", split: "train", field: "text", weight: 0.58 },
  {
    id: "HuggingFaceTB/cosmopedia-100k",
    config: "default",
    split: "train",
    field: "text",
    weight: 0.18,
  },
  {
    id: "code-search-net/code_search_net",
    config: "python",
    split: "train",
    field: "whole_func_string",
    weight: 0.14,
  },
  {
    id: "open-web-math/open-web-math",
    config: "default",
    split: "train",
    field: "text",
    weight: 0.10,
  },
];

// Small sources for the `smoke` self-test: exercises the full
// fetch -> parse -> extract -> shuffle -> stream-write -> verify path cheaply.
// Two configs of the blend's own code source, read by range a row batch at a
// time, so the self-test also checks that it answers.
export const SMOKE: Source[] = [
  {
    id: "code-search-net/code_search_net",
    config: "python",
    split: "train",
    field: "whole_func_string",
    weight: 0.5,
  },
  {
    id: "code-search-net/code_search_net",
    config: "go",
    split: "train",
    field: "whole_func_string",
    weight: 0.5,
  },
];

function die(msg: string): never {
  throw new UsageError(msg);
}
/** Pull the text field from a row, falling back to the usual text-bearing columns
 * so a mis-named field degrades gracefully rather than silently emitting nothing. */
function extractText(row: Row, field: string): string | null {
  const named = row[field];
  if (typeof named === "string" && named.length > 0) return named;
  for (const k of ["text", "content", "code", "raw", "document"]) {
    const v = row[k];
    if (typeof v === "string" && v.length > 0) return v;
  }
  return null;
}

/** Strip embedded doc markers (else they'd forge false boundaries) and trim. */
function cleanDoc(s: string): string {
  return s.replaceAll(DOC_SEP, " ").trim();
}

/** Rows per ranged read. Big enough to amortize the request, small enough that a
 * part's budget stops the transfer early. */
const ROW_BATCH = 20000;

/** Stream one parquet shard by HTTP RANGE, a row batch at a time, pulling only
 * the text column. Whole-shard downloads do not scale: FineWeb-Edu ships 2.15 GB
 * shards, which both waste bandwidth (a 480 MB part needs a fraction of one) and
 * overflow the single-buffer read the old path used. */
async function* parquetRowStream(url: string, field: string): AsyncGenerator<Row> {
  const file = await asyncBufferFromUrl({ url });
  for (let start = 0;; start += ROW_BATCH) {
    const rows = await parquetReadObjects({
      file,
      columns: [field],
      rowStart: start,
      rowEnd: start + ROW_BATCH,
    }) as Row[];
    if (!rows.length) return;
    for (const row of rows) yield row;
    if (rows.length < ROW_BATCH) return; // last batch of the shard
  }
}

/** A source's data file URLs: the Datasets Server's Parquet, or the repo's raw
 * data files when it has none. */
async function sourceUrls(src: Source): Promise<string[]> {
  let urls = await fetchParquetUrls(src.id, src.config, src.split);
  if (!urls.length) {
    // Not auto-converted to Parquet: fall back to the repo's raw data files.
    urls = (await fetchRepoDataFiles(src.id, src.split)).map((f) => f.url);
  }
  if (!urls.length) die(`no data files for ${src.id} [${src.config}/${src.split}]`);
  return urls;
}

/** Stream cleaned docs for one source, shard by shard. Download position lives
 * in the generator, so consecutive parts continue where the last one stopped
 * and every shard is fetched exactly once. */
async function* docStream(src: Source, urls: string[]): AsyncGenerator<string> {
  for (let s = 0; s < urls.length; s++) {
    const name = urls[s].split("/").pop();
    console.log(`  [${src.id}] shard ${s + 1}/${urls.length} (${name}) …`);
    let rows: AsyncGenerator<Row> | Row[];
    if (urls[s].includes(".parquet")) {
      rows = parquetRowStream(urls[s], src.field);
    } else {
      const resp = await fetch(urls[s]);
      if (!resp.ok) die(`fetch ${urls[s]} -> ${resp.status} ${resp.statusText}`);
      rows = await parseDataFile(urls[s], new Uint8Array(await resp.arrayBuffer()));
    }
    for await (const row of rows) {
      const t = extractText(row, src.field);
      if (!t) continue;
      const doc = cleanDoc(t);
      if (doc.length < MIN_DOC_CHARS) continue;
      yield doc;
    }
  }
}

/** Pull docs from a source stream until the char budget is met (or it runs dry). */
async function collectPart(
  src: Source,
  gen: AsyncGenerator<string>,
  budgetChars: number,
): Promise<string[]> {
  const docs: string[] = [];
  let chars = 0;
  while (chars < budgetChars) {
    const { value, done } = await gen.next();
    if (done) {
      console.log(
        `    (${src.id} exhausted at ${(chars / 1e6).toFixed(1)}M chars, under the ${
          (budgetChars / 1e6).toFixed(0)
        }M budget)`,
      );
      break;
    }
    docs.push(value);
    chars += value.length;
  }
  console.log(
    `    [${src.id}] ${docs.length} docs, ${(chars / 1e6).toFixed(1)}M / ${
      (budgetChars / 1e6).toFixed(0)
    }M chars`,
  );
  return docs;
}

/** In-place Fisher-Yates with a seeded PRNG (deterministic across runs). */
function shuffle<T>(a: T[], seed: number): void {
  const rand = mulberry32(seed);
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = a[i];
    a[i] = a[j];
    a[j] = tmp;
  }
}

/** outPath for part p: unchanged when parts==1, else -pN before the extension. */
function partPath(outPath: string, p: number, parts: number): string {
  if (parts === 1) return outPath;
  const dot = outPath.lastIndexOf(".");
  return dot < 0
    ? `${outPath}-p${p + 1}`
    : `${outPath.slice(0, dot)}-p${p + 1}${outPath.slice(dot)}`;
}

/** Stream docs to disk one at a time (never join into a single >512 MB string),
 * then verify the on-disk size and the presence of doc boundaries. */
async function writePart(path: string, docs: string[]): Promise<number> {
  const fs = await import("node:fs");
  const enc = new TextEncoder();
  const sep = enc.encode(`\n${DOC_SEP}\n`);
  const fd = fs.openSync(path, "w");
  let bytesOut = 0;
  try {
    for (const doc of docs) {
      const b = enc.encode(doc);
      fs.writeSync(fd, b);
      fs.writeSync(fd, sep);
      bytesOut += b.length + sep.length;
    }
  } finally {
    fs.closeSync(fd);
  }
  const mb = bytesOut / 1e6;
  if (mb > V8_STRING_CAP_MB) {
    console.log(
      `  WARNING: ${mb.toFixed(0)} MB exceeds the ~${V8_STRING_CAP_MB} MB whole-file read cap; ` +
        `\`tokenize\` and raw \`pretrain\` read each part whole. Lower --size-mb, or raise --parts.`,
    );
  }

  // Self-check: reopen and confirm the file is the size we wrote and carries the
  // boundary marker (so the downstream doc split will actually find documents).
  const stat = fs.statSync(path);
  if (stat.size !== bytesOut) die(`size mismatch: wrote ${bytesOut}, on disk ${stat.size}`);
  const head = new Uint8Array(Math.min(1_000_000, stat.size));
  const rfd = fs.openSync(path, "r");
  try {
    fs.readSync(rfd, head, 0, head.length, 0);
  } finally {
    fs.closeSync(rfd);
  }
  const headText = new TextDecoder().decode(head);
  if (!headText.includes(DOC_SEP)) die(`no ${DOC_SEP} marker found in ${path} head`);
  console.log(
    `  Wrote ${path}: ${mb.toFixed(1)} MB, ${docs.length} docs ` +
      `(${headText.split(DOC_SEP).length - 1} boundaries in the first MB ✓)`,
  );
  return bytesOut;
}

async function run(v: Values) {
  const smoke = v.bool("smoke");
  // --source replaces the whole blend with a list of datasets, weighted, for
  // a continual-pretrain slice or a custom mix. One weightless entry is the
  // old single-dataset shape.
  const sourceArg = v.opt("source");
  const sources = smoke ? SMOKE : (sourceArg !== undefined ? parseSources(sourceArg) : BLEND);
  const targetMB = smoke ? 1 : v.num("size-mb");
  const outPath = v.opt("out") ??
    (smoke ? "corpus/pretrain-smoke.txt" : "corpus/pretrain-blend.txt");
  const seed = v.num("seed");
  const parts = smoke ? 2 : v.num("parts");
  if (targetMB <= 0) die(`--size-mb must be > 0, got ${targetMB}`);
  if (!Number.isInteger(parts) || parts < 1) {
    die(`--parts must be a positive integer, got ${parts}`);
  }

  const wsum = sourceWeightSum(sources);
  console.log("=== Felladrin's GGUF Trainer +∞ :: pretraining corpus blend ===\n");
  // Read each dataset's license and main commit before downloading anything, for
  // the data card beside every part: a run that cannot record where its text
  // came from stops here, not after the download.
  const date = new Date().toISOString();
  const infos = new Map<string, { license: string; hubMainSha: string }>();
  for (const s of sources) {
    if (infos.has(s.id)) continue;
    try {
      infos.set(s.id, await fetchDatasetInfo(s.id));
    } catch (e) {
      throw new Error(
        `cannot read the Hub metadata of ${s.id} for its data card: ${(e as Error).message}`,
      );
    }
  }
  // List every source's data files before downloading any, too: a dataset the
  // Datasets Server will not serve (it answers 501 for one that ships a loading
  // script) stops the run here, not after the sources before it downloaded.
  const urlLists: string[][] = [];
  for (const s of sources) {
    try {
      urlLists.push(await sourceUrls(s));
    } catch (e) {
      if (e instanceof UsageError) throw e;
      throw new Error(
        `cannot list the data files of ${s.id} [${s.config}/${s.split}]: ${(e as Error).message}`,
      );
    }
  }
  const cardSources: CardSource[] = sources.map((s) => ({
    id: s.id,
    config: s.config,
    split: s.split,
    field: s.field,
    weight: s.weight,
    ...infos.get(s.id)!,
  }));
  console.log(
    `Target ~${targetMB} MB x ${parts} part(s), seed ${seed}, ${sources.length} sources` +
      (smoke ? " (SMOKE self-test)" : "") + ":",
  );
  for (const s of sources) {
    console.log(
      `  ${(s.weight / wsum * 100).toFixed(0).padStart(3)}%  ${s.id} [${s.config}]  ` +
        `license ${infos.get(s.id)!.license}`,
    );
  }

  const t0 = Date.now();
  const gens = sources.map((s, i) => docStream(s, urlLists[i]));
  let totalBytes = 0, totalDocs = 0, totalChars = 0;
  for (let p = 0; p < parts; p++) {
    console.log(`\n--- part ${p + 1}/${parts} ---`);
    const perSource: string[][] = [];
    const budgets = sourceBudgets(sources, targetMB);
    for (let i = 0; i < sources.length; i++) {
      perSource.push(await collectPart(sources[i], gens[i], budgets[i]));
    }
    const docs = perSource.flat();
    if (docs.length === 0) die(`part ${p + 1} collected no documents (all sources exhausted?)`);
    totalDocs += docs.length;
    totalChars += docs.reduce((s, d) => s + d.length, 0);
    shuffle(docs, seed + p);
    const path = partPath(outPath, p, parts);
    // The old card described the file about to be overwritten.
    await removeIfPresent(cardPath(path));
    totalBytes += await writePart(path, docs);
    await writeCard(path, {
      format: 1,
      kind: "text",
      file: basename(path),
      bytes: await fileSize(path),
      sha256: await fileSha256(path),
      docs: docs.length,
      date,
      corpus: { sources: cardSources, sizeMb: targetMB, parts, part: p + 1, seed, smoke },
    });
    console.log(`  Card: ${cardPath(path)}`);
  }

  const estTokens = totalChars / 4.2; // ~4.2 chars/token for byte-level BPE on English
  console.log(
    `\nTotal: ${(totalBytes / 1e6).toFixed(1)} MB across ${parts} part(s), ${totalDocs} docs, ` +
      `~${(estTokens / 1e6).toFixed(0)}M tokens est. in ${((Date.now() - t0) / 1000).toFixed(0)}s`,
  );
  console.log("\n=== corpus blend OK ===");
}

export const corpusCommand: Command = {
  name: "corpus",
  group: "prepare data",
  gpu: false,
  summary: "Download and shuffle a pretraining corpus from Hugging Face datasets.",
  details: `Writes one plain-text file (or several parts) of shuffled documents separated by
<|endoftext|>, which is what \`tokenize\` and raw \`pretrain\` expect.

Beside each part it writes <part>.card.json: the sources with the license their Hub
metadata declares ("unknown" when none) and the Hub's main commit when the download
started (the download is not pinned to it), --size-mb, --parts, --seed, the date, and the
part's byte size, SHA-256 and document count. \`tokenize\` carries it into the token file's
card, and refuses a part whose SHA-256 no longer matches its card.

It reads every source's Hub metadata and lists its data files before the first download,
so a dataset that cannot be read stops the run before anything is fetched.

The default blend mirrors what open-weight models pretrain on: filtered web as the bulk,
plus Python code, math and synthetic textbooks. Use --source to pull from your own list
instead: a comma-separated list of \`id:config:field[:weight]\` entries, weighted by \`weight / sum\`
and shuffled together, so a custom mix goes through the same one shuffle and one data
card as the built-in blend. A single entry without a weight pulls one dataset, which is
the right shape for continual pretraining, where you want one corpus's effect isolated.

--smoke runs a tiny end-to-end self-test (about 1 MB, two parts) to check network, parsing
and disk before starting a real multi-GB download.`,
  examples: [
    "corpus --smoke",
    "corpus --size-mb 400 --out corpus/blend.txt",
    "corpus --source HuggingFaceFW/fineweb-edu:sample-10BT:text --size-mb 450 --parts 5 --out corpus/fineweb.txt",
    "corpus --source a/x:default:text:0.7,b/y:python:content:0.3 --size-mb 400 --out corpus/mix.txt",
  ],
  flags: [
    {
      name: "out",
      type: "string",
      placeholder: "PATH",
      path: "file-out",
      describe:
        "output text file; with --parts > 1, the part number is inserted before the extension",
    },
    {
      name: "size-mb",
      type: "number",
      default: 400,
      describe: "target megabytes PER PART (keep under ~480, the trainer reads a part whole)",
    },
    {
      name: "parts",
      type: "number",
      default: 1,
      describe: "split the corpus into this many files",
    },
    {
      name: "source",
      type: "string",
      placeholder: "ID:CONFIG:FIELD",
      describe:
        "use a comma-separated list of datasets instead of the default blend, `id:config:field[:weight]`, e.g. HuggingFaceFW/fineweb-edu:sample-10BT:text:0.7,b/y:python:content:0.3",
    },
    {
      name: "seed",
      type: "number",
      default: 1234,
      describe: "shuffle seed; the same seed reproduces the same corpus",
    },
    {
      name: "smoke",
      type: "boolean",
      describe: "tiny self-test download instead of a real corpus",
    },
  ],
  run: run,
};
