// `preview`: the first samples of a corpus, before a GPU day goes into it.
//
// docs/design.md ranks data quality above every other lever at small scale, and
// a .tokens file is opaque. This prints the first documents of a raw text
// corpus as they are, or of a .tokens file decoded through the
// <prefix>.tokenizer.json beside it (agents.md, invariant 1), so wrong
// language, repeats and damage show before tokenizing or training.
//
// Samples are not repaired. The PTB rules (src/data/detokenize.ts) only count
// the lines they would change, because a repaired preview would hide the damage
// it exists to show; scripts/detokenize-corpus.ts is the repair.

import { basename } from "node:path";
import { BPETokenizer } from "../tokenizer/bpe.ts";
import type { TokenizerData } from "../tokenizer/bpe.ts";
import { checkTokenFileId, diskTokenSource, tokenBytes } from "../data/tokens.ts";
import { detokenizeLine } from "../data/detokenize.ts";
import { openReader, readFileTextIfPresent } from "../io.ts";
import type { RandomReader } from "../io.ts";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";

const DOC_SEP = "<|endoftext|>";
const READ_CHUNK = 1 << 20;
/**
 * The most a preview reads: 64 MiB of text, or as many tokens at u32. A part
 * with no <|endoftext|> markers is one document, and reading a 480 MB part
 * whole to show its first few hundred characters would cost seconds for nothing.
 */
const READ_BUDGET = 64 << 20;

function fail(msg: string): never {
  throw new UsageError(msg);
}

/** A document, and whether the read stopped inside it. */
export interface Sample {
  text: string;
  partial: boolean;
}

/** The first `n` documents of raw text parts, split on <|endoftext|> and trimmed
 * as `tokenize` splits them, reading at most `budget` bytes in all. */
export async function textSamples(
  paths: string[],
  n: number,
  budget = READ_BUDGET,
): Promise<Sample[]> {
  const out: Sample[] = [];
  const push = (text: string, partial: boolean) => {
    const t = text.trim();
    if (t.length > 0 && out.length < n) out.push({ text: t, partial });
  };
  let read = 0;
  for (const path of paths) {
    if (out.length >= n || read >= budget) break;
    let r: RandomReader;
    try {
      r = await openReader(path);
    } catch {
      fail(`cannot read ${path}`);
    }
    try {
      const dec = new TextDecoder();
      let buf = "", off = 0;
      while (out.length < n) {
        const i = buf.indexOf(DOC_SEP);
        if (i >= 0) {
          push(buf.slice(0, i), false);
          buf = buf.slice(i + DOC_SEP.length);
          continue;
        }
        if (off >= r.size || read >= budget) break;
        const len = Math.min(READ_CHUNK, r.size - off, budget - read);
        buf += dec.decode(r.readAt(off, len), { stream: off + len < r.size });
        off += len;
        read += len;
      }
      push(buf, off < r.size);
    } finally {
      r.close();
    }
  }
  return out;
}

/**
 * `ids` as text with its control tokens written out. decode() drops them, which
 * is right for generation, but a preview exists to show a missing <|im_end|>.
 */
function decodeVisible(tok: BPETokenizer, ids: number[]): string {
  let out = "", run: number[] = [];
  for (const id of ids) {
    const t = tok.tokens[id];
    if (t === undefined || !t.startsWith("<|")) {
      run.push(id);
      continue;
    }
    out += tok.decode(run) + t;
    run = [];
  }
  return out + tok.decode(run);
}

/** Where a .tokens file's documents end: <|endoftext|> when the vocab has it,
 * since chat-corpus moves EOS to <|im_end|> and keeps <|endoftext|> between
 * conversations; otherwise EOS. */
export function sampleSeparator(tok: BPETokenizer): { id: number; name: string } {
  const eot = tok.idOf("<|endoftext|>");
  return eot !== undefined ? { id: eot, name: "<|endoftext|>" } : { id: tok.eosId, name: "EOS" };
}

/** The first `n` documents of a .tokens file, split at sampleSeparator and
 * decoded with `tok`, reading at most `budget` tokens. */
export async function tokenSamples(
  path: string,
  tok: BPETokenizer,
  n: number,
  budget = READ_BUDGET / 4,
): Promise<Sample[]> {
  const out: Sample[] = [];
  const push = (ids: number[], partial: boolean) => {
    const t = decodeVisible(tok, ids).trim();
    if (t.length > 0 && out.length < n) out.push({ text: t, partial });
  };
  const sep = sampleSeparator(tok).id;
  const src = await diskTokenSource(path, tokenBytes(tok.vocabSize));
  try {
    const limit = Math.min(src.length, budget);
    let cur: number[] = [], pos = 0;
    while (out.length < n && pos < limit) {
      const len = Math.min(1 << 16, limit - pos);
      for (const id of src.window(pos, len)) {
        if (id !== sep) cur.push(id);
        else {
          push(cur, false);
          cur = [];
        }
      }
      pos += len;
    }
    push(cur, pos < src.length);
  } finally {
    src.close();
  }
  return out;
}

/** Lines in `samples` the PTB rules would change, and all lines. */
export function damageCount(samples: Sample[]): { damaged: number; lines: number } {
  let damaged = 0, lines = 0;
  for (const s of samples) {
    for (const line of s.text.split("\n")) {
      lines++;
      if (detokenizeLine(line) !== line) damaged++;
    }
  }
  return { damaged, lines };
}

async function run(v: Values) {
  const dataArg = v.str("data");
  const n = v.num("samples");
  const chars = v.num("chars");
  if (!Number.isInteger(n) || n < 1) fail(`--samples must be a whole number >= 1, got ${n}`);
  if (!Number.isInteger(chars) || chars < 1) {
    fail(`--chars must be a whole number >= 1, got ${chars}`);
  }
  const paths = dataArg.split(",").map((p) => p.trim()).filter((p) => p.length > 0);
  if (paths.length === 0) fail(`no files in --data ${dataArg}`);

  let samples: Sample[];
  if (paths.some((p) => p.endsWith(".tokens"))) {
    if (paths.length > 1) fail(`--data takes one .tokens file, or text parts; got ${dataArg}`);
    const path = paths[0];
    const jsonPath = path.replace(/\.tokens$/, ".tokenizer.json");
    const raw = await readFileTextIfPresent(jsonPath);
    if (raw === null) {
      fail(
        `no tokenizer ${jsonPath} beside ${path}: a .tokens file decodes only with the ` +
          `tokenizer it was written with, so keep the pair together (agents.md, invariant 1)`,
      );
    }
    let tok: BPETokenizer;
    try {
      tok = BPETokenizer.fromData(JSON.parse(raw) as TokenizerData);
    } catch (e) {
      fail(`cannot read tokenizer ${jsonPath} (${e})`);
    }
    const verdict = await checkTokenFileId(
      path,
      tok.export(),
      tok.vocabSize,
      tokenBytes(tok.vocabSize),
    );
    if (verdict.status === "mismatch") fail(verdict.message);
    console.log(
      `Preview: ${path}, decoded with ${basename(jsonPath)} ` +
        `(${tok.vocabSize} tokens), samples split on ${sampleSeparator(tok).name}`,
    );
    if (verdict.status === "unstamped") {
      console.log(
        `Tokenizer match: ${path} predates the .id stamp, so the pair cannot be checked.`,
      );
    }
    samples = await tokenSamples(path, tok, n);
  } else {
    console.log(`Preview: ${paths.join(", ")}, raw text, documents split on ${DOC_SEP}`);
    samples = await textSamples(paths, n);
  }

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const size = s.partial ? `${s.text.length}+ chars` : `${s.text.length} chars`;
    console.log(`\n--- sample ${i + 1} of ${samples.length} (${size}) ---`);
    console.log(s.text.length > chars ? s.text.slice(0, chars) : s.text);
    if (s.text.length > chars) {
      console.log(
        s.partial
          ? `... [${s.text.length - chars}+ more characters]`
          : `... [${s.text.length - chars} more characters]`,
      );
    }
  }
  if (samples.length < n) {
    console.log(`\nOnly ${samples.length} of the ${n} samples asked for were found.`);
  }
  const { damaged, lines } = damageCount(samples);
  console.log(
    damaged === 0
      ? `\nDamage: none of the ${lines} lines in these samples would change under the PTB ` +
        `rules of scripts/detokenize-corpus.ts.`
      : `\nDamage: ${damaged} of ${lines} lines in these samples would change under the PTB ` +
        `rules of scripts/detokenize-corpus.ts (quotes, split contractions, stray spaces). ` +
        `For prose, run it on the text before tokenizing; for code, indentation is meaning ` +
        `and those lines are not damage.`,
  );
}

export const previewCommand: Command = {
  name: "preview",
  group: "prepare data",
  gpu: false,
  summary: "Print the first samples of a text or .tokens corpus, to read before training on it.",
  details: `Prints the first --samples documents of a corpus to stdout, so wrong language,
repeats and damage show before a GPU day goes into it.

Raw text is shown as it is, split on <|endoftext|> the way tokenize splits it; --data
takes the same comma-separated parts. A .tokens file is decoded through the
<prefix>.tokenizer.json beside it, and refused when that file is missing or its .id stamp
names another tokenizer. Its samples end at <|endoftext|> (EOS when the vocab has none), so a
chat corpus shows whole conversations, with control tokens such as <|im_end|> written out.

Nothing is repaired. The last line counts the lines the PTB rules of
scripts/detokenize-corpus.ts would change (\`\` quotes, "could n't", stray spaces), which is
the repair for a prose corpus. The rules also strip indentation, which is meaning in code.`,
  examples: [
    "preview --data corpus/more.txt",
    "preview --data corpus/blend-p1.txt,corpus/blend-p2.txt --samples 50",
    "preview --data data/more.tokens --samples 10 --chars 2000",
  ],
  flags: [
    {
      name: "data",
      type: "string",
      placeholder: "PATH[,PATH]",
      path: "file-in",
      required: true,
      describe:
        "raw UTF-8 text part(s), comma-separated, or one .tokens file with its .tokenizer.json beside it",
    },
    { name: "samples", type: "number", default: 20, describe: "how many documents to print" },
    {
      name: "chars",
      type: "number",
      default: 600,
      describe: "most characters printed per document; the rest is counted, not shown",
    },
  ],
  run: run,
};
