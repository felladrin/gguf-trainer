// `preview`: the first samples of a corpus, before a GPU day goes into it.
//
// docs/design.md ranks data quality above every other lever at small scale, and
// a .tokens file is opaque. This prints the first documents of a raw text
// corpus as they are, or of a .tokens file decoded through the
// <prefix>.tokenizer.json beside it (agents.md, invariant 1), so wrong
// language, repeats and damage show before tokenizing or training.
//
// A chat corpus also has the <prefix>.mask that chat-corpus wrote, and that
// mask decides what an SFT run learns: a span supervised wrongly trains without
// any error. So each supervised span is wrapped in [[ ]] (MARK_OPEN, MARK_CLOSE),
// which no ChatML special contains, and the last line gives the supervised share.
//
// Samples are not repaired. The PTB rules (src/data/detokenize.ts) only count
// the lines they would change, because a repaired preview would hide the damage
// it exists to show; scripts/detokenize-corpus.ts is the repair.

import { existsSync, statSync } from "node:fs";
import { basename } from "node:path";
import { BPETokenizer } from "../tokenizer/bpe.ts";
import type { TokenizerData } from "../tokenizer/bpe.ts";
import { checkTokenFileId, diskTokenSource, tokenBytes } from "../data/tokens.ts";
import type { TokenSource } from "../data/tokens.ts";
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
/**
 * The most one sample keeps: 1M characters of text, or 256K tokens. The scan
 * goes on to find where the document ends, so a single huge document costs
 * read time but not memory for text --chars would never print.
 */
const SAMPLE_CHARS = 1 << 20;
const SAMPLE_TOKENS = 1 << 18;
/** Around each span a chat corpus's mask supervises. */
export const MARK_OPEN = "[[";
export const MARK_CLOSE = "]]";

function fail(msg: string): never {
  throw new UsageError(msg);
}

/** A document, and whether it was cut: the read stopped inside it, or it ran past the per-sample cap. */
export interface Sample {
  text: string;
  partial: boolean;
  /** With a mask: the text with each supervised span in [[ ]], and the token counts kept. */
  masked?: { text: string; supervised: number; tokens: number };
}

/** The first `n` documents of raw text parts, split on <|endoftext|> and trimmed
 * as `tokenize` splits them, reading at most `budget` bytes in all and keeping
 * at most `cap` characters of each. */
export async function textSamples(
  paths: string[],
  n: number,
  budget = READ_BUDGET,
  cap = SAMPLE_CHARS,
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
      // `kept` is the current document's start, at most `cap` characters; `buf`
      // holds only text not yet scanned for a separator.
      let buf = "", off = 0, kept = "", over = false;
      const keep = (text: string) => {
        if (over) return;
        kept += text;
        if (kept.length > cap) {
          kept = kept.slice(0, cap);
          over = true;
        }
      };
      while (out.length < n) {
        const i = buf.indexOf(DOC_SEP);
        if (i >= 0) {
          keep(buf.slice(0, i));
          push(kept, over);
          kept = "";
          over = false;
          buf = buf.slice(i + DOC_SEP.length);
          continue;
        }
        // Everything but a possible split separator at the end is document text.
        const tail = DOC_SEP.length - 1;
        if (buf.length > tail) {
          keep(buf.slice(0, buf.length - tail));
          buf = buf.slice(buf.length - tail);
        }
        if (off >= r.size || read >= budget) break;
        const len = Math.min(READ_CHUNK, r.size - off, budget - read);
        buf += dec.decode(r.readAt(off, len), { stream: off + len < r.size });
        off += len;
        read += len;
      }
      keep(buf);
      push(kept, over || off < r.size);
    } finally {
      r.close();
    }
  }
  return out;
}

/**
 * `ids` as text with its control tokens written out. decode() drops them, which
 * is right for generation, but a preview exists to show a missing <|im_end|>.
 * With `mask`, each run of supervised ids (mask nonzero, as maskWindow reads it)
 * is wrapped in [[ ]].
 */
function decodeVisible(
  tok: BPETokenizer,
  specials: Set<string>,
  ids: number[],
  mask?: number[],
): string {
  let out = "", run: number[] = [], inside = false;
  const flush = () => {
    out += tok.decode(run);
    run = [];
  };
  for (let k = 0; k < ids.length; k++) {
    const on = mask !== undefined && mask[k] !== 0;
    if (on !== inside) {
      flush();
      out += on ? MARK_OPEN : MARK_CLOSE;
      inside = on;
    }
    const t = tok.tokens[ids[k]];
    if (t === undefined || !specials.has(t)) {
      run.push(ids[k]);
      continue;
    }
    flush();
    out += t;
  }
  flush();
  return inside ? out + MARK_CLOSE : out;
}

/**
 * Where a .tokens file's documents end, the way its writer ended them.
 * `tokenize` and raw `pretrain` put EOS after each document, whatever token
 * that is. `chat-corpus` moves EOS to <|im_end|>, puts <|endoftext|> between
 * conversations, and writes `<prefix>.mask`, which is how its files are told apart.
 */
export function sampleSeparator(
  tok: BPETokenizer,
  chatCorpus: boolean,
): { id: number; name: string } {
  if (!chatCorpus) return { id: tok.eosId, name: tok.tokens[tok.eosId] ?? `EOS ${tok.eosId}` };
  const eot = tok.idOf("<|endoftext|>");
  if (eot === undefined) {
    fail("a chat corpus separates conversations with <|endoftext|>, but its tokenizer has none");
  }
  return { id: eot, name: "<|endoftext|>" };
}

/** The first `n` documents of a .tokens file, split at `sep` and decoded with
 * `tok`, reading at most `budget` tokens and keeping at most `cap` of each.
 * With `mask` (the chat corpus's .mask, as long as the file), each sample also
 * carries its supervised spans marked and counted. */
export async function tokenSamples(
  path: string,
  tok: BPETokenizer,
  sep: number,
  n: number,
  budget = READ_BUDGET / 4,
  cap = SAMPLE_TOKENS,
  mask?: TokenSource,
): Promise<Sample[]> {
  const out: Sample[] = [];
  const specials = new Set(tok.specials);
  const push = (ids: number[], bits: number[], partial: boolean) => {
    const t = decodeVisible(tok, specials, ids).trim();
    if (t.length === 0 || out.length >= n) return;
    const s: Sample = { text: t, partial };
    if (mask) {
      s.masked = {
        text: decodeVisible(tok, specials, ids, bits).trim(),
        supervised: bits.reduce((a, b) => a + (b !== 0 ? 1 : 0), 0),
        tokens: ids.length,
      };
    }
    out.push(s);
  };
  const src = await diskTokenSource(path, tokenBytes(tok.vocabSize));
  try {
    const limit = Math.min(src.length, budget);
    let cur: number[] = [], bits: number[] = [], over = false, pos = 0;
    while (out.length < n && pos < limit) {
      const len = Math.min(1 << 16, limit - pos);
      const ids = src.window(pos, len);
      const m = mask?.window(pos, len);
      for (let k = 0; k < ids.length; k++) {
        if (ids[k] === sep) {
          push(cur, bits, over);
          cur = [];
          bits = [];
          over = false;
        } else if (cur.length < cap) {
          cur.push(ids[k]);
          if (m) bits.push(m[k]);
        } else over = true;
      }
      pos += len;
    }
    push(cur, bits, over || pos < src.length);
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
    let jsonPath = path.replace(/\.tokens$/, ".tokenizer.json");
    // tokenize --holdout writes one tokenizer for both halves, beside the train
    // file; the .id stamp below still decides whether the pair matches.
    if (path.endsWith(".holdout.tokens") && !existsSync(jsonPath)) {
      jsonPath = path.replace(/\.holdout\.tokens$/, ".tokenizer.json");
    }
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
    const maskPath = path.replace(/\.tokens$/, ".mask");
    const chatCorpus = existsSync(maskPath);
    const sep = sampleSeparator(tok, chatCorpus);
    const bpt = tokenBytes(tok.vocabSize);
    if (chatCorpus) {
      // The mask is written at the token file's width, so equal sizes mean equal
      // lengths; finetune refuses the same pair before it trains.
      const maskBytes = statSync(maskPath).size, fileBytes = statSync(path).size;
      if (maskBytes !== fileBytes) {
        fail(
          `mask length ${maskBytes / bpt} != tokens ${fileBytes / bpt}: ${maskPath} and ` +
            `${path} are from different chat-corpus runs, so rebuild both together`,
        );
      }
    }
    console.log(
      `Preview: ${path}, decoded with ${basename(jsonPath)} ` +
        `(${tok.vocabSize} tokens), samples split on ${sep.name}` +
        (chatCorpus
          ? ` (a chat corpus: ${basename(maskPath)} is beside it, and ${MARK_OPEN} ${MARK_CLOSE} ` +
            `marks each span it supervises, the tokens the loss trains on)`
          : " (its EOS)"),
    );
    if (verdict.status === "unstamped") {
      console.log(
        `Tokenizer match: ${path} predates the .id stamp, so the pair cannot be checked.`,
      );
    }
    const mask = chatCorpus ? await diskTokenSource(maskPath, bpt) : undefined;
    try {
      samples = await tokenSamples(path, tok, sep.id, n, undefined, undefined, mask);
    } finally {
      mask?.close();
    }
  } else {
    console.log(`Preview: ${paths.join(", ")}, raw text, documents split on ${DOC_SEP}`);
    samples = await textSamples(paths, n);
  }

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    const text = s.masked?.text ?? s.text;
    const size = s.partial ? `${text.length}+ chars` : `${text.length} chars`;
    console.log(`\n--- sample ${i + 1} of ${samples.length} (${size}) ---`);
    console.log(text.length > chars ? text.slice(0, chars) : text);
    if (text.length > chars) {
      console.log(
        s.partial
          ? `... [${text.length - chars}+ more characters]`
          : `... [${text.length - chars} more characters]`,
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
  const masked = samples.flatMap((s) => s.masked ? [s.masked] : []);
  if (masked.length > 0) {
    const sup = masked.reduce((a, m) => a + m.supervised, 0);
    const all = masked.reduce((a, m) => a + m.tokens, 0);
    console.log(
      `\nSupervised: ${sup} of the ${all} tokens in these samples ` +
        `(${(100 * sup / all).toFixed(1)}%) sit inside ${MARK_OPEN} ${MARK_CLOSE}, the share ` +
        `the loss trains on.`,
    );
  }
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
<prefix>.tokenizer.json beside it (a <prefix>.holdout.tokens file through the split's
<prefix>.tokenizer.json), and refused when that file is missing or its .id stamp
names another tokenizer. Samples end where the writer ended documents: at the tokenizer's EOS,
or for a chat corpus (a <prefix>.mask beside it) at <|endoftext|>, so it shows whole
conversations. Control tokens such as <|im_end|> are written out. In a chat corpus, each
span the mask supervises (what an SFT run trains on) is wrapped in [[ ]], the last line
gives the supervised share of the tokens in the samples, and a mask whose length differs
from the token file is refused.

Nothing is repaired. The last line counts the lines the PTB rules of
scripts/detokenize-corpus.ts would change (\`\` quotes, "could n't", stray spaces), which is
the repair for a prose corpus. The rules also strip indentation, which is meaning in code.`,
  examples: [
    "preview --data corpus/more.txt",
    "preview --data corpus/blend-p1.txt,corpus/blend-p2.txt --samples 50",
    "preview --data data/more.tokens --samples 10 --chars 2000",
    "preview --data data/chat.tokens --samples 5",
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
