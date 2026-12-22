// Pretokenize a raw UTF-8 text corpus into the trainer's binary token format.
//
// Encodes the corpus with an existing tokenizer (the base model's tokenizer,
// reused verbatim) and writes three files:
//
//   <out-prefix>.tokens          bare little-endian tokens (tokenBytes-wide)
//   <out-prefix>.tokens.id       which tokenizer produced the stream, so a later
//                                stage refuses a file built with a different one,
//   <out-prefix>.tokenizer.json  exported vocab + merges (BPETokenizer.export),
//                                so the training run and inference reuse the exact
//                                vocab the corpus was tokenized with.
//
// With --holdout P, the last P% of the stream moves to <out-prefix>.holdout.tokens
// (stamped too), so eval-loss can score text the run never trained on.
//
// The corpus may span SEVERAL part files (comma-separated), and each part must stay
// under V8's ~512 MB string cap, but the token output is streamed shard-by-shard,
// so the total corpus can be multi-GB. The existing tokenizer is reused; no vocab
// is trained here.
//
// Documents are split on the "<|endoftext|>" marker (TinyStories and most raw
// dumps use it) and rejoined with the single EOS token id, so the model sees a
// clean boundary token between documents instead of the literal characters.
//
// --curriculum-specials is kept for compatibility and is ignored when reusing a
// tokenizer. ChatML, think and tool specials must already be in that tokenizer;
// the vocab and embeddings freeze at pretraining.

import { BPETokenizer } from "../tokenizer/bpe.ts";
import type { TokenizerData } from "../tokenizer/bpe.ts";
import { existsSync, renameSync } from "node:fs";
import { access, constants } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileSize, readFileText, removeIfPresent, writeFileBytes } from "../io.ts";
import { sharedPath } from "../train/manifest.ts";
import {
  cutHoldout,
  diskTokenSource,
  dropHoldout,
  holdoutPath,
  type HoldoutSplit,
  openTokenFile,
  stampTokenFile,
  tokenBytes,
  tokenIdPath,
} from "../data/tokens.ts";
import {
  CARD_SAMPLE_CHARS,
  cardPath,
  fileSha256,
  readCard,
  type TextCard,
  writeCard,
} from "../data/card.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";
import { JSON_FLAG, withJsonOutput, writeJson } from "../cli/json-output.ts";

const DOC_SEP = "<|endoftext|>";

function fail(msg: string): never {
  throw new UsageError(msg);
}

/** Encode docs into a growable Uint32Array (a number[] hits V8's max-array-length
 * near 10^8 tokens), one document at a time with EOS between documents. */
/** How many times `id` occurs in a token file, read in chunks. */
async function countToken(path: string, bpt: 2 | 4, id: number): Promise<number> {
  const src = await diskTokenSource(path, bpt);
  let n = 0;
  try {
    for (let off = 0; off < src.length; off += 1 << 20) {
      const w = src.window(off, Math.min(1 << 20, src.length - off));
      for (let i = 0; i < w.length; i++) if (w[i] === id) n++;
    }
  } finally {
    src.close();
  }
  return n;
}

function encodeDocs(tok: BPETokenizer, docs: string[]): Uint32Array {
  let cap = 1 << 20, n = 0;
  let ids = new Uint32Array(cap);
  const push = (id: number) => {
    if (n >= cap) {
      cap *= 2;
      const grown = new Uint32Array(cap);
      grown.set(ids);
      ids = grown;
    }
    ids[n++] = id;
  };
  for (let i = 0; i < docs.length; i++) {
    for (const id of tok.encode(docs[i])) push(id);
    push(tok.eosId);
    if (i > 0 && i % 20000 === 0) {
      console.log(`  encoded ${i}/${docs.length} docs (${(i / docs.length * 100).toFixed(0)}%)`);
    }
  }
  return ids.subarray(0, n);
}

function run(v: Values): Promise<void> {
  return withJsonOutput(v.bool("json"), () => tokenize(v));
}

async function tokenize(v: Values) {
  const inArg = v.str("text");
  const outPrefix = v.str("out");
  const vocabSize = v.num("vocab");
  const trainSampleMB = v.num("sample-mb");
  const tokenizerArg = v.opt("tokenizer") ?? "";
  const holdout = v.num("holdout");
  if (v.bool("curriculum-specials")) {
    // The flag is kept for compatibility with existing scripts. A reused base
    // tokenizer already has its vocab frozen, so new specials cannot be added here.
    console.log(
      "Note: --curriculum-specials is ignored when reusing a tokenizer (the vocab is frozen).",
    );
  }
  if (vocabSize < 257) {
    fail(`--vocab must be >= 257 (256 byte tokens + specials), got ${vocabSize}`);
  }
  if (trainSampleMB <= 0) fail(`--sample-mb must be > 0, got ${trainSampleMB}`);
  if (!(holdout >= 0 && holdout < 100)) {
    fail(`--holdout is a percent in [0, 100), got ${holdout}`);
  }
  const inPaths = inArg.split(",").map((p) => p.trim()).filter((p) => p.length > 0);
  // Every part, before anything is written: a missing third part must not cost
  // the time to encode the first two, nor leave their tokens behind.
  for (const p of inPaths) {
    await access(p, constants.R_OK).catch(unreadable(`cannot read --text ${p}`));
  }
  const outDir = dirname(resolve(outPrefix));
  if (!existsSync(outDir)) fail(`the folder of --out does not exist: ${outDir}`);
  // Read the parts' cards and hash the parts first, so a broken card, or one
  // describing a part that has since changed, stops the run before any encoding.
  const inputs: { path: string; bytes: number; sha256: string; card: TextCard | null }[] = [];
  for (const p of inPaths) {
    const card = await readCard(p);
    if (card !== null && card.kind !== "text") {
      fail(`${cardPath(p)} describes a ${card.kind} file, not the text part ${p}`);
    }
    const sha256 = await fileSha256(p);
    if (card !== null && card.sha256 !== sha256) {
      fail(
        `${p} has changed since ${cardPath(p)} was written: its SHA-256 is ${sha256}, ` +
          `the card's is ${card.sha256}. Re-run corpus to rebuild the part, or remove the ` +
          `card if this text is meant to replace it`,
      );
    }
    // The card is meant to be shared: no absolute or home path, as in the run
    // manifest; the hash says which file it was.
    const stored = sharedPath(dirname(resolve(outPrefix)), resolve(p));
    inputs.push({ path: stored, bytes: await fileSize(p), sha256, card });
  }
  const carded = inputs.filter((i) => i.card !== null).length;

  console.log("=== Felladrin's GGUF Trainer +∞ :: tokenize ===\n");

  // 1. Resolve the tokenizer before encoding. Continuing a base model must
  //    reuse its tokenizer byte for byte (agents.md invariant 1); training a
  //    fresh vocab here would silently produce an incompatible corpus. Accept an
  //    explicit --tokenizer, or a tokenizer.json already beside the output
  //    prefix. When neither exists, abort before training a vocab and name the
  //    fix.
  const t0 = Date.now();
  const fs = await import("node:fs");
  const tokenizerPath = `${outPrefix}.tokenizer.json`;
  let text = await readFileText(inPaths[0]);
  if (text.length === 0) fail(`${inPaths[0]} is empty`);
  let tok: BPETokenizer;
  const tokenizerSource = tokenizerArg || (fs.existsSync(tokenizerPath) ? tokenizerPath : "");
  if (tokenizerSource) {
    let tokData: TokenizerData;
    try {
      tokData = JSON.parse(await readFileText(tokenizerSource)) as TokenizerData;
    } catch (e) {
      fail(
        `cannot read tokenizer ${tokenizerSource} (${e}); pass --tokenizer <base.tokenizer.json>`,
      );
    }
    tok = BPETokenizer.fromData(tokData);
    console.log(`Vocab: reused ${tokenizerSource} (${tok.vocabSize} tokens) -> ${tokenizerPath}`);
  } else {
    fail(
      `no tokenizer for ${outPrefix}.tokens: pass --tokenizer <base.tokenizer.json> ` +
        `(the base model's tokenizer, reused verbatim), or place a tokenizer.json at ` +
        `${tokenizerPath}. Training a fresh vocab would make the corpus incompatible with the model.`,
    );
  }
  const bpt = tokenBytes(tok.vocabSize);

  // 2. Encode part by part, appending each part's tokens to the output as we go
  //    so peak memory stays O(one part) however large the whole corpus is. The
  //    tokens go to a .part file until the round trip below passes, as in
  //    chat-corpus: a run that fails leaves the previous outputs as they were.
  const tokensPath = `${outPrefix}.tokens`;
  const partPath = `${tokensPath}.part`;
  // The held-out tail is cut from the .part file into its own .part, so both
  // files arrive together after the checks, or neither does.
  const heldPartPath = `${holdoutPath(tokensPath)}.part`;
  const out = await openTokenFile(partPath, bpt);
  let totalTokens = 0, totalChars = 0, totalDocs = 0;
  const parts: { path: string; chars: number; docs: number; tokens: number }[] = [];
  const probes: { offset: number; ids: number[] }[] = [];
  let verified = false;
  let split: HoldoutSplit | null = null;
  try {
    try {
      for (let p = 0; p < inPaths.length; p++) {
        if (p > 0) text = await readFileText(inPaths[p]);
        if (text.length === 0) fail(`${inPaths[p]} is empty`);
        const docs = text.split(DOC_SEP).map((d) => d.trim()).filter((d) => d.length > 0);
        if (docs.length === 0) fail(`${inPaths[p]} has no non-empty documents`);
        console.log(
          `[${p + 1}/${inPaths.length}] ${inPaths[p]}: ${(text.length / 1e6).toFixed(1)}M chars, ` +
            `${docs.length} docs`,
        );
        const tEnc = Date.now();
        const ids = encodeDocs(tok, docs);
        probes.push({ offset: totalTokens, ids: Array.from(ids.subarray(0, 32)) });
        out.write(ids);
        const chars = docs.reduce((s, d) => s + d.length, 0);
        parts.push({ path: inPaths[p], chars, docs: docs.length, tokens: ids.length });
        totalTokens += ids.length;
        totalChars += chars;
        totalDocs += docs.length;
        console.log(
          `  ${ids.length} tokens in ${((Date.now() - tEnc) / 1000).toFixed(1)}s ` +
            `(running total ${totalTokens}, ${(totalChars / totalTokens).toFixed(2)} chars/token)`,
        );
      }
    } finally {
      out.close();
    }

    // 4. Self-check: reopen the token file and confirm each part's head round-trips.
    const src = await diskTokenSource(partPath, bpt);
    if (src.length !== totalTokens) {
      fail(`round-trip length mismatch: wrote ${totalTokens}, read ${src.length}`);
    }
    for (const probe of probes) {
      const w = src.window(probe.offset, probe.ids.length);
      for (let i = 0; i < probe.ids.length; i++) {
        if (w[i] !== probe.ids[i]) fail(`round-trip mismatch at ${probe.offset + i}`);
      }
    }
    src.close();
    console.log(
      `Round-trip: disk token file matches encoded ids at ${probes.length} part head(s) ✓`,
    );
    if (holdout > 0) {
      split = await cutHoldout(partPath, heldPartPath, holdout, tok.vocabSize, tok.eosId);
    }
    // Before the rename: new tokens must never sit beside an older tokenizer.json,
    // even for the moment before the stamp is written. And last before it: a step
    // that fails after this write would leave the old tokens beside a new one.
    if (tokenizerSource !== tokenizerPath) {
      await writeFileBytes(tokenizerPath, new TextEncoder().encode(JSON.stringify(tok.export())));
    }
    verified = true;
  } finally {
    if (!verified) {
      await removeIfPresent(partPath);
      await removeIfPresent(heldPartPath);
    }
  }
  // The old stamp and card go before the new file arrives: neither may describe
  // a file it did not see. An earlier held-out file goes too, with its stamp and
  // card: unsplit, the new stream would overlap it, and a split brings its own.
  // The new cards are written below, from the new files.
  await removeIfPresent(tokenIdPath(tokensPath));
  await removeIfPresent(cardPath(tokensPath));
  await dropHoldout(tokensPath);
  if (split) renameSync(heldPartPath, holdoutPath(tokensPath));
  renameSync(partPath, tokensPath);
  console.log(
    `\nWrote ${tokensPath} (${bpt} B/token, ${((totalTokens * bpt) / 1e6).toFixed(1)} MB, ` +
      `${totalDocs} docs) and ${tokenizerPath}`,
  );
  // After the self-check, not before it. A file that fails the round trip must
  // not ship with a valid identity beside it, or the next `pretrain` accepts it.
  await stampTokenFile(tokensPath, tok.export(), tok.vocabSize, bpt, split ? "train" : undefined);
  if (split) {
    await stampTokenFile(holdoutPath(tokensPath), tok.export(), tok.vocabSize, bpt, "holdout");
    console.log(
      `Split: train part ${split.train} tokens -> ${tokensPath}\n` +
        `Split: held-out tail ${split.holdout} tokens ` +
        `(${(split.holdout / totalTokens * 100).toFixed(2)}%) -> ${holdoutPath(tokensPath)}` +
        (split.atBoundary ? "" : "\n  no document boundary near the cut, so it splits a document"),
    );
  }

  // 5. The data cards, from the files just written and the parts' own cards.
  //    With --holdout each half gets its own, counting what that file holds:
  //    every document ends with EOS, so a file's documents are its EOS count,
  //    plus the one the cut splits when it is not at a boundary.
  const tokenCard = async (path: string, docs: number, part?: "train" | "holdout") => {
    const head = await diskTokenSource(path, bpt);
    let firstDoc: number[];
    try {
      firstDoc = Array.from(head.window(0, Math.min(head.length, 4 * CARD_SAMPLE_CHARS)));
    } finally {
      head.close();
    }
    const eos = firstDoc.indexOf(tok.eosId);
    if (eos >= 0) firstDoc = firstDoc.slice(0, eos);
    const bytes = await fileSize(path);
    await writeCard(path, {
      format: 1,
      kind: "tokens",
      file: path.split(/[\\/]/).pop()!,
      bytes,
      tokens: bytes / bpt,
      docs,
      vocabSize: tok.vocabSize,
      bytesPerToken: bpt,
      tokenizer: (JSON.parse(await readFileText(tokenIdPath(path))) as { tokenizer: string })
        .tokenizer,
      date: new Date().toISOString(),
      sample: tok.decode(firstDoc).trim().slice(0, CARD_SAMPLE_CHARS),
      ...(part && split ? { split: { part, percent: holdout, atBoundary: split.atBoundary } } : {}),
      inputs,
    });
  };
  if (split) {
    const heldEos = await countToken(holdoutPath(tokensPath), bpt, tok.eosId);
    await tokenCard(tokensPath, totalDocs - heldEos + (split.atBoundary ? 0 : 1), "train");
    await tokenCard(holdoutPath(tokensPath), heldEos, "holdout");
  } else {
    await tokenCard(tokensPath, totalDocs);
  }
  console.log(
    `Card: ${cardPath(tokensPath)}${split ? ` and ${cardPath(holdoutPath(tokensPath))}` : ""} ` +
      `(${carded} of ${inPaths.length} parts carry a corpus card)`,
  );
  const seconds = (Date.now() - t0) / 1000;
  console.log(`\n=== tokenize OK (${seconds.toFixed(1)}s total) ===`);
  if (v.bool("json")) {
    writeJson({
      tokensPath,
      tokenizerPath,
      tokenizerSource,
      bytesPerToken: bpt,
      parts,
      // With --holdout, tokensPath holds the train part only.
      tokenCount: split ? split.train : totalTokens,
      chars: totalChars,
      docs: totalDocs,
      holdout: split
        ? {
          percent: holdout,
          path: holdoutPath(tokensPath),
          tokenCount: split.holdout,
          atBoundary: split.atBoundary,
        }
        : null,
      seconds,
    });
  }
}

export const tokenizeCommand: Command = {
  name: "tokenize",
  group: "prepare data",
  gpu: false,
  summary: "Turn a text corpus into the binary token stream the trainer reads.",
  details: `Encodes a text corpus with an existing tokenizer and writes four files:

  <out>.tokens           the token stream the trainer memory-maps
  <out>.tokenizer.json   the vocab and merges, which every later stage MUST reuse verbatim
  <out>.tokens.id        which tokenizer produced the stream; later stages refuse a mismatch
  <out>.tokens.card.json the data card: token and byte counts, vocab size, the tokenizer hash,
                         a decoded sample, and each part's hash with the card corpus wrote

Pass --tokenizer to name the base model's tokenizer.json. If a tokenizer.json already sits
beside the output prefix, it is reused. When neither exists, the command aborts before
training a vocab, because a fresh vocab would make the corpus incompatible with the model.

The base tokenizer must already carry any ChatML, reasoning or tool-call specials needed
later. Raw-text pretrain reserves CURRICULUM_SPECIALS inline when it trains a new base.
--curriculum-specials is kept for compatibility and is ignored when reusing a tokenizer.

--holdout P moves the last P percent of the stream (a percent, unlike eval-loss's
--holdout fraction) into <out>.holdout.tokens, stamped like the train file. The cut moves
back to a document boundary when one is near. Score it with eval-loss --holdout 1: the
tail of the training file itself is text the run has seen. A run without --holdout removes
an older <out>.holdout.tokens, which would overlap the new stream. The split does no dedup:
remove repeated documents from the text first.

--text accepts several comma-separated part files. Each part must stay under ~480 MB (V8
caps a single string), but the token output is streamed, so the corpus itself can be
multi-GB.`,
  examples: [
    "tokenize --text corpus/more.txt --out data/more --tokenizer base/tokenizer.json",
    "tokenize --text corpus/p1.txt,corpus/p2.txt --out data/blend --tokenizer data/blend.tokenizer.json",
    "tokenize --text corpus/more.txt --out data/more --tokenizer base/tokenizer.json --holdout 1",
    "tokenize --text corpus/more.txt --out data/more --tokenizer base/tokenizer.json --json",
  ],
  flags: [
    {
      name: "text",
      type: "string",
      placeholder: "PATH[,PATH]",
      path: "file-in",
      required: true,
      describe: "raw UTF-8 corpus file(s), comma-separated; documents split on <|endoftext|>",
    },
    {
      name: "out",
      type: "string",
      placeholder: "PREFIX",
      path: "prefix-out",
      required: true,
      describe:
        "output prefix; writes <prefix>.tokens, <prefix>.tokens.id and <prefix>.tokenizer.json",
    },
    {
      name: "tokenizer",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe:
        "the base model's tokenizer.json, reused verbatim; required unless <out>.tokenizer.json already exists",
    },
    {
      name: "holdout",
      type: "number",
      default: 0,
      placeholder: "P",
      describe:
        "percent of the stream (not a fraction) to move into <out>.holdout.tokens for eval-loss --holdout 1; 0 = no split",
    },
    {
      name: "vocab",
      type: "number",
      default: 8192,
      describe: "kept for compatibility; tokenize no longer trains a vocab",
    },
    {
      name: "sample-mb",
      type: "number",
      default: 10,
      describe: "kept for compatibility; tokenize no longer trains a vocab",
    },
    {
      name: "curriculum-specials",
      type: "boolean",
      describe:
        "kept for compatibility; ignored because the base tokenizer is reused and must already carry specials",
    },
    JSON_FLAG,
  ],
  run: run,
};
