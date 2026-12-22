// Build an instruct SFT corpus for a base model: download a chat dataset
// (default HuggingFaceTB/smol-smoltalk: short, teacher-generated multi-turn
// chat, the natural first curriculum stage after pretraining), render each
// conversation through the SAME Jinja chat template the exporter embeds, encode
// it with the BASE MODEL'S EXISTING VOCAB, and write the token stream plus an
// assistant-only supervision mask.
//
// --data takes a Hugging Face dataset id, or a local .jsonl of {messages: [...]}
// rows: that second form is how a `style-seed` -> `style-restyle` corpus reaches
// the trainer.
//
// A local row may also carry `"format": "transcript"` with `character`,
// `user_label`, `persona` and `examples` beside its `messages`. Those render as a
// raw "Name:" transcript instead of ChatML, supervising one reply, so one corpus
// can train the model for BOTH llama.cpp endpoints: `/v1/chat/completions`, which
// sends ChatML, and `/completions`, which sends a persona block and turn labels.
// See src/data/transcript.ts for why the human's turns are masked out there.
//
// Writes <out>.tokens, <out>.tokens.id, <out>.mask, <out>.tokenizer.json and
// <out>.template.txt.
//
// This NEVER trains a vocab: the embedding matrix froze at pretraining, so a new
// vocab would be incompatible with the checkpoint. What the render needs is the
// three CHATML_SPECIALS, checked below before anything is encoded. A base trained
// here reserves all of CURRICULUM_SPECIALS up front; a resumed foreign checkpoint
// reserves its own set instead, and the difference is reported, not fatal.

import { Template } from "@huggingface/jinja";
import { fetchParquetUrls } from "../data/hf.ts";
import { parseDataFile } from "../data/parse.ts";
import {
  assistantLossMask,
  CHATML_SPECIALS,
  CURRICULUM_SPECIALS,
  DEFAULT_CHAT_TEMPLATE,
  detectMapping,
  rowToMessages,
} from "../data/chat.ts";
import { renderTranscript, transcriptLossMask } from "../data/transcript.ts";
import { BPETokenizer } from "../tokenizer/bpe.ts";
import type { TokenizerData } from "../tokenizer/bpe.ts";
import { existsSync, renameSync } from "node:fs";
import { dirname, resolve } from "node:path";
import {
  diskTokenSource,
  openTokenFile,
  stampTokenFile,
  tokenBytes,
  type TokenFileWriter,
  tokenIdPath,
} from "../data/tokens.ts";
import { readFileBytes, readFileText, removeIfPresent, writeFileBytes } from "../io.ts";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";

function die(msg: string): never {
  throw new UsageError(msg);
}

type Doc = { text: string; replyStart?: number };

function field(row: unknown, key: string): string {
  const v = (row as Record<string, unknown> | null)?.[key];
  return typeof v === "string" ? v : "";
}

/** A row asking for the raw-transcript format, or null for the ChatML default.
 * The system turn is the persona block, the rest are the transcript's turns. */
function asTranscript(row: unknown, messages: { role: string; content: string }[]): Doc | null {
  if (field(row, "format") !== "transcript") return null;
  const character = field(row, "character");
  if (!character) return null;
  const system = messages.find((m) => m.role === "system");
  return renderTranscript({
    character,
    userLabel: field(row, "user_label") || "You",
    persona: field(row, "persona") || system?.content,
    examples: field(row, "examples"),
    turns: messages
      .filter((m) => m.role === "user" || m.role === "assistant")
      .map((m) => ({ human: m.role === "user", text: m.content })),
  });
}

function asChatML(render: Template, messages: { role: string; content: string }[]): Doc | null {
  let text: string;
  try {
    text = render.render({ messages, add_generation_prompt: false });
  } catch {
    return null; // a row the template cannot render
  }
  return text.trim() ? { text } : null;
}

async function run(v: Values) {
  const maxRows = v.num("max-rows");
  const outPrefix = v.str("out");
  const dataset = v.str("data");
  const tokenizerPath = v.str("tokenizer");
  // Before the dataset is read: a download can take minutes, and the first write
  // would only then fail with a raw ENOENT.
  const outDir = dirname(resolve(outPrefix));
  if (!existsSync(outDir)) die(`the folder of --out does not exist: ${outDir}`);

  // --- 1. The base model's vocab, reused verbatim -----------------------------

  let tokData: TokenizerData;
  try {
    tokData = JSON.parse(await readFileText(tokenizerPath)) as TokenizerData;
  } catch (e) {
    die(`cannot read ${tokenizerPath} (${e}): the SFT corpus must reuse the base vocab`);
  }
  const tok = BPETokenizer.fromData(tokData);
  // Only these three are load-bearing: two frame every turn, one separates
  // conversations. The rest of CURRICULUM_SPECIALS are reserved for later stages,
  // and a foreign base's vocab reserves its own set instead: SmolLM2 and Qwen3
  // both carry ChatML but neither carries our <tools>/</tools>. Demanding the full
  // set there would block `finetune --resume` against any published checkpoint,
  // which is a workflow this trainer advertises.
  const missing = CHATML_SPECIALS.filter((s) => tok.encode(s).length !== 1);
  if (missing.length) {
    die(
      `${tokenizerPath} does not encode [${missing.join(", ")}] atomically, which the ChatML ` +
        `render needs. The base tokenizer must already carry ChatML in its specials list; raw-text ` +
        `pretrain reserves CURRICULUM_SPECIALS inline when training a new base.`,
    );
  }
  const absent = CURRICULUM_SPECIALS.filter((s) => tok.idOf(s) === undefined);
  if (absent.length) {
    console.log(
      `note: vocab has no [${absent.join(", ")}]; those stages stay unavailable, SFT is unaffected`,
    );
  }
  const imStart = tok.idOf("<|im_start|>")!;
  const imEnd = tok.idOf("<|im_end|>")!;
  const sepId = tok.idOf("<|endoftext|>")!; // hard boundary between conversations
  // A chat model stops at <|im_end|>; the base stopped at <|endoftext|>. Vocab and
  // merges are untouched, so this only changes the exported EOS metadata.
  tok.eosId = imEnd;
  console.log(
    `vocab: reused ${tokenizerPath} (${tok.vocabSize} tokens, ` +
      `${tokenBytes(tok.vocabSize)} B/token), eos=${tok.eosId} (<|im_end|>)`,
  );

  // --- 2. Rows -> ChatML strings ----------------------------------------------

  // The exporter's template, rendered here so training text == inference text.
  const render = new Template(DEFAULT_CHAT_TEMPLATE);

  console.log(`dataset: ${dataset} | target ${maxRows} rows`);
  // A local .jsonl / .json (the restyled style corpus from restyle_with_pi.ts) is
  // read from disk; anything else is a Hugging Face dataset id, streamed shard by
  // shard. Both end up as rows for the same mapping/render path below.
  const local = /\.(jsonl|json)$/.test(dataset);
  const urls = local ? [dataset] : await fetchParquetUrls(dataset, "default", "train");
  if (!urls.length) die(`no parquet shards found for ${dataset} default/train`);
  console.log(local ? `local file` : `${urls.length} parquet shards available`);

  const convos: Doc[] = [];
  let mapping: ReturnType<typeof detectMapping> = null;
  let skipped = 0, totalChars = 0, transcripts = 0;
  for (const url of urls) {
    if (convos.length >= maxRows) break;
    console.log(`${local ? "reading" : "downloading"} ${url.split("/").pop()} …`);
    const bytes = local
      ? await readFileBytes(url)
      : new Uint8Array(await (await fetch(url)).arrayBuffer());
    const rows = await parseDataFile(url, bytes);
    if (!mapping) mapping = detectMapping(rows[0]);
    if (!mapping) die("could not detect a conversational mapping");
    for (const row of rows) {
      if (convos.length >= maxRows) break;
      const messages = rowToMessages(row, mapping);
      if (!messages || messages.length < 2) {
        skipped++;
        continue;
      }
      const doc = asTranscript(row, messages) ?? asChatML(render, messages);
      if (!doc) {
        skipped++;
        continue;
      }
      if (doc.replyStart !== undefined) transcripts++;
      convos.push(doc);
      totalChars += doc.text.length;
    }
    console.log(`  ${convos.length}/${maxRows} conversations (${skipped} skipped)`);
  }
  if (!convos.length) die("no usable conversations");
  console.log(
    `corpus: ${(totalChars / 1e6).toFixed(1)}M chars from ${convos.length} conversations` +
      (transcripts ? ` (${transcripts} as raw transcripts, the rest ChatML)` : ""),
  );

  // --- 3. Encode + assistant-only mask, written as they are made --------------

  // Each conversation goes to disk as it is encoded. Held whole, the corpus has
  // a ceiling no growth strategy removes: Bun's typed arrays stop at 2^32 bytes,
  // 1.07B tokens at a u32 vocab. The files are .part files until the mask is
  // known to supervise something, so a run that fails leaves the previous
  // outputs as they were.
  console.log("encoding corpus (per conversation, with assistant-only mask) …");
  const t0 = performance.now();
  const bpt = tokenBytes(tok.vocabSize);
  const tokensPath = `${outPrefix}.tokens`;
  const maskPath = `${outPrefix}.mask`;
  const parts = [`${tokensPath}.part`, `${maskPath}.part`];
  const decode = (x: number[]) => tok.decode(x);
  /** The first ids written, for the round trip and the sample decode below. */
  const head: number[] = [];
  let len = 0, kept = 0;
  const writers: TokenFileWriter[] = [];
  let encoded = false;
  try {
    writers.push(await openTokenFile(parts[0], bpt));
    writers.push(await openTokenFile(parts[1], bpt));
    const [tokensOut, maskOut] = writers;
    for (let i = 0; i < convos.length; i++) {
      const { text, replyStart } = convos[i];
      const e = tok.encode(text);
      let m: number[];
      if (replyStart === undefined) {
        m = assistantLossMask(e, imStart, imEnd, decode);
      } else {
        // The terminator is appended rather than rendered: it is a control token,
        // and a control token inside the text would decode to nothing and shift
        // every byte offset after it.
        e.push(imEnd);
        m = transcriptLossMask(tok.byteLengths(e), replyStart);
      }
      e.push(sepId); // separator is scaffolding, never supervised
      m.push(0);
      tokensOut.write(e);
      maskOut.write(m);
      for (let k = 0; k < e.length && head.length < 120; k++) head.push(e[k]);
      for (const x of m) kept += x;
      len += e.length;
      if (i > 0 && i % 10000 === 0) {
        console.log(`  ${i}/${convos.length} convos, ${(len / 1e6).toFixed(1)}M tokens`);
      }
    }
    encoded = true;
  } finally {
    for (const w of writers) w.close();
    if (!encoded) { for (const part of parts) await removeIfPresent(part); }
  }
  console.log(
    `encoded ${(len / 1e6).toFixed(2)}M tokens in ${
      ((performance.now() - t0) / 1000).toFixed(0)
    }s ` +
      `(${(len / convos.length).toFixed(0)} tok/convo, ${
        (totalChars / len).toFixed(2)
      } chars/token)`,
  );
  console.log(
    `assistant-only loss mask: ${(kept / 1e6).toFixed(2)}M/${(len / 1e6).toFixed(2)}M tokens ` +
      `supervised (${(100 * kept / len).toFixed(1)}%)`,
  );
  if (kept === 0) {
    for (const part of parts) await removeIfPresent(part);
    die("mask supervises nothing: check the ChatML specials and the template");
  }

  // --- 4. Move into place + round-trip check ----------------------------------

  // The old stamp goes before the new file arrives, as openTokenFile does for a
  // file written in place: a stamp never describes a file it did not see.
  await removeIfPresent(tokenIdPath(tokensPath));
  renameSync(parts[0], tokensPath);
  renameSync(parts[1], maskPath);
  await writeFileBytes(
    `${outPrefix}.tokenizer.json`,
    new TextEncoder().encode(JSON.stringify(tok.export())),
  );
  await writeFileBytes(
    `${outPrefix}.template.txt`,
    new TextEncoder().encode(DEFAULT_CHAT_TEMPLATE),
  );

  const src = await diskTokenSource(tokensPath, bpt);
  const maskSrc = await diskTokenSource(maskPath, bpt);
  if (src.length !== len) die(`round-trip length mismatch: wrote ${len}, read ${src.length}`);
  if (maskSrc.length !== len) die(`mask length ${maskSrc.length} != tokens ${len}`);
  const back = src.window(0, Math.min(64, len));
  for (let i = 0; i < back.length; i++) {
    if (back[i] !== head[i]) die(`round-trip mismatch at token ${i}`);
  }
  src.close();
  maskSrc.close();

  // After the round trip, not before it. A file that fails the check must not
  // ship with a valid identity beside it, or the next run reports a match on
  // bytes nobody verified. The byte size in the stamp cannot catch that one: the
  // file is complete, just wrong, so its size agrees.
  await stampTokenFile(tokensPath, tok.export(), tok.vocabSize, bpt);

  console.log(
    `\nwrote ${tokensPath} (${bpt}B/token, ${((len * bpt) / 1e6).toFixed(1)} MB), ` +
      `${maskPath}, .tokens.id, .tokenizer.json, .template.txt`,
  );
  console.log(`round-trip: disk token file matches the encoded head ✓`);
  console.log(`\nsample decode (first 120 tokens):\n${tok.decode(head)}`);
}

export const chatCorpusCommand: Command = {
  name: "chat-corpus",
  group: "prepare data",
  gpu: false,
  summary: "Turn a chat dataset into SFT tokens plus an assistant-only loss mask.",
  details: `Renders every conversation through the exporter's own chat template, encodes it with
the BASE MODEL'S tokenizer, and writes five files:

  <out>.tokens         the token stream
  <out>.tokens.id      which tokenizer produced it; later stages refuse a mismatch
  <out>.mask           1 where a token is part of an assistant turn, 0 elsewhere
  <out>.tokenizer.json the same vocab, with EOS moved to <|im_end|>
  <out>.template.txt   the chat template to embed in the fine-tuned GGUF

Feed all five to \`finetune\`. The tokenizer is REUSED, never retrained: the embedding matrix
froze when pretraining started, so a new vocab would not match the checkpoint. The command
aborts if the tokenizer lacks the ChatML specials.

--data takes a Hugging Face dataset id, or a local .jsonl of {"messages": [...]} rows. The
usual shapes (messages, ShareGPT conversations, Alpaca instruction/output) are detected
automatically.`,
  examples: [
    "chat-corpus --data HuggingFaceTB/smol-smoltalk --tokenizer data/blend.tokenizer.json --out data/chat",
    "chat-corpus --data ./my-conversations.jsonl --tokenizer data/blend.tokenizer.json --out data/chat --max-rows 5000",
  ],
  flags: [
    {
      name: "data",
      type: "string",
      placeholder: "ID|PATH",
      path: "file-in",
      required: true,
      describe: "Hugging Face dataset id, or a local .jsonl of conversations",
    },
    {
      name: "out",
      type: "string",
      placeholder: "PREFIX",
      path: "prefix-out",
      required: true,
      describe:
        "output prefix for the .tokens, .tokens.id, .mask, .tokenizer.json and .template.txt",
    },
    {
      name: "tokenizer",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the base model's tokenizer.json, reused verbatim",
    },
    {
      name: "max-rows",
      type: "number",
      default: 100000,
      describe: "stop after this many usable conversations",
    },
  ],
  run: run,
};
