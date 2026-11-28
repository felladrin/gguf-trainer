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
import {
  diskTokenSource,
  type IdArray,
  idArrayFor,
  stampTokenFile,
  tokenBytes,
  writeTokenFile,
} from "../data/tokens.ts";
import { readFileBytes, readFileText, writeFileBytes } from "../io.ts";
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
        `render needs. A base trained here gets them from \`tokenize --curriculum-specials\`; a ` +
        `foreign checkpoint must already carry ChatML in its specials list, not just its vocab.`,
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

  // --- 3. Encode + assistant-only mask ----------------------------------------

  // Growable typed arrays: a plain number[] hits V8's max fast-array length past
  // ~10^8 tokens, and a single joined string would exceed the ~512MB string cap.
  console.log("encoding corpus (per conversation, with assistant-only mask) …");
  const t0 = performance.now();
  const IdBuffer = idArrayFor(tok.vocabSize);
  let ids: IdArray = new IdBuffer(1 << 24);
  let sup = new Uint8Array(1 << 24);
  let len = 0;
  const decode = (x: number[]) => tok.decode(x);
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
    if (len + e.length + 1 > ids.length) {
      const cap = Math.max(ids.length * 2, len + e.length + 1);
      const grownIds = new IdBuffer(cap);
      grownIds.set(ids.subarray(0, len));
      ids = grownIds;
      const grownSup = new Uint8Array(cap);
      grownSup.set(sup.subarray(0, len));
      sup = grownSup;
    }
    ids.set(e, len);
    sup.set(m, len);
    len += e.length;
    ids[len] = sepId; // separator is scaffolding, never supervised
    sup[len] = 0;
    len++;
    if (i > 0 && i % 10000 === 0) {
      console.log(`  ${i}/${convos.length} convos, ${(len / 1e6).toFixed(1)}M tokens`);
    }
  }
  const stream = ids.subarray(0, len);
  const mask = sup.subarray(0, len);
  let kept = 0;
  for (let i = 0; i < len; i++) kept += mask[i];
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
  if (kept === 0) die("mask supervises nothing: check the ChatML specials and the template");

  // --- 4. Write + round-trip check --------------------------------------------

  const bpt = tokenBytes(tok.vocabSize);
  await writeTokenFile(`${outPrefix}.tokens`, stream, bpt);
  await writeTokenFile(`${outPrefix}.mask`, mask, bpt);
  await writeFileBytes(
    `${outPrefix}.tokenizer.json`,
    new TextEncoder().encode(JSON.stringify(tok.export())),
  );
  await writeFileBytes(
    `${outPrefix}.template.txt`,
    new TextEncoder().encode(DEFAULT_CHAT_TEMPLATE),
  );

  const src = await diskTokenSource(`${outPrefix}.tokens`, bpt);
  const maskSrc = await diskTokenSource(`${outPrefix}.mask`, bpt);
  if (src.length !== len) die(`round-trip length mismatch: wrote ${len}, read ${src.length}`);
  if (maskSrc.length !== len) die(`mask length ${maskSrc.length} != tokens ${len}`);
  const head = src.window(0, 64);
  for (let i = 0; i < head.length; i++) {
    if (head[i] !== stream[i]) die(`round-trip mismatch at token ${i}`);
  }
  src.close();
  maskSrc.close();

  // After the round trip, not before it. A file that fails the check must not
  // ship with a valid identity beside it, or the next run reports a match on
  // bytes nobody verified. The byte size in the stamp cannot catch that one: the
  // file is complete, just wrong, so its size agrees.
  await stampTokenFile(`${outPrefix}.tokens`, tok.export(), tok.vocabSize, bpt);

  console.log(
    `\nwrote ${outPrefix}.tokens (${bpt}B/token, ${((len * bpt) / 1e6).toFixed(1)} MB), ` +
      `${outPrefix}.mask, .tokens.id, .tokenizer.json, .template.txt`,
  );
  console.log(`round-trip: disk token file matches the encoded head ✓`);
  console.log(
    `\nsample decode (first 120 tokens):\n${tok.decode(Array.from(stream.subarray(0, 120)))}`,
  );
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
