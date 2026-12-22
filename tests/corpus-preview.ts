// `preview` shows the first samples of a corpus before a GPU day goes into it:
// raw text as it is, and a `.tokens` file decoded through the tokenizer beside
// it. The PTB rules from scripts/detokenize-corpus.ts count damage in what is
// shown rather than repair it, since a repaired preview would hide the damage.
//
// Run: bun --no-install tests/corpus-preview.ts

import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { stampTokenFile, tokenBytes, writeTokenFile } from "../src/data/tokens.ts";
import { textSamples, tokenSamples } from "../src/commands/preview.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

async function run(args: string[]): Promise<{ code: number; out: string; err: string }> {
  const proc = Bun.spawn(["bun", "--no-install", "cli.ts", ...args], {
    cwd: import.meta.dir + "/..",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [code, out, err] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { code, out, err };
}

const dir = await mkdtemp(join(tmpdir(), "gguf-preview-"));
try {
  // 1. Raw text: the first N documents, as they are, with damage counted.
  const docs = [
    "The first story begins here.\nIt has two lines.",
    "you could n't blame it on the rain",
    "A third document that must not be shown.",
  ];
  const textPath = join(dir, "corpus.txt");
  await writeFile(textPath, docs.join("<|endoftext|>"));
  const t = await run(["preview", "--data", textPath, "--samples", "2"]);
  ok(t.code === 0, `preview of a text file failed: ${t.err || t.out}`);
  ok(
    t.out.includes(docs[0]) && t.out.includes(docs[1]) && !t.out.includes(docs[2]),
    `preview --samples 2 must show the first two documents only:\n${t.out}`,
  );
  ok(t.out.includes("could n't"), "the preview must show damage as it is, not repaired");
  ok(
    /1 of 3 lines/.test(t.out) && t.out.includes("scripts/detokenize-corpus.ts"),
    `the preview must count the damaged lines and name the fix:\n${t.out}`,
  );

  // 2. Comma-separated parts: samples continue into the next part.
  const part2 = join(dir, "corpus-p2.txt");
  await writeFile(part2, "The second part opens with this.<|endoftext|>And then this.");
  const parts = await run(["preview", "--data", `${textPath},${part2}`, "--samples", "4"]);
  ok(parts.code === 0, `preview of parts failed: ${parts.err || parts.out}`);
  ok(
    parts.out.includes(docs[2]) && parts.out.includes("The second part opens with this.") &&
      !parts.out.includes("And then this."),
    `preview must read on into the next part for its samples:\n${parts.out}`,
  );

  // 3. --chars bounds what each sample prints.
  const long = join(dir, "long.txt");
  await writeFile(long, "word ".repeat(400));
  const cut = await run(["preview", "--data", long, "--samples", "1", "--chars", "50"]);
  ok(cut.code === 0, `preview --chars failed: ${cut.err || cut.out}`);
  ok(
    !cut.out.includes("word ".repeat(11)) && cut.out.includes("1949 more characters"),
    `--chars 50 must cut the sample and say how much was left out:\n${cut.out}`,
  );

  // The read budget stops inside a document with no separators, and says so,
  // rather than reading a whole part to show its first characters.
  const capped = await textSamples([long], 3, 100);
  ok(
    capped.length === 1 && capped[0].partial && capped[0].text.length <= 100,
    `a budget of 100 bytes must give one partial sample: ${JSON.stringify(capped)}`,
  );
  const whole = await textSamples([long], 3);
  ok(whole.length === 1 && !whole[0].partial, "a file read to its end is not partial");

  // One document is held to `cap` characters, and the scan goes on to the next
  // one, so a single huge document cannot fill memory with text nobody sees.
  const huge = join(dir, "huge.txt");
  await writeFile(huge, "x".repeat(5000) + "<|endoftext|>after the huge one");
  const held = await textSamples([huge], 2, undefined, 100);
  ok(
    held.length === 2 && held[0].text.length === 100 && held[0].partial &&
      held[1].text === "after the huge one" && !held[1].partial,
    `a text sample must stop at the cap and the next one still be found: ${
      JSON.stringify(held.map((h) => [h.text.length, h.partial, h.text.slice(0, 20)]))
    }`,
  );

  // 4. A .tokens file decodes through the tokenizer beside it, to the exact text.
  const tok = new BPETokenizer();
  tok.train(docs.join(" "), 300);
  const tokDocs = ["The first story begins here.", "It has two lines."];
  const ids: number[] = [];
  for (const d of tokDocs) ids.push(...tok.encode(d), tok.eosId);
  const tokensPath = join(dir, "data.tokens");
  const bpt = tokenBytes(tok.vocabSize);
  await writeTokenFile(tokensPath, ids, bpt);
  await stampTokenFile(tokensPath, tok.export(), tok.vocabSize, bpt);
  await writeFile(join(dir, "data.tokenizer.json"), JSON.stringify(tok.export()));
  const decoded = await run(["preview", "--data", tokensPath]);
  ok(decoded.code === 0, `preview of a .tokens file failed: ${decoded.err || decoded.out}`);
  for (const d of tokDocs) {
    ok(
      decoded.out.includes(`\n${d}\n`),
      `the decoded sample "${d}" must appear whole:\n${decoded.out}`,
    );
  }
  ok(decoded.out.includes("data.tokenizer.json"), "the preview must name the tokenizer it used");

  // A chat corpus moves EOS to <|im_end|>, so a sample ends at <|endoftext|>
  // (one conversation, not one turn), and the control tokens that decode()
  // drops are shown, since a missing <|im_end|> is what a preview should catch.
  const chat = new BPETokenizer();
  chat.train("system user assistant hello there", 300, [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
  ]);
  const sp = (t: string) => chat.idOf(t)!;
  chat.eosId = sp("<|im_end|>");
  const convo = [
    sp("<|im_start|>"),
    ...chat.encode("user\nhello"),
    sp("<|im_end|>"),
    ...chat.encode("\n"),
    sp("<|im_start|>"),
    ...chat.encode("assistant\nthere"),
    sp("<|im_end|>"),
    sp("<|endoftext|>"),
  ];
  const chatIds = [...convo, ...convo];
  const chatPath = join(dir, "chat.tokens");
  const cbpt = tokenBytes(chat.vocabSize);
  await writeTokenFile(chatPath, chatIds, cbpt);
  await stampTokenFile(chatPath, chat.export(), chat.vocabSize, cbpt);
  await writeFile(join(dir, "chat.tokenizer.json"), JSON.stringify(chat.export()));
  // chat-corpus writes the mask; it is what marks the file as a chat corpus.
  await writeFile(join(dir, "chat.mask"), new Uint8Array(chatIds.length));
  const c = await run(["preview", "--data", chatPath, "--samples", "1"]);
  ok(c.code === 0, `preview of a chat .tokens file failed: ${c.err || c.out}`);
  ok(
    c.out.includes(
      "\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nthere<|im_end|>\n",
    ),
    `a chat sample must be the whole conversation with its control tokens:\n${c.out}`,
  );
  ok(c.out.includes("split on <|endoftext|>"), "the preview must say where samples split");

  // The same chat tokenizer used by `tokenize` (continuing a chat model, or a
  // foreign base whose EOS is <|im_end|>): documents end at EOS, there is no
  // mask, and <|endoftext|> in the vocab must not merge them into one sample.
  const contDocs = ["Story one is short.", "Story two is short too.", "Story three ends it."];
  const contIds: number[] = [];
  for (const d of contDocs) contIds.push(...chat.encode(d), chat.eosId);
  const contPath = join(dir, "cont.tokens");
  await writeTokenFile(contPath, contIds, cbpt);
  await stampTokenFile(contPath, chat.export(), chat.vocabSize, cbpt);
  await writeFile(join(dir, "cont.tokenizer.json"), JSON.stringify(chat.export()));
  const cont = await run(["preview", "--data", contPath, "--samples", "3"]);
  ok(cont.code === 0, `preview of a tokenize file with EOS <|im_end|> failed: ${cont.err}`);
  ok(
    cont.out.includes("sample 3 of 3") && contDocs.every((d) => cont.out.includes(`\n${d}\n`)) &&
      cont.out.includes("split on <|im_end|>"),
    `a tokenize file must split at its EOS, one document per sample:\n${cont.out}`,
  );

  // One .tokens sample is held to `cap` tokens, and the scan goes on to the next.
  const bigIds = [...Array(300).fill(chat.encode("x")[0]), chat.eosId, ...chat.encode("after")];
  const bigPath = join(dir, "big.tokens");
  await writeTokenFile(bigPath, bigIds, cbpt);
  const bigHeld = await tokenSamples(bigPath, chat, chat.eosId, 2, undefined, 50);
  ok(
    bigHeld.length === 2 && bigHeld[0].text.length === 50 && bigHeld[0].partial &&
      bigHeld[1].text === "after",
    `a .tokens sample must stop at the cap and the next one still be found: ${
      JSON.stringify(bigHeld.map((h) => [h.text.length, h.partial, h.text.slice(0, 20)]))
    }`,
  );

  // 5. A .tokens file without its tokenizer, or with another one, is refused.
  const lonely = join(dir, "lonely.tokens");
  await writeTokenFile(lonely, ids, bpt);
  const missing = await run(["preview", "--data", lonely]);
  ok(
    missing.code === 1 && missing.err.includes("lonely.tokenizer.json"),
    `a .tokens file without its tokenizer must exit 1 naming it: ${missing.err}`,
  );
  const other = new BPETokenizer();
  other.train("completely different words zzz qqq", 300);
  await writeFile(join(dir, "data.tokenizer.json"), JSON.stringify(other.export()));
  const wrong = await run(["preview", "--data", tokensPath]);
  ok(
    wrong.code === 1 && wrong.err.includes("different tokenizer"),
    `a .tokens file beside another tokenizer must exit 1: ${wrong.err}`,
  );

  console.log("corpus-preview: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
}
