// `tokenize` counts what predicts a bad run while it encodes (#214): text bytes
// per token, the share of the vocab that appears, each special token's count,
// and exact duplicate documents. It prints them and records them in the data
// card and in --json; with --holdout each half reports its own file.
//
// Every expected value here is worked out again from the files and the
// documents, not read back from the code that wrote it.
//
// Run: bun --no-install tests/tokenize-diagnostics.ts

import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { CURRICULUM_SPECIALS } from "../src/data/chat.ts";
import { diskTokenSource, tokenBytes } from "../src/data/tokens.ts";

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

async function ids(path: string, bpt: 2 | 4): Promise<number[]> {
  const src = await diskTokenSource(path, bpt);
  try {
    return src.window(0, src.length);
  } finally {
    src.close();
  }
}

const card = (path: string) => JSON.parse(readFileSync(`${path}.card.json`, "utf8"));
const utf8 = (s: string) => new TextEncoder().encode(s).length;
const near = (a: number, b: number) => Math.abs(a - b) < 1e-12;

const dir = await mkdtemp(join(tmpdir(), "gguf-tokenize-diag-"));
try {
  const tok = new BPETokenizer();
  tok.train("the cat sat on a mat. a dog ran far. olá mundo.\n".repeat(40), 400, [
    "<|endoftext|>",
    ...CURRICULUM_SPECIALS,
  ]);
  const basePath = join(dir, "base.tokenizer.json");
  await writeFile(basePath, JSON.stringify(tok.export()));
  const bpt = tokenBytes(tok.vocabSize);
  const sp = (s: string) => tok.idOf(s)!;
  ok(tok.eosId === sp("<|endoftext|>"), "the test tokenizer ends documents with <|endoftext|>");

  // The expected diagnostics of a file, from its ids and the documents it holds.
  const expected = (fileIds: number[], docs: string[]) => {
    const kept = new Set<string>();
    let duplicateDocs = 0;
    for (const d of docs) {
      if (kept.has(d)) duplicateDocs++;
      kept.add(d);
    }
    return {
      textBytesPerToken: docs.reduce((a, d) => a + utf8(d), 0) / fileIds.length,
      vocabCoverage: new Set(fileIds).size / tok.vocabSize,
      specialCounts: Object.fromEntries(
        tok.specials.map((s) => [s, fileIds.filter((x) => x === sp(s)).length]),
      ),
      duplicateDocs,
    };
  };
  const same = (got: Record<string, unknown>, want: ReturnType<typeof expected>, what: string) =>
    ok(
      near(got.textBytesPerToken as number, want.textBytesPerToken) &&
        near(got.vocabCoverage as number, want.vocabCoverage) &&
        JSON.stringify(got.specialCounts) === JSON.stringify(want.specialCounts) &&
        got.duplicateDocs === want.duplicateDocs,
      `${what}: got ${
        JSON.stringify({
          textBytesPerToken: got.textBytesPerToken,
          vocabCoverage: got.vocabCoverage,
          specialCounts: got.specialCounts,
          duplicateDocs: got.duplicateDocs,
        })
      }, want ${JSON.stringify(want)}`,
    );

  // 1. One file: a known duplicate, known special counts, a multi-byte letter.
  const docs = [
    "the cat sat on a mat.",
    "a dog ran <|im_start|>far<|im_end|> away.",
    "the cat sat on a mat.",
    "olá mundo.",
    "<|im_start|>a dog<|im_end|> <|im_start|>ran<|im_end|>",
  ];
  const textPath = join(dir, "c.txt");
  // The text around each separator is trimmed, as tokenize trims it.
  await writeFile(textPath, docs.join("\n<|endoftext|>\n") + "\n");
  const out = join(dir, "one");
  const r = await run(["tokenize", "--text", textPath, "--out", out, "--tokenizer", basePath]);
  ok(r.code === 0, `tokenize failed: ${r.err || r.out}`);
  const oneIds = await ids(`${out}.tokens`, bpt);
  const want = expected(oneIds, docs);
  ok(
    want.duplicateDocs === 1 && want.specialCounts["<|endoftext|>"] === 5 &&
      want.specialCounts["<|im_start|>"] === 3 && want.specialCounts["<|im_end|>"] === 3 &&
      want.specialCounts["<think>"] === 0 && Object.keys(want.specialCounts).length === 11,
    `the fixture must hold one duplicate, 5 EOS, 3 of each ChatML pair, and no <think>: ${
      JSON.stringify(want)
    }`,
  );
  same(card(`${out}.tokens`), want, "the card");
  ok(
    r.out.includes(
      `Diagnostics for one.tokens: ${want.textBytesPerToken.toFixed(2)} text bytes per token, ` +
        `${new Set(oneIds).size} of ${tok.vocabSize} vocab ids appear`,
    ) && r.out.includes("1 exact duplicate document") &&
      r.out.includes("special tokens: <|endoftext|> 5, <|im_start|> 3, <|im_end|> 3, <think> 0"),
    `tokenize must print the diagnostics:\n${r.out}`,
  );
  // textBytesPerToken is text over tokens, not the id width that bytesPerToken is.
  ok(card(`${out}.tokens`).bytesPerToken === bpt, "bytesPerToken stays the id width");

  const j = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    join(dir, "json"),
    "--tokenizer",
    basePath,
    "--json",
  ]);
  ok(j.code === 0, `tokenize --json failed: ${j.err}`);
  same(JSON.parse(j.out), want, "--json");

  // 2. --holdout: each half counts its own file and its own documents. The
  // duplicate pair sits in the train half, so the held-out file has none; the
  // ChatML pairs sit in the tail, so the train file has none.
  const filler = Array.from({ length: 30 }, (_, i) => `the cat sat ${i % 2 ? "far" : "on"} a mat.`)
    .map((d, i) => `${d} ${"a dog ran. ".repeat(i % 4)}`.trim());
  const tail = ["<|im_start|>olá<|im_end|> mundo.", "a dog ran far away.", "olá mundo."];
  const splitDocs = [...filler, ...tail];
  const splitText = join(dir, "split.txt");
  await writeFile(splitText, splitDocs.join("<|endoftext|>"));
  const s = join(dir, "s");
  const h = await run([
    "tokenize",
    "--text",
    splitText,
    "--out",
    s,
    "--tokenizer",
    basePath,
    "--holdout",
    "10",
    "--json",
  ]);
  ok(h.code === 0, `tokenize --holdout failed: ${h.err}`);
  const train = await ids(`${s}.tokens`, bpt), held = await ids(`${s}.holdout.tokens`, bpt);
  // Where each document ends in the whole stream, EOS included.
  let at = 0;
  const ends = splitDocs.map((d) => (at += tok.encode(d).length + 1));
  const cut = train.length;
  const trainDocs = splitDocs.filter((_, i) => (i === 0 ? 0 : ends[i - 1]) < cut);
  const heldDocs = splitDocs.filter((_, i) => ends[i] > cut);
  const wantTrain = expected(train, trainDocs), wantHeld = expected(held, heldDocs);
  ok(
    wantTrain.duplicateDocs > 0 && wantHeld.duplicateDocs === 0 &&
      wantHeld.specialCounts["<|im_start|>"] === 1 && wantTrain.specialCounts["<|im_start|>"] === 0,
    `the fixture must put the duplicates in the train half and ChatML in the tail: ${
      JSON.stringify([wantTrain, wantHeld])
    }`,
  );
  same(card(`${s}.tokens`), wantTrain, "the train card");
  same(card(`${s}.holdout.tokens`), wantHeld, "the held-out card");
  const hj = JSON.parse(h.out);
  same(hj, wantTrain, "--json, the train part");
  same(hj.holdout, wantHeld, "--json, the held-out part");

  // 2b. The same documents as two --text parts, the cut in the second: each
  // document's end in the stream carries the earlier parts' tokens, and the
  // halves' document ranges come from those ends.
  const p1 = join(dir, "p1.txt"), p2 = join(dir, "p2.txt");
  await writeFile(p1, splitDocs.slice(0, 16).join("<|endoftext|>"));
  await writeFile(p2, splitDocs.slice(16).join("<|endoftext|>"));
  const s2 = join(dir, "s2");
  const h2 = await run([
    "tokenize",
    "--text",
    `${p1},${p2}`,
    "--out",
    s2,
    "--tokenizer",
    basePath,
    "--holdout",
    "10",
  ]);
  ok(h2.code === 0, `tokenize --holdout on two parts failed: ${h2.err}`);
  ok(
    readFileSync(`${s2}.tokens`).equals(readFileSync(`${s}.tokens`)) &&
      readFileSync(`${s2}.holdout.tokens`).equals(readFileSync(`${s}.holdout.tokens`)),
    "two parts must give the one file's token streams, or the cards below compare nothing",
  );
  same(card(`${s2}.tokens`), wantTrain, "the two-part train card");
  same(card(`${s2}.holdout.tokens`), wantHeld, "the two-part held-out card");

  // 3. A document the cut splits counts whole in both halves, so each half's
  // textBytesPerToken is the whole document's bytes over that file's tokens.
  const long = "the cat sat on a mat and a dog ran far ".repeat(40).trim();
  const longText = join(dir, "long.txt");
  await writeFile(longText, long);
  const l = join(dir, "long");
  const lr = await run([
    "tokenize",
    "--text",
    longText,
    "--out",
    l,
    "--tokenizer",
    basePath,
    "--holdout",
    "10",
  ]);
  ok(lr.code === 0, `tokenize --holdout on one document failed: ${lr.err}`);
  const lt = card(`${l}.tokens`), lh = card(`${l}.holdout.tokens`);
  ok(
    lt.split?.atBoundary === false && near(lt.textBytesPerToken, utf8(long) / lt.tokens) &&
      near(lh.textBytesPerToken, utf8(long) / lh.tokens) && lt.duplicateDocs === 0 &&
      lh.duplicateDocs === 0,
    `a split document counts whole in both halves: ${
      JSON.stringify([lt.textBytesPerToken, lh.textBytesPerToken, utf8(long), lt.tokens, lh.tokens])
    }`,
  );

  console.log("tokenize-diagnostics: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
}
