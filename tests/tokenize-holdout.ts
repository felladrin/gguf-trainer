// `--holdout P` splits the token stream into a train file and a held-out tail,
// each stamped, so `eval-loss --holdout 1` scores tokens the run never saw.
// The two files must be exactly the unsplit stream cut in two: same tokens, same
// order, counts summing to the unsplit count.
//
// Run: bun --no-install tests/tokenize-holdout.ts

import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import type { TokenizerData } from "../src/tokenizer/bpe.ts";
import {
  checkTokenFileId,
  diskTokenSource,
  holdoutPath,
  splitHoldout,
  stampTokenFile,
  tokenBytes,
  writeTokenFile,
} from "../src/data/tokens.ts";
import { readGGUFFileHeader } from "../src/gguf/gguf.ts";
import { readRunRecord } from "../src/train/run-record.ts";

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

const dir = await mkdtemp(join(tmpdir(), "gguf-holdout-"));
try {
  const words = "the cat sat on a mat while dog ran far away from home".split(" ");
  const docs = Array.from(
    { length: 60 },
    (_, d) =>
      Array.from({ length: 5 + (d * 7) % 23 }, (_, i) => words[(d + i * 3) % words.length]).join(
        " ",
      ),
  );
  const textPath = join(dir, "corpus.txt");
  await writeFile(textPath, docs.join("<|endoftext|>"));
  const base = new BPETokenizer();
  base.train(words.join(" "), 300);
  const basePath = join(dir, "base.tokenizer.json");
  await writeFile(basePath, JSON.stringify(base.export()));
  const bpt = tokenBytes(base.vocabSize);
  const eos = base.eosId;

  // 1. The split helper on a hand-built stream, with a chunk small enough that
  //    both the backward scan and the copy cross chunk boundaries.
  {
    const path = join(dir, "hand.tokens");
    const stream = [5, eos, 5, 5, eos, 5, 5, 5, eos, 5, eos];
    await writeTokenFile(path, stream, bpt);
    await stampTokenFile(path, base.export(), base.vocabSize, bpt);
    // 30% of 11 rounds to 3, so the target cut is 8 and the look-back reaches a
    // cut of 5: the scan covers indices 4..7 and the last EOS there is at 4.
    const s = await splitHoldout(path, 30, base.export(), base.vocabSize, eos, 2);
    ok(s.train === 5 && s.holdout === 6 && s.atBoundary, `hand split: ${JSON.stringify(s)}`);
    const train = await ids(path, bpt), held = await ids(holdoutPath(path), bpt);
    ok(
      JSON.stringify([...train, ...held]) === JSON.stringify(stream),
      `hand split must be the stream cut in two: ${train} | ${held}`,
    );
    for (const p of [path, holdoutPath(path)]) {
      const v = await checkTokenFileId(p, base.export(), base.vocabSize, bpt);
      ok(v.status === "ok", `${p} must be stamped after the split: ${JSON.stringify(v)}`);
    }

    // The only boundary is further back than one held-out length: cut
    // mid-document at the target rather than hold out almost the whole stream.
    const flat = join(dir, "flat.tokens");
    const flatStream = [5, eos, ...Array.from({ length: 18 }, () => 5)];
    await writeTokenFile(flat, flatStream, bpt);
    const f = await splitHoldout(flat, 10, base.export(), base.vocabSize, eos, 3);
    ok(f.train === 18 && f.holdout === 2 && !f.atBoundary, `flat split: ${JSON.stringify(f)}`);
  }

  // 2. tokenize --holdout against an unsplit tokenize of the same corpus.
  const full = join(dir, "full");
  const unsplit = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    full,
    "--tokenizer",
    basePath,
  ]);
  ok(unsplit.code === 0, `unsplit tokenize failed: ${unsplit.err || unsplit.out}`);
  ok(!existsSync(`${full}.holdout.tokens`), "no --holdout must write no held-out file");
  const all = await ids(`${full}.tokens`, bpt);

  const split = join(dir, "split");
  const res = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    split,
    "--tokenizer",
    basePath,
    "--holdout",
    "10",
  ]);
  ok(res.code === 0, `tokenize --holdout 10 failed: ${res.err || res.out}`);
  const trainPath = `${split}.tokens`, heldPath = `${split}.holdout.tokens`;
  ok(
    res.out.includes(trainPath) && res.out.includes(heldPath),
    `tokenize --holdout must print both paths:\n${res.out}`,
  );
  const train = await ids(trainPath, bpt), held = await ids(heldPath, bpt);
  ok(
    train.length + held.length === all.length,
    `counts must sum to the unsplit count: ${train.length} + ${held.length} vs ${all.length}`,
  );
  ok(
    JSON.stringify([...train, ...held]) === JSON.stringify(all),
    "train + held-out must be the unsplit stream, in order",
  );
  ok(
    held.length >= Math.round(all.length * 0.1) && held.length <= 2 * Math.round(all.length * 0.1),
    `held-out must hold 10% to 20% of ${all.length} tokens, got ${held.length}`,
  );
  ok(train[train.length - 1] === eos, "the corpus has boundaries, so the cut must land on one");
  for (const p of [trainPath, heldPath]) {
    const v = await checkTokenFileId(p, base.export(), base.vocabSize, bpt);
    ok(v.status === "ok", `${p} must carry a valid stamp: ${JSON.stringify(v)}`);
  }
  // Each half gets its own data card, counting what that file holds. The corpus
  // ends every document with EOS and the cut is at a boundary here, so each
  // file's documents are its EOS count.
  const card = (p: string) =>
    existsSync(`${p}.card.json`) ? JSON.parse(readFileSync(`${p}.card.json`, "utf8")) : null;
  const eosIn = (xs: number[]) => xs.filter((x) => x === eos).length;
  for (const [p, xs, part] of [[trainPath, train, "train"], [heldPath, held, "holdout"]] as const) {
    const c = card(p);
    ok(
      c !== null && c.tokens === xs.length && c.bytes === xs.length * bpt &&
        c.docs === eosIn(xs) && c.split?.part === part && c.split?.percent === 10 &&
        c.split?.atBoundary === true && c.inputs?.length === 1,
      `the ${part} card must describe ${p} alone: ${JSON.stringify(c && { ...c, inputs: 0 })}`,
    );
  }
  // One long document: the cut splits it, so it counts once in each half.
  const longText = join(dir, "long.txt");
  writeFileSync(longText, "the cat sat on the mat and the dog ran ".repeat(40));
  const longOut = join(dir, "long");
  const longRun = await run([
    "tokenize",
    "--text",
    longText,
    "--out",
    longOut,
    "--tokenizer",
    basePath,
    "--holdout",
    "10",
  ]);
  const longCards = [card(`${longOut}.tokens`), card(`${longOut}.holdout.tokens`)];
  ok(
    longRun.code === 0 && longCards.every((c) => c?.docs === 1 && c.split?.atBoundary === false),
    `a document the cut splits counts in both halves: ${
      JSON.stringify(longCards.map((c) => c && [c.docs, c.split]))
    } ${longRun.err}`,
  );
  ok(
    new RegExp(`train part ${train.length} tokens`).test(res.out),
    `tokenize must print the train part's count:\n${res.out}`,
  );
  // The app reads the corpus size for its budget from --json's tokenCount: after
  // a split it must be the train part's, not the unsplit total.
  const asJson = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    join(dir, "split-json"),
    "--tokenizer",
    basePath,
    "--holdout",
    "10",
    "--json",
  ]);
  ok(asJson.code === 0, `tokenize --holdout --json failed: ${asJson.err}`);
  const doc = JSON.parse(asJson.out);
  ok(
    doc.tokenCount === train.length && doc.holdout?.tokenCount === held.length &&
      doc.holdout?.percent === 10 &&
      doc.holdout?.path === `${join(dir, "split-json")}.holdout.tokens` &&
      doc.holdout?.atBoundary === true,
    `--json must give the train part's count and the held-out file: ${asJson.out}`,
  );

  // preview reads the held-out file through the train file's tokenizer, the
  // only one tokenize writes; the stamp still decides whether they match.
  const peek = await run(["preview", "--data", heldPath, "--samples", "1"]);
  ok(
    peek.code === 0 &&
      peek.out.includes(`decoded with ${split.split(/[\\/]/).pop()}.tokenizer.json`),
    `preview must read the held-out file with the split's tokenizer (exit ${peek.code}): ${peek.err}`,
  );

  // A later part that is missing, or that fails only after the first part was
  // encoded, leaves the earlier split exactly as it was, and no .part file.
  const kept = [trainPath, heldPath].flatMap((p) => [p, `${p}.id`, `${p}.card.json`]);
  const before = kept.map((p) => readFileSync(p));
  const emptyPart = join(dir, "empty.txt");
  writeFileSync(emptyPart, "");
  for (const [what, later] of [["missing", join(dir, "missing.txt")], ["empty", emptyPart]]) {
    const bad = await run([
      "tokenize",
      "--text",
      `${textPath},${later}`,
      "--out",
      split,
      "--tokenizer",
      basePath,
      "--holdout",
      "10",
    ]);
    const after = kept.map((p) => existsSync(p) ? readFileSync(p) : null);
    ok(
      bad.code === 1 && after.every((b, i) => b !== null && b.equals(before[i])) &&
        !existsSync(`${trainPath}.part`) && !existsSync(`${heldPath}.part`),
      `a ${what} later part must leave the earlier split untouched (exit ${bad.code}): ${bad.err}`,
    );
  }

  // A cut that fails (too few tokens to hold out 99.999%) under another
  // tokenizer leaves the tokenizer beside the old tokens as it was: the cut runs
  // before the tokenizer is written, so old tokens never sit beside a new one.
  const other = new BPETokenizer();
  other.train(words.join(" "), 290);
  const otherPath = join(dir, "other.tokenizer.json");
  await writeFile(otherPath, JSON.stringify(other.export()));
  const pairBefore = [`${split}.tokenizer.json`, ...kept].map((p) => readFileSync(p));
  const tooMuch = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    split,
    "--tokenizer",
    otherPath,
    "--holdout",
    "99.999",
  ]);
  ok(
    tooMuch.code !== 0 && tooMuch.err.includes("too few to hold out") &&
      [`${split}.tokenizer.json`, ...kept].every((p, i) => readFileSync(p).equals(pairBefore[i])),
    `a failed cut must leave the tokenizer and the split as they were (exit ${tooMuch.code}): ${tooMuch.err}`,
  );

  // A plain re-run writes the whole stream again, so the old held-out file is now
  // the tail of the training file. It must not survive to be scored.
  const again = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    split,
    "--tokenizer",
    basePath,
  ]);
  ok(again.code === 0, `plain tokenize after a split failed: ${again.err || again.out}`);
  ok(
    !existsSync(heldPath) && !existsSync(`${heldPath}.id`) && !existsSync(`${heldPath}.card.json`),
    "a plain tokenize must remove the held-out file it no longer matches, with its stamp and card",
  );
  ok(
    card(trainPath)?.split === undefined && card(trainPath)?.docs === eosIn(all),
    `an unsplit token card carries no split and counts every document: ${
      JSON.stringify(card(trainPath)?.split)
    }`,
  );
  ok(
    (await ids(trainPath, bpt)).length === all.length,
    "a plain tokenize after a split writes the whole stream",
  );

  // 3. Out-of-range values are usage errors, refused before any file is written.
  for (const bad of ["100", "-1", "150"]) {
    const prefix = join(dir, `bad${bad}`);
    const r = await run([
      "tokenize",
      "--text",
      textPath,
      "--out",
      prefix,
      "--tokenizer",
      basePath,
      "--holdout",
      bad,
    ]);
    ok(r.code === 1 && r.err.includes("--holdout"), `--holdout ${bad} must exit 1: ${r.err}`);
    ok(!existsSync(`${prefix}.tokens`), `--holdout ${bad} must be refused before writing`);
  }

  // 4. Raw-text pretrain takes the same flag and trains on the train part. The
  //    run stops at the LoRA-without-resume guard, after data loading.
  const rawText = join(dir, "raw.txt");
  await writeFile(rawText, docs.join("<|endoftext|>"));
  const pre = [
    "pretrain",
    "--data",
    rawText,
    "--out",
    join(dir, "model.gguf"),
    "--steps",
    "1",
    "--hidden",
    "64",
    "--layers",
    "1",
    "--head-dim",
    "16",
    "--seq-len",
    "16",
    "--batch",
    "1",
    "--lora-rank",
    "1",
    "--holdout",
    "10",
  ];
  const tokensIn = join(dir, "in.tokens");
  await writeTokenFile(tokensIn, [5, eos], bpt);
  const onTokens = [...pre];
  onTokens[onTokens.indexOf("--data") + 1] = tokensIn;
  const refused = await run(onTokens);
  ok(
    refused.code === 1 && refused.err.includes("--holdout") && refused.err.includes(".txt"),
    `pretrain --holdout on a .tokens file must be refused: ${refused.err || refused.out}`,
  );
  // A first run without --holdout leaves an unsplit raw.tokens, which a plain
  // run would reuse; the --holdout run after it must rebuild and split instead.
  const first = await run(pre.slice(0, -2));
  if (/no GPU adapter found/.test(first.err)) {
    console.log("  SKIP pretrain --holdout check: no GPU adapter found");
  } else {
    ok(!existsSync(join(dir, "raw.holdout.tokens")), "a plain pretrain must not split");
    const p = await run(pre);
    ok(
      p.err.includes("--lora-rank needs --resume"),
      `pretrain should reach the LoRA guard: ${p.err}`,
    );
    const stem = join(dir, "raw");
    const tok = BPETokenizer.fromData(
      JSON.parse(await readFile(`${stem}.tokenizer.json`, "utf8")) as TokenizerData,
    );
    const pb = tokenBytes(tok.vocabSize);
    ok(
      existsSync(`${stem}.holdout.tokens`),
      "pretrain --holdout must rebuild and split, not reuse the unsplit raw.tokens",
    );
    const ptrain = await ids(`${stem}.tokens`, pb), pheld = await ids(`${stem}.holdout.tokens`, pb);
    ok(
      p.out.includes(`${stem}.tokens`) && p.out.includes(`${stem}.holdout.tokens`),
      `pretrain --holdout must print both paths:\n${p.out}`,
    );
    ok(
      pheld.length > 0 && ptrain[ptrain.length - 1] === tok.eosId,
      "pretrain must split at a boundary",
    );
    for (const f of [`${stem}.tokens`, `${stem}.holdout.tokens`]) {
      const v = await checkTokenFileId(f, tok.export(), tok.vocabSize, pb);
      ok(v.status === "ok", `${f} must carry a valid stamp: ${JSON.stringify(v)}`);
    }

    // A plain run after the split must train on the whole corpus, not reuse the
    // truncated stream, and the held-out file it would now overlap must go.
    const plain = await run(pre.slice(0, -2));
    ok(plain.err.includes("--lora-rank needs --resume"), `plain rerun: ${plain.err}`);
    ok(
      !existsSync(`${stem}.holdout.tokens`) && !existsSync(`${stem}.holdout.tokens.id`),
      "a plain pretrain after a split must remove the held-out file",
    );
    const full = await ids(`${stem}.tokens`, pb);
    ok(
      full.length === ptrain.length + pheld.length,
      `a plain pretrain after a split must rebuild the whole stream: ${full.length} vs ` +
        `${ptrain.length} + ${pheld.length}`,
    );

    // The same through the multi-part rebuild, which publishes by rename.
    const raw2 = join(dir, "raw2.txt");
    await writeFile(raw2, docs.slice(0, 20).join("<|endoftext|>"));
    const parts = [...pre];
    parts[parts.indexOf("--data") + 1] = `${rawText},${raw2}`;
    const splitParts = await run(parts);
    ok(
      splitParts.err.includes("--lora-rank needs --resume") &&
        existsSync(`${stem}.holdout.tokens`),
      `multi-part --holdout must split: ${splitParts.err}`,
    );
    await run(parts.slice(0, -2));
    ok(
      !existsSync(`${stem}.holdout.tokens`) && !existsSync(`${stem}.holdout.tokens.id`),
      "a plain multi-part pretrain after a split must remove the held-out file",
    );

    // A real one-step run records its split, so a resume on another one is refused.
    const trained = join(dir, "trained.gguf");
    const realArgs = [...pre.slice(0, pre.indexOf("--lora-rank")), "--holdout", "10"];
    realArgs[realArgs.indexOf("--out") + 1] = trained;
    const real = await run(realArgs);
    ok(real.code === 0, `one-step pretrain --holdout failed: ${real.err || real.out}`);
    const rec = readRunRecord(await readGGUFFileHeader(trained));
    ok(
      rec.kind === "record" && rec.record.holdout === 10,
      `the checkpoint must record --holdout 10: ${JSON.stringify(rec)}`,
    );
  }

  console.log("tokenize-holdout: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
}
