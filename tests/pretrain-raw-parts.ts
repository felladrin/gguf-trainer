// Raw pretrain must accept the comma-separated corpus parts produced by
// `corpus --parts N` and used by the app's scratch recipe. The test stops at
// the existing LoRA-without-resume guard, after data loading but before training:
// reaching that guard proves every part was read and encoded without training.
// A second run with a missing later part checks that the prior token file survives.
// A mixed .tokens/.txt list must be refused before either input is changed.
//
// Run: bun --no-install tests/pretrain-raw-parts.ts

import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { corpusParts } from "../app/src/shared/recipes.ts";
import { encodeCorpus } from "../src/commands/pretrain.ts";
import { diskTokenSource, tokenBytes } from "../src/data/tokens.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import type { TokenizerData } from "../src/tokenizer/bpe.ts";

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

const dir = await mkdtemp(join(tmpdir(), "gguf-pretrain-raw-parts-"));
let ran = false;
try {
  // textStep() passes corpusParts(out, parts).join(",") to scratch pretrain.
  const paths = corpusParts(join(dir, "corpus.txt"), 3);
  ok(paths.length === 3, "the scratch recipe fixture should have three parts");
  const texts = [
    "the first part has a cat<|endoftext|>",
    "the second part has a dog<|endoftext|>",
    "the third part has a bird<|endoftext|>",
  ];
  await Promise.all(paths.map((path, i) => writeFile(path, texts[i])));

  const args = [
    "pretrain",
    "--data",
    paths.join(","),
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
    // One window (--seq-len + 1 tokens) has to fit this small corpus, or the run
    // refuses it before it reaches the LoRA guard.
    "--seq-len",
    "16",
    "--batch",
    "1",
    "--lora-rank",
    "1",
  ];
  const aTokens = join(dir, "a.tokens");
  const aTokensId = `${aTokens}.id`;
  const bText = join(dir, "b.txt");
  const originalTokens = new TextEncoder().encode("original tokens bytes");
  const originalStamp = new TextEncoder().encode('{"tokenizer":"original"}');
  await Promise.all([
    writeFile(aTokens, originalTokens),
    writeFile(aTokensId, originalStamp),
    writeFile(bText, "second part is raw text<|endoftext|>"),
  ]);
  const mixedArgs = [...args];
  mixedArgs[mixedArgs.indexOf("--data") + 1] = `${aTokens},${bText}`;
  mixedArgs[mixedArgs.indexOf("--out") + 1] = join(dir, "mixed-model.gguf");
  const mixed = await run(mixedArgs);
  const afterTokens = await readFile(aTokens);
  const afterStamp = await readFile(aTokensId).catch(() => null);
  const tokensChanged = !afterTokens.equals(originalTokens);
  const stampChanged = afterStamp === null || !afterStamp.equals(originalStamp);
  const mixedText = mixed.err || mixed.out;
  ok(
    mixed.code === 1 &&
      mixedText.includes("comma-separated") &&
      mixedText.includes("raw .txt") &&
      !tokensChanged &&
      !stampChanged,
    `mixed input must be refused before I/O; error=${mixedText}; tokensChanged=${tokensChanged}; stampChanged=${stampChanged}`,
  );

  // A card left from an earlier stream must not outlive its rebuild.
  const staleCard = `${paths[0].replace(/\.[a-z]+$/i, "")}.tokens.card.json`;
  await writeFile(staleCard, '{"format":1,"kind":"tokens"}');
  const result = await run(args);
  if (/no GPU adapter found/.test(result.err)) {
    console.log("  SKIP pretrain raw-parts integration check: no GPU adapter found");
  } else {
    ran = true;
    ok(
      result.err.includes("--lora-rank needs --resume"),
      `raw parts should reach the later LoRA guard, got ${result.err || result.out}`,
    );
    ok(
      (result.out.match(/Pretokenized:/g) ?? []).length === paths.length,
      `all three raw parts should be encoded, got:\n${result.out}`,
    );

    ok(
      !(await readFile(staleCard).then(() => true, () => false)),
      "a multi-part rebuild must drop the old token card",
    );
    const stem = paths[0].replace(/\.[a-z]+$/i, "");
    const tokenizerPath = `${stem}.tokenizer.json`;
    const tokensPath = `${stem}.tokens`;
    const tokenizerData = JSON.parse(await readFile(tokenizerPath, "utf8")) as TokenizerData;
    const tok = BPETokenizer.fromData(tokenizerData);
    let expected = 0;
    for (let i = 0; i < paths.length; i++) {
      expected += encodeCorpus(tok, texts[i]).length;
    }
    const src = await diskTokenSource(tokensPath, tokenBytes(tok.vocabSize));
    ok(
      src.length === expected,
      `token stream should contain every part: ${src.length} vs ${expected}`,
    );
    src.close();

    const before = await readFile(tokensPath);
    const beforeId = await readFile(`${tokensPath}.id`);
    await rm(paths[2]);
    const failed = await run(args);
    const failedText = failed.err || failed.out;
    ok(failed.code === 1, `a missing later part should be a usage error, got ${failed.code}`);
    ok(
      failedText.includes(`cannot read corpus ${paths[2]}`),
      `the missing part should be named, got ${failedText}`,
    );
    ok(
      (await readFile(tokensPath)).equals(before),
      "a failed rebuild must preserve the old tokens",
    );
    ok(
      (await readFile(`${tokensPath}.id`)).equals(beforeId),
      "a failed rebuild must preserve the old tokenizer stamp",
    );
  }
  if (ran) console.log("pretrain-raw-parts: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
}
