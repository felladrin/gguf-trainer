// `tokenize` must reuse an explicit base tokenizer (or one already beside the
// output prefix) and must refuse to train a fresh vocab when neither exists.
// Run: bun --no-install tests/tokenize-tokenizer.ts

import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { checkTokenFileId, diskTokenSource, tokenBytes } from "../src/data/tokens.ts";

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

const dir = await mkdtemp(join(tmpdir(), "gguf-tokenize-"));
try {
  const textPath = join(dir, "corpus.txt");
  await writeFile(textPath, "hello world\nthis is a tiny corpus\n".repeat(40));

  // A base tokenizer, as a downloaded model would provide.
  const base = new BPETokenizer();
  base.train("hello world this is a tiny corpus", 300);
  const basePath = join(dir, "base.tokenizer.json");
  await writeFile(basePath, JSON.stringify(base.export()));

  // 1. Missing tokenizer source: abort before training a vocab, naming the fix.
  const missing = await run(["tokenize", "--text", textPath, "--out", join(dir, "nope")]);
  ok(missing.code === 1, `missing tokenizer should exit 1, got ${missing.code}`);
  ok(
    missing.err.toLowerCase().includes("tokenizer") &&
      (missing.err.includes("--tokenizer") || missing.err.includes("tokenizer.json")),
    `missing-tokenizer error should name the fix: ${missing.err}`,
  );
  // No output files should be written (the refusal happens before encoding).
  let wroteTokens = true;
  try {
    await readFile(join(dir, "nope.tokens"));
  } catch {
    wroteTokens = false;
  }
  ok(!wroteTokens, "missing tokenizer must abort before writing a token file");

  // 2. Explicit --tokenizer is accepted and the written stamp records it.
  const outPrefix = join(dir, "out");
  const okRun = await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    outPrefix,
    "--tokenizer",
    basePath,
  ]);
  ok(okRun.code === 0, `tokenize with --tokenizer should succeed: ${okRun.err || okRun.out}`);
  const src = await diskTokenSource(`${outPrefix}.tokens`, tokenBytes(base.vocabSize));
  src.close();
  const verdict = await checkTokenFileId(
    `${outPrefix}.tokens`,
    base.export(),
    base.vocabSize,
    tokenBytes(base.vocabSize),
  );
  ok(verdict.status === "ok", `stamp should record the base tokenizer: ${JSON.stringify(verdict)}`);

  // 3. A tokenizer.json already beside the output prefix is accepted (no --tokenizer flag).
  const outPrefix2 = join(dir, "out2");
  await writeFile(`${outPrefix2}.tokenizer.json`, JSON.stringify(base.export()));
  const siblingRun = await run(["tokenize", "--text", textPath, "--out", outPrefix2]);
  ok(
    siblingRun.code === 0,
    `tokenize with sibling tokenizer should succeed: ${siblingRun.err || siblingRun.out}`,
  );
  const verdict2 = await checkTokenFileId(
    `${outPrefix2}.tokens`,
    base.export(),
    base.vocabSize,
    tokenBytes(base.vocabSize),
  );
  ok(verdict2.status === "ok", `sibling-tokenizer stamp should match: ${JSON.stringify(verdict2)}`);

  // 4. A mismatching tokenizer is caught by the stamp check (the existing guard).
  const other = new BPETokenizer();
  other.train("completely different words and symbols zzz qqq", 300);
  const mismatch = await checkTokenFileId(
    `${outPrefix}.tokens`,
    other.export(),
    other.vocabSize,
    tokenBytes(other.vocabSize),
  );
  ok(mismatch.status === "mismatch", "a different tokenizer must be caught by the stamp check");

  console.log("tokenize-tokenizer: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
}
