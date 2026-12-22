// Three behaviours agents.md documents, run through the CLI the way a user runs them:
//
// - `chat-corpus` refuses a tokenizer that does not encode ChatML atomically (invariant 1),
//   so a fine-tune corpus is never built on a vocab the template cannot render into.
// - `pretrain` refuses a --seq-len over --max-seq (invariant 7) as a usage error, before it
//   asks for the GPU: a flag mistake must not read as "no GPU adapter" or exit 2.
// - `eval-loss` refuses a bad --holdout and a holdout region too small for one window, and
//   scores a tiny checkpoint end to end.
//
// The refusals need no GPU. The eval-loss score does: without an adapter it prints SKIP, and
// GGUF_TRAINER_REQUIRE_GPU=1 makes that a FAIL.
//
// Run:  bun --no-install tests/cli-refusals.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { CHATML_SPECIALS, CURRICULUM_SPECIALS } from "../src/data/chat.ts";
import { stampTokenFile, tokenBytes, writeTokenFile } from "../src/data/tokens.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function cli(...args: string[]) {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
}
const last = (s: string) => s.trim().split("\n").at(-1) ?? "";

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-refusals-"));
try {
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);

  console.log("=== chat-corpus refuses a tokenizer without ChatML ===");
  const chats = path.join(dir, "chats.jsonl");
  fs.writeFileSync(
    chats,
    JSON.stringify({
      messages: [{ role: "user", content: "hi" }, { role: "assistant", content: "hello" }],
    }) + "\n",
  );
  const writeTokenizer = (name: string, specials?: string[]) => {
    const tok = new BPETokenizer();
    tok.train(text, 300, specials);
    const p = path.join(dir, name);
    fs.writeFileSync(p, JSON.stringify(tok.export()));
    return { path: p, tok };
  };
  const { path: plainTok, tok: plainBpe } = writeTokenizer("plain.tokenizer.json");
  const missing = CHATML_SPECIALS.filter((s) => plainBpe.encode(s).length !== 1);
  const plain = cli(
    "chat-corpus",
    "--data",
    chats,
    "--tokenizer",
    plainTok,
    "--out",
    path.join(dir, "plain-sft"),
  );
  check("exits 1 (usage)", plain.code === 1, `code ${plain.code}: ${last(plain.err)}`);
  check(
    "names every missing ChatML special and says it is not atomic",
    missing.length > 0 && plain.err.includes(`does not encode [${missing.join(", ")}] atomically`),
    last(plain.err),
  );
  check("writes no corpus", !fs.existsSync(path.join(dir, "plain-sft.tokens")));
  // The control: the same text and chats, with the specials, build a corpus. Without it the
  // refusal above could be any failure that happens to exit 1.
  const chatTok = writeTokenizer("chat.tokenizer.json", CURRICULUM_SPECIALS).path;
  const chat = cli(
    "chat-corpus",
    "--data",
    chats,
    "--tokenizer",
    chatTok,
    "--out",
    path.join(dir, "chat-sft"),
  );
  check(
    "a tokenizer with ChatML builds the corpus",
    chat.code === 0 && fs.existsSync(path.join(dir, "chat-sft.tokens")),
    `code ${chat.code}: ${last(chat.err)}`,
  );

  console.log("=== pretrain refuses --seq-len over --max-seq before the GPU ===");
  const corpus = path.join(dir, "corpus.txt");
  fs.writeFileSync(corpus, text);
  const pre = cli(
    "pretrain",
    "--data",
    corpus,
    "--out",
    path.join(dir, "seq.gguf"),
    "--steps",
    "1",
    "--hidden",
    "8",
    "--layers",
    "2",
    "--head-dim",
    "4",
    "--window",
    "4",
    "--seq-len",
    "64",
    "--max-seq",
    "32",
  );
  check("exits 1 (usage)", pre.code === 1, `code ${pre.code}: ${last(pre.err)}`);
  check(
    "says --seq-len exceeds --max-seq",
    /--seq-len 64 exceeds --max-seq 32/.test(pre.err),
    last(pre.err),
  );
  // `Device:` is the first line pretrain prints after it gets the adapter, so its absence is
  // what "before the GPU" means on a machine that has one.
  check(
    "refuses before it asks for the GPU",
    !pre.out.includes("Device:") && !pre.err.includes("no GPU adapter found"),
    pre.out.includes("Device:") ? "stdout has Device:" : last(pre.err),
  );
  check("writes no checkpoint", !fs.existsSync(path.join(dir, "seq.gguf")));

  console.log("=== eval-loss ===");
  const tok = new BPETokenizer();
  tok.train(text, 300);
  const cfg = gemma3.tinyConfig(tok.vocabSize);
  const model = path.join(dir, "tiny.gguf");
  fs.writeFileSync(
    model,
    gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32" })
      .build(),
  );
  const tokens = path.join(dir, "eval.tokens");
  const bytes = tokenBytes(tok.vocabSize);
  await writeTokenFile(tokens, tok.encode(text), bytes);
  await stampTokenFile(tokens, tok.export(), tok.vocabSize, bytes);
  const evalLoss = (...extra: string[]) =>
    cli(
      "eval-loss",
      "--model",
      model,
      "--data",
      tokens,
      "--windows",
      "4",
      "--seq-len",
      "8",
      ...extra,
    );

  for (const bad of ["0", "1.5"]) {
    const r = evalLoss("--holdout", bad);
    check(
      `--holdout ${bad}: exits 1 with the range`,
      r.code === 1 && r.err.includes(`--holdout must be in (0, 1], got ${bad}`),
      `code ${r.code}: ${last(r.err)}`,
    );
  }
  // 1e-6 of a few hundred tokens is zero of them: no room for one 8-token window plus its target.
  const small = evalLoss("--holdout", "0.000001");
  check(
    "a holdout region too small for one window: exits 1 and says so",
    small.code === 1 && small.err.includes("holdout region too small: need > 9 tokens"),
    `code ${small.code}: ${last(small.err)}`,
  );

  const ok = evalLoss("--holdout", "1");
  if (/no GPU adapter found/.test(ok.err)) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("  SKIP eval-loss score: no GPU adapter found");
  } else {
    const line = ok.out.split("\n").find((l) => l.startsWith("val loss "));
    const m = line?.match(
      /^val loss (\d+\.\d{4}) {2}ppl (\d+\.\d{2}) {2}\(4 x 8 tok, held-out file, seed \d+\) {2}tiny\.gguf$/,
    );
    check("scores a tiny checkpoint: exits 0", ok.code === 0, `code ${ok.code}: ${last(ok.err)}`);
    check("prints one parseable result line", m !== null && m !== undefined, line ?? last(ok.out));
    if (m) {
      const loss = Number(m[1]);
      // A random-weight model scores near ln(vocab): a NaN, a zero or a huge number is a bug.
      check(
        "the loss is finite and near ln(vocab) for random weights",
        loss > 0 && Math.abs(loss - Math.log(tok.vocabSize)) < 2,
        `loss ${loss}, ln(vocab) ${Math.log(tok.vocabSize).toFixed(4)}`,
      );
      check(
        "ppl is exp(loss)",
        Math.abs(Number(m[2]) - Math.exp(loss)) / Math.exp(loss) < 0.01,
        `ppl ${m[2]}`,
      );
    }
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} CLI refusal checks failed`);
console.log("cli-refusals: all checks passed");
