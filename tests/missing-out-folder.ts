// A command whose output folder does not exist refuses before it writes or
// reads anything big, with the usage error pretrain and grpo give: exit 1,
// naming the folder. Before, tokenize, chat-corpus and export crashed with a
// raw ENOENT from their first write (exit 2), and inspect --dump-tokenizer and
// --card crashed the same way before they printed anything.
//
// Run: bun --no-install tests/missing-out-folder.ts

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { CURRICULUM_SPECIALS } from "../src/data/chat.ts";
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

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-out-folder-"));
try {
  const tok = new BPETokenizer();
  tok.train("hello world, how are you today?\n".repeat(100), 300, [
    "<|endoftext|>",
    ...CURRICULUM_SPECIALS,
  ]);
  const tokenizer = path.join(dir, "base.tokenizer.json");
  fs.writeFileSync(tokenizer, JSON.stringify(tok.export()));
  const text = path.join(dir, "c.txt");
  fs.writeFileSync(text, "hello world\n<|endoftext|>\nhow are you\n".repeat(20));
  const chats = path.join(dir, "chats.jsonl");
  fs.writeFileSync(
    chats,
    JSON.stringify({
      messages: [{ role: "user", content: "hello" }, { role: "assistant", content: "hello world" }],
    }) + "\n",
  );
  const cfg = gemma3.tinyConfig(tok.vocabSize);
  const model = path.join(dir, "m.gguf");
  fs.writeFileSync(
    model,
    gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32" })
      .build(),
  );

  const cases: [string, string, string[]][] = [
    ["tokenize", "--out", ["tokenize", "--text", text, "--tokenizer", tokenizer, "--out"]],
    ["chat-corpus", "--out", ["chat-corpus", "--data", chats, "--tokenizer", tokenizer, "--out"]],
  ];
  for (const [name, flag, args] of cases) {
    const missing = path.join(dir, `no-${name}`);
    const r = cli(...args, path.join(missing, "o"));
    check(
      `${name}: an ${flag} in a missing folder is a usage error naming the folder`,
      r.code === 1 && r.err.includes(`the folder of ${flag} does not exist: ${missing}`),
      `exit ${r.code}: ${r.err.trim()}`,
    );
    check(`${name}: the refusal makes no folder`, !fs.existsSync(missing));
  }

  const missing = path.join(dir, "no-export");
  const r = cli("export", "--model", model, "--name", "M", "--quants", "f32", "--out-dir", missing);
  check(
    "export: a missing --out-dir is a usage error naming the folder",
    r.code === 1 && r.err.includes(`the folder of --out-dir does not exist: ${missing}`),
    `exit ${r.code}: ${r.err.trim()}`,
  );
  check("export: the refusal makes no folder", !fs.existsSync(missing));

  for (const flag of ["--dump-tokenizer", "--card"]) {
    const noFolder = path.join(dir, `no-inspect${flag}`);
    const r = cli("inspect", "--model", model, flag, path.join(noFolder, "o"));
    check(
      `inspect: a ${flag} in a missing folder is a usage error naming the folder`,
      r.code === 1 && r.err.includes(`the folder of ${flag} does not exist: ${noFolder}`),
      `exit ${r.code}: ${r.err.trim()}`,
    );
    check(`inspect ${flag}: the refusal comes before any output`, r.out === "", r.out.slice(0, 80));
    check(`inspect ${flag}: the refusal makes no folder`, !fs.existsSync(noFolder));
  }

  // Without --out-dir the folder is the model's own: a missing one means the
  // --model path is wrong, so the message must be about --model.
  const gone = path.join(dir, "gone", "m.gguf");
  const noOutDir = cli("export", "--model", gone, "--name", "M", "--quants", "f32");
  check(
    "export: with no --out-dir, a --model in a missing folder blames --model",
    noOutDir.code === 1 && noOutDir.err.includes(`cannot read ${gone}`) &&
      !noOutDir.err.includes("--out-dir"),
    `exit ${noOutDir.code}: ${noOutDir.err.trim()}`,
  );
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "=== missing out folder checks passed ===" : `=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} missing out folder failures`);
