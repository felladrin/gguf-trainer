// Commands that need no GPU never load the WebGPU runtime.
//
// dawn.node is a native addon, loaded by src/cli/gpu.ts on the first
// requestAdapter rather than at import. So a machine where it cannot load (an
// unsupported platform, a broken install) can still read a checkpoint, build a
// vocab and print the CLI's schema. This runs those commands in-process,
// through the same `main` cli.ts runs, and asserts the load was never attempted.
//
// The control at the end asks for an adapter once and expects the counter to
// move, so a counter that never counts cannot pass this file.
//
// Run:  bun tests/gpu-lazy-load.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { gpuRuntimeLoadAttempts, gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import { main } from "../cli.ts";
import { gemma3 } from "../src/arch/gemma3.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

/** Run one CLI invocation in-process and return what it printed to stdout. */
async function run(argv: string[]): Promise<string> {
  const lines: string[] = [];
  const log = console.log;
  console.log = (...a: unknown[]) => lines.push(a.join(" "));
  try {
    await main(argv);
  } finally {
    console.log = log;
  }
  return lines.join("\n");
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-lazy-"));
try {
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const textPath = path.join(dir, "corpus.txt");
  fs.writeFileSync(textPath, text);
  const tok = new BPETokenizer();
  tok.train(text, 300);
  const cfg = gemma3.tinyConfig(tok.vocabSize);
  const modelPath = path.join(dir, "tiny.gguf");
  fs.writeFileSync(
    modelPath,
    gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32" })
      .build(),
  );

  const schema = await run(["help", "--json"]);
  let parsed = false;
  try {
    parsed = Array.isArray(JSON.parse(schema).commands);
  } catch {
    parsed = false;
  }
  check("help --json printed the schema", parsed, parsed ? "" : schema.slice(0, 120));
  check("archs listed gemma3", (await run(["archs"])).includes("gemma3"));
  check(
    "inspect read the checkpoint",
    (await run(["inspect", "--model", modelPath])).includes("general.architecture = gemma3"),
  );
  const tokPath = path.join(dir, "base.tokenizer.json");
  fs.writeFileSync(tokPath, JSON.stringify(tok.export()));
  await run([
    "tokenize",
    "--text",
    textPath,
    "--out",
    path.join(dir, "corpus"),
    "--tokenizer",
    tokPath,
  ]);
  check("tokenize wrote a token file", fs.existsSync(path.join(dir, "corpus.tokens")));

  check(
    "none of them loaded the WebGPU runtime",
    gpuRuntimeLoadAttempts() === 0 && gpuRuntimeLoadError() === null,
    `attempts ${gpuRuntimeLoadAttempts()}, error ${gpuRuntimeLoadError()?.message ?? "none"}`,
  );

  // Control. Whether the load succeeds is the GPU tests' question, not this
  // file's: only that the attempt is counted, and counted once.
  const gpu = (globalThis as { navigator?: { gpu?: { requestAdapter(): Promise<unknown> } } })
    .navigator?.gpu;
  await gpu?.requestAdapter();
  await gpu?.requestAdapter();
  check(
    "control: asking for an adapter loads it, once",
    gpuRuntimeLoadAttempts() === 1,
    `attempts ${gpuRuntimeLoadAttempts()}`,
  );
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== lazy-load checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} lazy-load failures`);
