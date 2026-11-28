// `inspect --json` against `inspect`'s own text, and `export --copy-optstate`.
//
// The desktop app's model page reads `inspect --json` and never the prose, so
// the two must say the same thing: the resume flags above all, which the app
// passes to `pretrain --resume` without letting anyone edit them. Both are
// spawned the way the app spawns them, as CLI children.
//
// Run:  bun tests/inspect-export.ts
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

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-inspect-"));
try {
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const write = (name: string, specials?: string[]) => {
    const tok = new BPETokenizer();
    tok.train(text, 300, specials);
    const cfg = gemma3.tinyConfig(tok.vocabSize);
    const p = path.join(dir, name);
    fs.writeFileSync(
      p,
      gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32" })
        .build(),
    );
    return p;
  };
  const plain = write("plain.gguf");
  const chat = write("chat.gguf", CURRICULUM_SPECIALS);

  console.log("=== inspect --json against the text ===");
  for (const [label, p, wantChatml] of [["plain", plain, false], ["chatml", chat, true]] as const) {
    const t = cli("inspect", "--model", p);
    const j = cli("inspect", "--model", p, "--json");
    check(
      `${label}: both forms exit 0`,
      t.code === 0 && j.code === 0,
      `${t.code}/${j.code} ${t.err}${j.err}`,
    );
    const json = JSON.parse(j.out);
    const resumeLine = t.out.match(/Resume with:\n {2}(.+)/)?.[1];
    check(
      `${label}: resume is the text's "Resume with:" line`,
      !!resumeLine && json.resume === resumeLine,
      json.resume,
    );
    check(
      `${label}: summary is the text's architecture line`,
      t.out.includes(`\n${json.summary}\n`),
      json.summary,
    );
    check(
      `${label}: parameter count matches the text (to 0.1M)`,
      t.out.includes(`${(json.parameterCount / 1e6).toFixed(1)}M parameters`),
    );
    check(
      `${label}: architecture, context and vocab match the metadata`,
      json.architecture === "gemma3" &&
        json.contextLength === json.metadata["gemma3.context_length"] &&
        json.metadata["tokenizer.ggml.tokens"] === `[${json.vocabSize} entries, omitted]`,
    );
    check(`${label}: chatml is ${wantChatml}`, json.chatml === wantChatml);
  }

  console.log("\n=== export --copy-optstate ===");
  const out = path.join(dir, "release");
  fs.mkdirSync(out);
  const optBytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 7) & 0xff);
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "Rel",
      "--quants",
      "f32",
      "--out-dir",
      out,
      "--copy-optstate",
    );
    check(
      "a missing sidecar is a usage error with a plain message",
      r.code === 1 && r.err.includes("there is no optimizer state at") &&
        !fs.existsSync(path.join(out, "Rel.F32.gguf")),
      r.err.trim(),
    );
  }
  fs.writeFileSync(`${plain}.optstate`, optBytes);
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "Rel",
      "--quants",
      "q8_0",
      "--out-dir",
      out,
      "--copy-optstate",
    );
    check(
      "without f32 in --quants it is a usage error, before any export",
      r.code === 1 && r.err.includes("needs f32 in --quants") &&
        !fs.existsSync(path.join(out, "Rel.Q8_0.gguf")),
      r.err.trim(),
    );
  }
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "Rel",
      "--quants",
      "f32,q8_0",
      "--out-dir",
      out,
      "--copy-optstate",
    );
    const target = path.join(out, "Rel.F32.gguf.optstate");
    check(
      "with the sidecar and f32, it is copied byte for byte beside the F32 file",
      r.code === 0 && fs.existsSync(target) &&
        Buffer.compare(fs.readFileSync(target), Buffer.from(optBytes)) === 0,
      r.err.trim(),
    );
    check("and the copy leaves no temp file behind", !fs.existsSync(`${target}.tmp`));
    check("and says what it did", r.out.includes("optimizer state copied from"));
  }
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "NoCopy",
      "--quants",
      "f32",
      "--out-dir",
      out,
    );
    check(
      "without the flag, nothing is copied",
      r.code === 0 && !fs.existsSync(path.join(out, "NoCopy.F32.gguf.optstate")),
    );
  }
  {
    // Rel.F32.gguf.optstate is still there from the --copy-optstate export above.
    const r = cli("export", "--model", chat, "--name", "Rel", "--quants", "f32", "--out-dir", out);
    check(
      "re-exporting the F32 without the flag removes the sidecar an earlier export left",
      r.code === 0 && !fs.existsSync(path.join(out, "Rel.F32.gguf.optstate")),
      r.err.trim(),
    );
    check("and says so", r.out.includes("Removed Rel.F32.gguf.optstate"), r.out.trim());
  }
  {
    // A downloaded release, re-exported in place for its quants: the default
    // --quants include f32 and --out-dir defaults to the input's folder, so the
    // F32 output IS the input, and its sidecar belongs to it.
    const base = path.join(dir, "base");
    fs.mkdirSync(base);
    const model = path.join(base, "X.F32.gguf");
    fs.copyFileSync(plain, model);
    fs.writeFileSync(`${model}.optstate`, optBytes);
    const r = cli("export", "--model", model, "--name", "X");
    check(
      "re-exporting a release in place keeps its own sidecar, byte for byte",
      r.code === 0 && fs.existsSync(`${model}.optstate`) &&
        Buffer.compare(fs.readFileSync(`${model}.optstate`), Buffer.from(optBytes)) === 0,
      r.err.trim() || r.out.trim().split("\n").at(-1),
    );
    check(
      "and does not call it stale",
      !/Removed|stale/.test(r.out),
      r.out.trim().split("\n").at(-1),
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== inspect and export checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} inspect/export failures`);
