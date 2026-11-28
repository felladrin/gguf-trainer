// No command reads or writes a checkpoint or a sidecar as one buffer.
//
// Bun's typed arrays stop at exactly 2^32 bytes: `new Uint8Array(2 ** 32)`
// works and one byte more throws. An f32 GGUF passes that at ~1.07B parameters
// and a 293M qwen3's optimizer sidecar is already 4495 MB, so a whole-file read
// or an in-memory build of either works in every test here and fails on the
// first big model. The streaming forms are readGGUFFile, loadModelFromGGUFFile,
// writeGGUFFile, readOptStateFile and writeOptStateFile; this keeps the
// whole-buffer forms out of src/commands.
//
// The allowlist is for readFileBytes alone, and only for small non-model files.
// The in-memory GGUF and optstate forms have no allowlist: no command needs
// them for a model, and tests are where they belong.
//
// A command that only prints what a file is (HEADER_ONLY) must not read its
// weights at all: readGGUFFileHeader is enough, and the full read of a big
// checkpoint is the cost (446 MB peak for a 380 MB file, measured).
//
// Run:  bun tests/stream-guard.ts
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

const READ_ALLOWED: Record<string, string> = {
  "chat-corpus.ts": "reads a local dataset shard, not a model file",
};

const HEADER_ONLY: Record<string, string> = {
  "inspect.ts":
    "prints metadata and tensor shapes; the desktop app runs it on every model page view",
};

const FORBIDDEN: [RegExp, string][] = [
  [/\bserializeOptState\(/, "use writeOptStateFile"],
  [/\bdeserializeOptState\(/, "use readOptStateFile"],
  [/\breadGGUF\(/, "use readGGUFFile or readGGUFFileHeader"],
  [/\bloadModelFromGGUF\(/, "use loadModelFromGGUFFile"],
  [/\.build\(\)/, "stream the writer with writeGGUFFile"],
  [/\.toBytes\(\)/, "stream the writer with writeGGUFFile"],
];
const WHY = "GGUF and optstate must stream (Bun's 4 GiB typed-array ceiling)";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const commands = path.join(root, "src/commands");
const problems: string[] = [];

function scan(file: string, source: string) {
  source.split("\n").forEach((line, i) => {
    const at = `src/commands/${file}:${i + 1}`;
    if (/\breadFileBytes\(/.test(line) && !(file in READ_ALLOWED)) {
      problems.push(
        `${at} calls readFileBytes. ${WHY}; add to the allowlist only for small non-model files`,
      );
    }
    for (const [re, fix] of FORBIDDEN) {
      if (re.test(line)) problems.push(`${at} matches ${re}: ${WHY}; ${fix}`);
    }
    if (file in HEADER_ONLY && /\b(readGGUFFile|loadModelFromGGUFFile)\(/.test(line)) {
      problems.push(
        `${at} reads the tensor data, but it ${HEADER_ONLY[file]}: use readGGUFFileHeader`,
      );
    }
  });
}

// Control first: a guard whose patterns match nothing passes every tree.
for (
  const line of [
    "const b = await readFileBytes(p);",
    "opt.importState(deserializeOptState(x));",
    "const w = arch.exportGGUF(m, t, c, o).build();",
    "HEADER_ONLY:const g = await readGGUFFile(path);",
  ]
) {
  const before = problems.length;
  const [file, text] = line.startsWith("HEADER_ONLY:")
    ? [Object.keys(HEADER_ONLY)[0], line.slice("HEADER_ONLY:".length)]
    : ["control.ts", line];
  scan(file, text);
  if (problems.length === before) throw new Error(`the guard does not catch: ${line}`);
}
problems.length = 0;

for (const file of fs.readdirSync(commands).filter((f) => f.endsWith(".ts")).sort()) {
  scan(file, fs.readFileSync(path.join(commands, file), "utf8"));
}
for (const file of [...Object.keys(READ_ALLOWED), ...Object.keys(HEADER_ONLY)]) {
  if (!fs.existsSync(path.join(commands, file))) {
    problems.push(`an allowlist names src/commands/${file}, which is not on disk`);
  }
}

if (problems.length) throw new Error(`\n  ${problems.join("\n  ")}`);
console.log("stream-guard: no command holds a model file or a sidecar in one buffer ✓");
