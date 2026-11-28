// GGUF files stream to and from disk, byte-identical to the in-memory forms.
//
// Under Bun a typed array stops at exactly 2^32 bytes, so a checkpoint past it
// cannot be one buffer: writeGGUFFile writes it piece by piece and readGGUFFile
// reads each tensor on its own. Neither may change a byte. Published
// checkpoints have to keep loading, and export compares tensor bytes, padding
// included.
//
// The PINS are SHA-256 prefixes of what build() wrote BEFORE the streaming
// writer existed, computed from that commit's source. They are what makes
// "byte-identical" mean identical to the old format and not merely to build(),
// which now shares its header code with the streaming path. If one moves, the
// on-disk format moved.
//
// Run:  bun tests/gguf-stream.ts
import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  type GGUFFile,
  GGUFWriter,
  readGGUF,
  readGGUFFile,
  readGGUFFileHeader,
  writeGGUFFile,
} from "../src/gguf/gguf.ts";
import { serialize } from "../src/gguf/quantize.ts";
import { loadModelFromGGUF, loadModelFromGGUFFile } from "../src/export/load-gguf.ts";
import { ARCHITECTURES } from "../src/model/registry.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { writeFilePieces } from "../src/io.ts";
import type { QuantName } from "../src/gguf/quantize.ts";

const PINS: Record<string, string> = {
  "gemma3/f32": "cae2eebf61dfcf26",
  "gemma3/f16": "75bc8455666b4670",
  "gemma3/q8_0": "a043ea288459e699",
  "gemma3/q4_0": "9a8f54c0808b510b",
  "llama/f32": "96b28fba24237976",
  "llama/f16": "081cf8e9848cb632",
  "llama/q8_0": "ce647acf963b7a2d",
  "llama/q4_0": "26eb745a474114fe",
  "qwen3/f32": "ecbfd583e4c75e96",
  "qwen3/f16": "25d5d38c08f01219",
  "qwen3/q8_0": "e06cbd452fc2e919",
  "qwen3/q4_0": "4d229ab59f01a941",
  raw: "65729ce84c5685df",
};

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const sha = (b: Uint8Array) => createHash("sha256").update(b).digest("hex").slice(0, 16);
const sameBytes = (a: Uint8Array, b: Uint8Array) =>
  a.length === b.length && Buffer.compare(Buffer.from(a), Buffer.from(b)) === 0;

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-stream-"));
let seq = 0;
const tmp = () => path.join(dir, `${seq++}.gguf`);

/** readGGUF and readGGUFFile agree on everything a caller can see. */
function sameFile(a: GGUFFile, b: GGUFFile): string {
  if (a.version !== b.version || a.alignment !== b.alignment) return "version or alignment";
  if (JSON.stringify([...a.metadata]) !== JSON.stringify([...b.metadata])) return "metadata";
  if (a.tensors.length !== b.tensors.length) return "tensor count";
  for (let i = 0; i < a.tensors.length; i++) {
    const x = a.tensors[i], y = b.tensors[i];
    if (x.name !== y.name || x.type !== y.type || x.offset !== y.offset) return `tensor ${x.name}`;
    if (JSON.stringify(x.dims) !== JSON.stringify(y.dims)) return `${x.name} dims`;
    if (!sameBytes(x.data, y.data)) return `${x.name} data`;
  }
  return "";
}

try {
  console.log("=== GGUF streaming ===\n");
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(40) +
    "hello world, this is a tiny corpus for a tiny model. ".repeat(40);
  const tok = new BPETokenizer();
  tok.train(text, 300);

  for (const arch of ARCHITECTURES) {
    const cfg = arch.tinyConfig(tok.vocabSize);
    const model = arch.build(cfg, mulberry32(7));
    for (const quant of ["f32", "f16", "q8_0", "q4_0"] as QuantName[]) {
      const key = `${arch.name}/${quant}`;
      const w = arch.exportGGUF(model, tok.export(), cfg, {
        quant,
        name: "pin",
        chatTemplate: "{{ m }}",
      });
      const built = w.build();
      const p = tmp();
      const n = await writeGGUFFile(p, w);
      const onDisk = new Uint8Array(fs.readFileSync(p));
      check(
        `${key}: build(), plan().toBytes() and the streamed file all match the pin`,
        sha(built) === PINS[key] && sameBytes(w.plan().toBytes(), built) &&
          sameBytes(onDisk, built) && n === built.length,
        `${sha(built)} / ${sha(onDisk)}, ${n} of ${built.length} bytes`,
      );
      const diff = sameFile(readGGUF(built), await readGGUFFile(p));
      check(`${key}: readGGUF(bytes) and readGGUFFile(path) agree`, diff === "", diff);
      const mem = loadModelFromGGUF(built);
      const file = await loadModelFromGGUFFile(p);
      const pa = mem.model.params(), pb = file.model.params();
      const sameParams = pa.length === pb.length &&
        pa.every((t, i) =>
          sameBytes(new Uint8Array(t.data.buffer), new Uint8Array(pb[i].data.buffer))
        );
      check(
        `${key}: loadModelFromGGUF and loadModelFromGGUFFile give the same model`,
        sameParams && mem.arch === file.arch &&
          JSON.stringify(mem.cfg) === JSON.stringify(file.cfg) &&
          JSON.stringify(mem.tokenizer.export()) === JSON.stringify(file.tokenizer.export()),
      );
      fs.rmSync(p);
    }
  }

  // Block quants at a width they apply to (tinyConfig's are too narrow, so its
  // matrices fall back to f16), and tensors that end off the alignment.
  {
    const rng = mulberry32(3);
    const w = new GGUFWriter().meta_string("general.architecture", "raw")
      .meta_arr_i32("a", [1, -2, 3]);
    for (
      const [name, n, q] of [
        ["a", 64 * 3, "q8_0"],
        ["b", 64 * 5, "q4_0"],
        ["c", 7, "f32"],
        ["d", 33, "f16"],
      ] as const
    ) {
      const d = new Float32Array(n);
      for (let i = 0; i < n; i++) d[i] = rng() * 2 - 1;
      w.addTensor(name, n % 32 === 0 ? [32, n / 32] : [n], serialize(d, q));
    }
    const built = w.build();
    const p = tmp();
    await writeGGUFFile(p, w);
    check(
      "raw writer: block quants and unaligned tensors match the pin, in memory and on disk",
      sha(built) === PINS.raw && sameBytes(new Uint8Array(fs.readFileSync(p)), built),
      sha(built),
    );
    const diff = sameFile(readGGUF(built), await readGGUFFile(p));
    check("raw writer: both readers agree, padding included", diff === "", diff);
  }

  // A header bigger than the first read window. A 150k-entry vocab is several MB
  // of metadata, so the reader has to grow its window rather than assume one.
  {
    const w = new GGUFWriter().meta_string("general.architecture", "raw")
      .meta_string("big", "x".repeat(3 << 20))
      .meta_arr_str("tokens", Array.from({ length: 20000 }, (_, i) => `token-${i}`));
    w.addTensor("t", [5], serialize(Float32Array.of(1, 2, 3, 4, 5), "f32"));
    w.addTensor("u", [5], serialize(Float32Array.of(6, 7, 8, 9, 10), "f32"));
    const built = w.build();
    const p = tmp();
    fs.writeFileSync(p, built);
    const head = await readGGUFFileHeader(p);
    check(
      "a 3 MiB header is read through a growing window",
      head.dataStart > 3 << 20 && sameFile(readGGUF(built), await readGGUFFile(p)) === "",
      `data starts at ${head.dataStart}`,
    );

    // Truncated files fail with a reason instead of looping or returning less.
    const cut = tmp();
    fs.writeFileSync(cut, built.subarray(0, 2 << 20));
    let headerErr = "";
    await readGGUFFile(cut).catch((e) => headerErr = (e as Error).message);
    check(
      "a file cut inside its header is refused",
      headerErr.includes("runs past the end"),
      headerErr,
    );
    // Inside the FIRST of the two tensors: the last one runs to the end of the
    // file by definition, as in readGGUF, so a cut there shortens it rather than
    // failing here; loading it then fails in dequantize's size check.
    fs.writeFileSync(cut, built.subarray(0, head.dataStart + 10));
    let dataErr = "";
    await readGGUFFile(cut).catch((e) => dataErr = (e as Error).message);
    check("a file cut inside a tensor is refused", dataErr.includes("short read"), dataErr);
  }

  // Crafted headers: little-endian GGUF v3 fields, written by hand so each one
  // can break exactly one rule.
  const le = (bits: 32 | 64, n: number) => {
    const b = new Uint8Array(bits / 8);
    const dv = new DataView(b.buffer);
    if (bits === 32) dv.setUint32(0, n, true);
    else dv.setBigUint64(0, BigInt(n), true);
    return b;
  };
  const str = (t: string) => {
    const b = new TextEncoder().encode(t);
    return [le(64, b.length), b];
  };
  const bytes = (parts: Uint8Array[]) => {
    const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
    let o = 0;
    for (const p of parts) out.set(p, (o += p.length) - p.length);
    return out;
  };
  {
    // A metadata string that claims 1 GiB, in a 300 MiB file: the header can
    // never fit, and the window must stop growing at its cap rather than
    // follow the file (or, past 4 GiB, fail to allocate).
    const p = tmp();
    fs.writeFileSync(
      p,
      bytes([
        le(32, 0x46554747),
        le(32, 3),
        le(64, 0),
        le(64, 1),
        ...str("general.name"),
        le(32, 8),
        le(64, 1 << 30),
      ]),
    );
    fs.truncateSync(p, 300 << 20);
    let err = "";
    await readGGUFFileHeader(p).catch((e) => (err = (e as Error).message));
    check(
      "a header past 256 MiB is refused by name",
      err.includes("larger than 256 MiB or truncated"),
      err,
    );
  }
  {
    // Two F32 tensors of 4 elements, the second placed BEFORE the first.
    const info = (
      name: string,
      offset: number,
    ) => [...str(name), le(32, 1), le(64, 4), le(32, 0), le(64, offset)];
    const head = bytes([
      le(32, 0x46554747),
      le(32, 3),
      le(64, 2),
      le(64, 0),
      ...info("a", 32),
      ...info("b", 0),
    ]);
    const buf = bytes([head, new Uint8Array(32 - (head.length % 32)), new Uint8Array(64)]);
    const p = tmp();
    fs.writeFileSync(p, buf);
    let memErr: Error | undefined, fileErr: Error | undefined;
    try {
      readGGUF(buf);
    } catch (e) {
      memErr = e as Error;
    }
    await readGGUFFile(p).catch((e) => (fileErr = e as Error));
    check(
      "descending tensor offsets are refused in memory, by name",
      memErr?.name === "GGUFOffsetError" && /ascend/.test(memErr.message),
      memErr ? `${memErr.name}: ${memErr.message}` : "accepted",
    );
    check(
      "and from disk, the same way",
      fileErr?.name === "GGUFOffsetError" && fileErr.message === memErr?.message,
      fileErr ? `${fileErr.name}: ${fileErr.message}` : "accepted",
    );
  }

  // Pieces cross span boundaries and each other without losing their place.
  {
    const pieces = [Uint8Array.of(1, 2, 3), new Uint8Array(0), Uint8Array.of(4, 5, 6, 7, 8, 9, 10)];
    const p = tmp();
    const n = await writeFilePieces(p, pieces, 4);
    check(
      "writeFilePieces writes the pieces back to back, across spans",
      n === 10 &&
        sameBytes(new Uint8Array(fs.readFileSync(p)), Uint8Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)),
      `${n} bytes`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== GGUF streaming checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} GGUF streaming failures`);
