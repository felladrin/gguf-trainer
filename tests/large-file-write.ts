// writeFileBytes must never hand a single write call more than WRITE_CHUNK_BYTES.
//
// `fs.writeFileSync(path, data)` writes without bound when `data` is longer than
// 2^31 bytes on Deno 2.9.1: a 2.39 GB GGUF export grew past 1 TB and filled the
// disk. An f32 checkpoint passes that boundary at ~537M parameters, so it is
// reachable from two rows of the readme's own base-model table.
//
// Two layers here, because the real check is expensive and the cheap one cannot
// see the actual defect:
//   - the span arithmetic, exhaustively and for free: this is where a future
//     edit is most likely to reintroduce an over-long call
//   - a real multi-chunk round trip through the file system, at a size small
//     enough to run everywhere. Note what this cannot reach: `writeSync` never
//     returns short for a regular file, so the partial-write drain is exercised
//     by no test here. The span tiling is what real I/O can check, and it is
//     also the part an edit is likely to break.
//   - the genuine large writes, only under GGUF_TRAINER_BIG_IO=1, because they
//     need ~10 GB of RAM and ~4.6 GB of disk and CI runners should not pay for
//     it: a 4.4 GB file with one 3 GiB piece, then an optimizer sidecar, an
//     f32 GGUF and a token file each past 2^32 bytes, Bun's typed-array
//     ceiling, round-tripped through the streaming reader and writer every
//     command uses
//
// A regression in the first of those does NOT surface as a clean assertion
// failure: the write runs away. So each runs in a child process under
// `ulimit -f`, which turns a runaway into a killed child and an ordinary FAIL
// line instead of a full disk. No `ulimit` needed from the caller.
//
// Run:  bun tests/large-file-write.ts
//       GGUF_TRAINER_BIG_IO=1 bun tests/large-file-write.ts

import process from "node:process";
import {
  chunkSpans,
  openReader,
  readFileBytes,
  WRITE_CHUNK_BYTES,
  writeFileBytes,
  writeFilePieces,
} from "../src/io.ts";
import { readOptStateFile, writeOptStateFile } from "../src/backend/muon-gpu.ts";
import { writeGGUFFile } from "../src/gguf/gguf.ts";
import { loadModelFromGGUFFile } from "../src/export/load-gguf.ts";
import { llama } from "../src/arch/llama.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { diskTokenSource, openTokenFile, tokenIdPath } from "../src/data/tokens.ts";

const fs = await import("node:fs");
const os = await import("node:os");
const { join } = await import("node:path");
// A private directory, not counter-named files in a shared /tmp: those collide
// between concurrent runs, and a prefix sweep would try to delete other users'
// leftovers and die on EPERM.
const tmpDir = fs.mkdtempSync(join(os.tmpdir(), "gguf-trainer-io-"));
let tmpSeq = 0;
const tmpPath = () => join(tmpDir, `${tmpSeq++}.bin`);
const envVar = (k: string): string | undefined => process.env[k];

let failures = 0;

function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

console.log("=== large-file write ===\n");

// 1. The spans tile the range exactly, in order, with nothing over the limit.
for (
  const [total, chunk] of [
    [0, 4],
    [1, 4],
    [4, 4],
    [5, 4],
    [12, 4],
    [13, 4],
    [WRITE_CHUNK_BYTES, WRITE_CHUNK_BYTES],
    [WRITE_CHUNK_BYTES + 1, WRITE_CHUNK_BYTES],
    [2 ** 31 + 1024, WRITE_CHUNK_BYTES],
    [2_390_146_560, WRITE_CHUNK_BYTES], // the Qwen3-0.6B f32 export that started this
  ] as [number, number][]
) {
  const spans = chunkSpans(total, chunk);
  let cursor = 0;
  let contiguous = true;
  let withinLimit = true;
  for (const { off, len } of spans) {
    if (off !== cursor) contiguous = false;
    if (len > chunk || len <= 0) withinLimit = false;
    cursor += len;
  }
  check(
    `spans(${total}, ${chunk}) tile exactly and stay under the limit`,
    contiguous && withinLimit && cursor === total,
    `${spans.length} spans, covered ${cursor}`,
  );
}

check(
  "the default chunk stays under the 2^31 boundary that breaks writeFileSync",
  WRITE_CHUNK_BYTES < 2 ** 31,
  `${WRITE_CHUNK_BYTES} < ${2 ** 31}`,
);
check(
  "chunkSpans rejects a non-positive chunk",
  (() => {
    try {
      chunkSpans(10, 0);
      return false;
    } catch {
      return true;
    }
  })(),
);

check(
  "chunkSpans rejects a fractional chunk",
  (() => {
    try {
      chunkSpans(10, 2.5);
      return false;
    } catch {
      return true;
    }
  })(),
);

// 2. A real round trip that crosses several chunk boundaries. Small enough to
//    run anywhere; the point is that the drain loop reassembles the file byte
//    for byte, including a ragged final span.
// The chunk argument must actually reach chunkSpans. Without this, an edit that
// drops it leaves every round trip below passing on a single span, which is the
// shape the bug had in the first place.
{
  const path = tmpPath();
  let threw = false;
  try {
    await writeFileBytes(path, new Uint8Array(8), 0);
  } catch {
    threw = true;
  } finally {
    fs.rmSync(path, { force: true });
  }
  check("writeFileBytes passes its chunk through to chunkSpans", threw);
}

// A 5000-byte write at the default 1 GiB chunk is ONE span, so it would never
// execute the loop, the `off + done` arithmetic or a ragged tail. Driving the
// chunk size down is what makes the real code path reachable in milliseconds.
for (
  const [n, chunk] of [[1, 1], [7, 4], [64, 64], [4096, 512], [5000, 512]] as [number, number][]
) {
  const data = new Uint8Array(n);
  for (let i = 0; i < n; i++) data[i] = (i * 31 + 7) & 0xff;
  const path = tmpPath();
  try {
    await writeFileBytes(path, data, chunk);
    const got = await readFileBytes(path);
    let same = got.length === n;
    for (let i = 0; same && i < n; i++) if (got[i] !== data[i]) same = false;
    check(
      `round trip byte-exact across ${Math.ceil(n / chunk)} span(s) (${n} bytes, chunk ${chunk})`,
      same,
      `${got.length} bytes back`,
    );
  } finally {
    fs.rmSync(path, { force: true });
  }
}

// The token-file writer flushes a fixed number of ids at a time, so a corpus is
// written as it arrives. A chunk of 3 makes every flush boundary reachable with a
// handful of ids; the bytes must be what a whole-buffer write made, in both widths.
for (const bpt of [2, 4] as const) {
  const path = tmpPath();
  const ids = [0, 1, 0xfff0, 7, 65535, 3, 9, 12, 70000, 0xfffffff0, 5].filter((x) =>
    bpt === 4 || x < 0x10000
  );
  try {
    fs.writeFileSync(tokenIdPath(path), "{}");
    const w = await openTokenFile(path, bpt, 3);
    const stampGone = !fs.existsSync(tokenIdPath(path));
    // Uneven pieces, including an empty one and one longer than the chunk.
    for (const piece of [ids.slice(0, 1), [], ids.slice(1, 5), ids.slice(5)]) w.write(piece);
    w.close();
    const want = new Uint8Array(ids.length * bpt);
    const dv = new DataView(want.buffer);
    ids.forEach((x, i) => bpt === 2 ? dv.setUint16(i * 2, x, true) : dv.setUint32(i * 4, x, true));
    const got = await readFileBytes(path);
    check(
      `token file, ${bpt} bytes per token, in uneven pieces across flushes, is byte-exact`,
      stampGone && w.tokens === ids.length && got.length === want.length &&
        got.every((b, i) => b === want[i]),
      `${w.tokens} tokens, ${got.length} bytes, stale stamp ${stampGone ? "dropped" : "KEPT"}`,
    );
  } finally {
    fs.rmSync(path, { force: true });
    fs.rmSync(tokenIdPath(path), { force: true });
  }
}

// 3. The defects themselves. Opt-in: several GB of RAM and disk, one big file
//    at a time.
//
// Each case runs inside its own child process under `ulimit -f`, because a
// regression in the first does not fail an assertion: the write runs away, and
// unbounded it fills the disk. The child dies on SIGXFSZ instead and the parent
// reports an ordinary FAIL. A child per case also hands its memory back before
// the next case starts. `--big-child <case>` is the child re-entering this file.
//
// Past 2^31 and 2^32, and above TinyLlama_v1.1's f32 tensors (1,100,048,384
// parameters = 4,400,193,536 bytes), which is the largest thing the readme's
// base-model table can ask this repo to write.
const BIG_BYTES = 4_401_000_000 + 4096;

/**
 * The write the 2^31 boundary broke, still above it in ONE buffer (3 GiB), and
 * the file past 2^32 in total. Not one 4.4 GB buffer, as this used to be: under
 * Bun that allocation itself throws, which is the ceiling cases 2 and 3 are about.
 */
async function bigWrite(): Promise<void> {
  const path = tmpPath();
  try {
    const first = new Uint8Array(3 * 2 ** 30);
    const rest = BIG_BYTES - first.length;
    first[0] = 1;
    first[rest - 1] = 2; // the last byte of the file, via the second piece
    const n = await writeFilePieces(path, [first, first.subarray(0, rest)]);
    const size = fs.statSync(path).size;
    check(
      `a ${(BIG_BYTES / 2 ** 30).toFixed(2)} GiB write, one piece of 3 GiB, produces exactly that`,
      size === BIG_BYTES && n === BIG_BYTES,
      `${size}`,
    );
    const r = await openReader(path);
    try {
      check(
        "and reads back with its edges intact",
        r.readAt(0, 1)[0] === 1 && r.readAt(BIG_BYTES - 1, 1)[0] === 2,
      );
    } finally {
      r.close();
    }
  } finally {
    fs.rmSync(path, { force: true });
  }
}

/** Spot-check positions: the start, the middle and the end of an array. */
const spots = (n: number) => [0, Math.floor(n / 2), n - 1];

/**
 * An optimizer sidecar past 2^32 bytes, written and read back. 1.1B floats,
 * which is what a 293M qwen3's 4495 MB sidecar is at the size of TinyLlama.
 */
async function bigOptState(): Promise<void> {
  const path = tmpPath();
  const lens = [[400_000_000, 300_000_000], [200_000_000], [200_000_000]];
  const value = (g: number, a: number, i: number) => g * 10 + a + i / 2 ** 31;
  try {
    let t0 = Date.now();
    const make = (g: number) =>
      lens[g].map((L, a) => {
        const x = new Float32Array(L).fill(g * 10 + a);
        for (const i of spots(L)) x[i] = value(g, a, i);
        return x;
      });
    const n = await writeOptStateFile(path, {
      muonMomentum: make(0),
      adamM: make(1),
      adamV: make(2),
      adamT: 4321,
      step: 8765,
    });
    const want = 4 * (3 + 3 + 4) + 4 * lens.flat().reduce((a, b) => a + b, 0);
    check(
      `a ${(n / 2 ** 30).toFixed(2)} GiB optimizer sidecar streams out`,
      n === want && fs.statSync(path).size === want && want > 2 ** 32,
      `${n} bytes in ${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );
    t0 = Date.now();
    const s = await readOptStateFile(path);
    const groups = [s.muonMomentum, s.adamM, s.adamV];
    let ok = s.adamT === 4321 && s.step === 8765;
    groups.forEach((g, gi) => {
      ok &&= g.length === lens[gi].length;
      g.forEach((x, a) => {
        ok &&= x.length === lens[gi][a];
        for (const i of spots(x.length)) ok &&= x[i] === Math.fround(value(gi, a, i));
        ok &&= x[1] === gi * 10 + a;
      });
    });
    check(
      "and reads back with its start, middle and end values",
      ok,
      `in ${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );
  } finally {
    fs.rmSync(path, { force: true });
  }
}

/**
 * A real checkpoint past 2^32 bytes through the path every command uses:
 * exportGGUF, writeGGUFFile, then loadModelFromGGUFFile. llama, 17 layers at
 * width 2048: about 1.14B parameters, a 4,566,071,616-byte f32 file (measured).
 */
async function bigGGUF(): Promise<void> {
  const path = tmpPath();
  const tok = new BPETokenizer();
  tok.train("the quick brown fox jumps over the lazy dog. ".repeat(50), 300);
  const cfg = {
    ...llama.tinyConfig(tok.vocabSize),
    hiddenSize: 2048,
    nLayers: 17,
    nHeads: 16,
    nKVHeads: 16,
    headDim: 128,
    ffnDim: 8192,
  };
  try {
    let t0 = Date.now();
    // Built and exported inside a function so neither the model nor the writer's
    // copy is still reachable while the file is read back: each is 4.6 GB.
    const expected = await (async () => {
      const model = llama.build(cfg, mulberry32(5));
      const params = model.params();
      const picks = [0, Math.floor(params.length / 2), params.length - 1].map((p) => ({
        p,
        values: spots(params[p].size).map((i) => [i, params[p].data[i]]),
      }));
      const n = await writeGGUFFile(
        path,
        llama.exportGGUF(model, tok.export(), cfg, { quant: "f32", name: "big" }),
      );
      return { picks, n, count: params.length };
    })();
    check(
      `a ${(expected.n / 2 ** 30).toFixed(2)} GiB f32 GGUF streams out`,
      expected.n > 2 ** 32 && fs.statSync(path).size === expected.n,
      `${expected.n} bytes, built and written in ${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );
    t0 = Date.now();
    const { model, cfg: loaded } = await loadModelFromGGUFFile(path);
    const params = model.params();
    let ok = params.length === expected.count && loaded.hiddenSize === 2048;
    for (const { p, values } of expected.picks) {
      for (const [i, v] of values) ok &&= params[p].data[i] === v;
    }
    check(
      "and loadModelFromGGUFFile reads back the same weights at the start, middle and end",
      ok,
      `in ${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );
  } finally {
    fs.rmSync(path, { force: true });
  }
}

/**
 * A token file past 2^32 bytes, through the writer chat-corpus, tokenize and
 * pretrain use, read back through diskTokenSource as training reads it. A u32
 * file of 2^30 + 2^24 ids: 4,362,076,160 bytes. The ids arrive in 16M pieces, as
 * a corpus does conversation by conversation, and no piece is ever all of them.
 */
async function bigTokens(): Promise<void> {
  const path = tmpPath();
  const total = 2 ** 30 + 2 ** 24;
  const piece = 2 ** 24;
  // Every id distinct within 2^32, so a shifted or repeated span cannot pass.
  const id = (i: number) => Math.imul(i, 2654435761) >>> 0;
  try {
    let t0 = Date.now();
    const w = await openTokenFile(path, 4);
    try {
      const buf = new Uint32Array(piece);
      for (let start = 0; start < total; start += piece) {
        const n = Math.min(piece, total - start);
        for (let k = 0; k < n; k++) buf[k] = id(start + k);
        w.write(n === piece ? buf : buf.subarray(0, n));
      }
    } finally {
      w.close();
    }
    const size = fs.statSync(path).size;
    check(
      `a ${(size / 2 ** 30).toFixed(2)} GiB u32 token file streams out`,
      w.tokens === total && size === total * 4 && size > 2 ** 32,
      `${size} bytes in ${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );
    t0 = Date.now();
    const src = await diskTokenSource(path, 4);
    let ok = src.length === total;
    const where: string[] = [];
    for (const at of [0, Math.floor(total / 2) - 3, 2 ** 30 - 2, total - 8]) {
      const got = src.window(at, 8);
      const same = got.every((x, k) => x === id(at + k));
      ok &&= same;
      where.push(`${at}${same ? "" : " WRONG"}`);
    }
    src.close();
    check(
      "and diskTokenSource reads its start, middle, the 2^32-byte boundary and its end",
      ok,
      `${src.length} tokens; windows at ${where.join(", ")}`,
    );
  } finally {
    fs.rmSync(path, { force: true });
  }
}

const BIG_CASES: Record<string, () => Promise<void>> = {
  write: bigWrite,
  optstate: bigOptState,
  gguf: bigGGUF,
  tokens: bigTokens,
};
const childAt = process.argv.indexOf("--big-child");
if (childAt >= 0) {
  const name = process.argv[childAt + 1];
  const run = BIG_CASES[name];
  if (!run) throw new Error(`--big-child ${name}: no such case`);
  // A case that throws skips the unconditional cleanup at the bottom.
  await run().finally(() => fs.rmSync(tmpDir, { recursive: true, force: true }));
} else if (envVar("GGUF_TRAINER_BIG_IO") !== "1") {
  console.log("  ..  large-write cases skipped (set GGUF_TRAINER_BIG_IO=1 to run them)");
} else {
  const { spawnSync } = await import("node:child_process");
  const { fileURLToPath } = await import("node:url");
  // fileURLToPath, not URL.pathname: the latter leaves percent-escapes in, so a
  // checkout under a path with a space would send the child somewhere else.
  const self = fileURLToPath(import.meta.url);
  for (const name of Object.keys(BIG_CASES)) {
    const cmd = [process.execPath, "--no-install", self, "--big-child", name];
    // The command travels in argv via "$@" rather than interpolated into the
    // script, so quoting never enters into it; the shell is only here for
    // `ulimit`, which is a builtin. The unit is 512-byte blocks in dash and in
    // macOS's POSIX-mode bash, 1024 in plain bash, so this caps a runaway at
    // 6.1 GB or 12.3 GB depending on /bin/sh. Either is far above the ~4.6 GB the
    // largest case writes and far below a disk.
    const t0 = Date.now();
    const r = spawnSync("sh", ["-c", 'ulimit -f 12000000; exec "$@"', "sh", ...cmd], {
      stdio: "inherit",
    });
    check(
      `the ${name} case completed inside its file-size limit`,
      r.status === 0,
      `${r.status === null ? `killed by ${r.signal}` : `exit ${r.status}`}, ` +
        `${((Date.now() - t0) / 1000).toFixed(1)}s`,
    );
  }
}

// Unconditional: a child killed mid-write never reaches its own `finally` and
// would otherwise leave several GB behind, which is exactly what this wrapper
// is meant to prevent.
fs.rmSync(tmpDir, { recursive: true, force: true });

console.log(
  failures === 0 ? "\n=== large-file write checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} large-file write failures`);
