// Every GGUF metadata value type reads at its spec size, as a scalar and as an
// array element, in both readers.
//
// The types and sizes are the GGUF spec's (ggml docs/gguf.md,
// gguf_metadata_value_type): UINT8 and INT8 are 1 byte, UINT16 and INT16 2,
// UINT32, INT32 and FLOAT32 4, BOOL 1 (0 or 1, anything else invalid), STRING a
// u64 byte length then UTF-8, ARRAY a u32 element type, a u64 count and the
// elements (nestable), UINT64, INT64 and FLOAT64 8.
//
// Written after two reader bugs: INT16 and UINT16 were read as 4 bytes, which
// misplaces everything after them, and an array of UINT64 was refused ("Unsupported
// array elem type 10", on heartmula-q8_0.gguf). The files here are built by a
// small encoder of this test's own, not by GGUFWriter, so a writer bug cannot
// cancel a reader bug. GGUFWriter's own types are round-tripped at the end.
//
// A 64-bit integer that no number holds exactly comes back as a bigint, never
// rounded. A 64-bit count, length or offset past that is refused by name
// (GGUFRangeError), as is a spec-invalid value (GGUFValueError). Errors are
// matched by name so this file also runs against a reader without them.
//
// Run:  bun tests/gguf-meta-types.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  GGUFWriter,
  MetaType,
  readGGUF,
  readGGUFFile,
  readGGUFFileHeader,
  writeGGUFFile,
} from "../src/gguf/gguf.ts";
import { serialize } from "../src/gguf/quantize.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-meta-"));
let seq = 0;
const tmp = () => path.join(dir, `${seq++}.gguf`);

/** Little-endian bytes, appended. */
class Enc {
  private parts: number[] = [];
  u8(v: number) {
    this.parts.push(v & 0xff);
    return this;
  }
  raw(b: Uint8Array) {
    for (const x of b) this.parts.push(x);
    return this;
  }
  private dv(n: number, set: (dv: DataView) => void) {
    const b = new Uint8Array(n);
    set(new DataView(b.buffer));
    return this.raw(b);
  }
  i8 = (v: number) => this.dv(1, (d) => d.setInt8(0, v));
  u16 = (v: number) => this.dv(2, (d) => d.setUint16(0, v, true));
  i16 = (v: number) => this.dv(2, (d) => d.setInt16(0, v, true));
  u32 = (v: number) => this.dv(4, (d) => d.setUint32(0, v, true));
  i32 = (v: number) => this.dv(4, (d) => d.setInt32(0, v, true));
  f32 = (v: number) => this.dv(4, (d) => d.setFloat32(0, v, true));
  f64 = (v: number) => this.dv(8, (d) => d.setFloat64(0, v, true));
  u64 = (v: bigint | number) => this.dv(8, (d) => d.setBigUint64(0, BigInt(v), true));
  i64 = (v: bigint | number) => this.dv(8, (d) => d.setBigInt64(0, BigInt(v), true));
  str(s: string) {
    const b = new TextEncoder().encode(s);
    return this.u64(b.length).raw(b);
  }
  bytes() {
    return new Uint8Array(this.parts);
  }
  get length() {
    return this.parts.length;
  }
}

type Typed = { type: number; value: unknown };
const T = MetaType;

/** Encode one value of `type` (no type id in front: that is the caller's). */
function encValue(e: Enc, type: number, v: unknown): void {
  switch (type) {
    case T.UINT8:
      e.u8(v as number);
      break;
    case T.INT8:
      e.i8(v as number);
      break;
    case T.UINT16:
      e.u16(v as number);
      break;
    case T.INT16:
      e.i16(v as number);
      break;
    case T.UINT32:
      e.u32(v as number);
      break;
    case T.INT32:
      e.i32(v as number);
      break;
    case T.FLOAT32:
      e.f32(v as number);
      break;
    case T.BOOL:
      e.u8(typeof v === "number" ? v : v ? 1 : 0); // a number writes an invalid BOOL on purpose
      break;
    case T.STRING:
      e.str(v as string);
      break;
    case T.UINT64:
      e.u64(v as bigint | number);
      break;
    case T.INT64:
      e.i64(v as bigint | number);
      break;
    case T.FLOAT64:
      e.f64(v as number);
      break;
    case T.ARRAY: {
      const { elem, items } = v as { elem: number; items: unknown[] };
      e.u32(elem).u64(items.length);
      for (const x of items) encValue(e, elem, x);
      break;
    }
    default:
      break; // an unknown type: the id alone, which is what the readers must refuse
  }
}

/** A whole GGUF v3 file: the metadata given, then one 4-float f32 tensor. */
function file(meta: [string, Typed][], opts: { tensorCount?: bigint } = {}): Uint8Array {
  const e = new Enc();
  e.u32(0x46554747).u32(3).u64(opts.tensorCount ?? 1n).u64(meta.length);
  for (const [k, { type, value }] of meta) {
    e.str(k).u32(type);
    encValue(e, type, value);
  }
  e.str("t").u32(1).u64(4).u32(0).u64(0); // name, 1 dim of 4, F32, offset 0
  while (e.length % 32) e.u8(0);
  for (const x of [1, 2, 3, 4]) e.f32(x);
  return e.bytes();
}

const arr = (elem: number, items: unknown[]): Typed => ({ type: T.ARRAY, value: { elem, items } });
const U64_MAX = 2n ** 64n - 1n;
const I64_MIN = -(2n ** 63n);
const EXACT = Number.MAX_SAFE_INTEGER;

/** Key, what is written, and what a reader must give back. */
const CASES: [string, Typed, unknown][] = [
  ["u8", { type: T.UINT8, value: 255 }, 255],
  ["i8", { type: T.INT8, value: -128 }, -128],
  ["u16", { type: T.UINT16, value: 65535 }, 65535],
  ["i16", { type: T.INT16, value: -32768 }, -32768],
  ["u32", { type: T.UINT32, value: 4294967295 }, 4294967295],
  ["i32", { type: T.INT32, value: -2147483648 }, -2147483648],
  ["f32", { type: T.FLOAT32, value: 1.5 }, 1.5],
  ["bool.true", { type: T.BOOL, value: true }, true],
  ["bool.false", { type: T.BOOL, value: false }, false],
  ["string", { type: T.STRING, value: "héllo ✓" }, "héllo ✓"],
  ["u64.small", { type: T.UINT64, value: 12345 }, 12345],
  ["u64.exact", { type: T.UINT64, value: EXACT }, EXACT],
  ["u64.max", { type: T.UINT64, value: U64_MAX }, U64_MAX],
  ["i64.neg", { type: T.INT64, value: -EXACT }, -EXACT],
  ["i64.min", { type: T.INT64, value: I64_MIN }, I64_MIN],
  ["f64", { type: T.FLOAT64, value: Math.PI }, Math.PI],
  ["arr.u8", arr(T.UINT8, [0, 255]), [0, 255]],
  ["arr.i8", arr(T.INT8, [-128, 127]), [-128, 127]],
  ["arr.u16", arr(T.UINT16, [1, 65535]), [1, 65535]],
  ["arr.i16", arr(T.INT16, [-32768, 32767]), [-32768, 32767]],
  ["arr.u32", arr(T.UINT32, [0, 4294967295]), [0, 4294967295]],
  ["arr.i32", arr(T.INT32, [-1, 7]), [-1, 7]],
  ["arr.f32", arr(T.FLOAT32, [0.25, -2]), [0.25, -2]],
  ["arr.bool", arr(T.BOOL, [true, false, true]), [true, false, true]],
  ["arr.string", arr(T.STRING, ["a", "", "ç"]), ["a", "", "ç"]],
  // The heartmula-q8_0.gguf shape: an array of UINT64.
  ["arr.u64", arr(T.UINT64, [1, EXACT, U64_MAX]), [1, EXACT, U64_MAX]],
  ["arr.u64.empty", arr(T.UINT64, []), []],
  ["arr.i64", arr(T.INT64, [-5, I64_MIN]), [-5, I64_MIN]],
  ["arr.f64", arr(T.FLOAT64, [Math.E, -0.5]), [Math.E, -0.5]],
  [
    "arr.arr.u16",
    arr(T.ARRAY, [{ elem: T.UINT16, items: [1, 2] }, { elem: T.UINT16, items: [] }]),
    [[1, 2], []],
  ],
  // Last, so a value read at the wrong size anywhere above shows up here too.
  ["end", { type: T.STRING, value: "end" }, "end"],
];

/** Deep equality that tells a bigint from a number. */
function same(a: unknown, b: unknown): boolean {
  if (Array.isArray(a) && Array.isArray(b)) {
    return a.length === b.length && a.every((x, i) => same(x, b[i]));
  }
  return typeof a === typeof b && Object.is(a, b);
}
const show = (v: unknown): string =>
  JSON.stringify(v, (_, x) => typeof x === "bigint" ? `${x}n` : x) ?? String(v);

/** Every way the repo reads a GGUF, on the same bytes. */
async function readAll(bytes: Uint8Array) {
  const p = tmp();
  fs.writeFileSync(p, bytes);
  const out: [string, () => Promise<{ metadata: Map<string, unknown> }>][] = [
    ["readGGUF", async () => readGGUF(bytes)],
    ["readGGUFFile", () => readGGUFFile(p)],
    ["readGGUFFileHeader", () => readGGUFFileHeader(p)],
  ];
  return out;
}

/** The error a read throws, or null. */
async function errorOf(read: () => Promise<unknown>): Promise<Error | null> {
  try {
    await read();
    return null;
  } catch (e) {
    return e as Error;
  }
}

try {
  console.log("=== GGUF metadata types ===\n");
  // Each type on its own first, followed by a string, so one misread value
  // names itself instead of failing every case after it.
  const END = CASES.at(-1)!;
  for (const [k, t, want] of CASES.slice(0, -1)) {
    for (const [reader, read] of await readAll(file([[k, t], [END[0], END[1]]]))) {
      let got: unknown, end: unknown;
      try {
        const g = await read();
        [got, end] = [g.metadata.get(k), g.metadata.get(END[0])];
      } catch (e) {
        got = `${(e as Error).name}: ${(e as Error).message}`;
      }
      check(`${reader}: ${k} alone`, same(got, want) && same(end, END[2]), show(got));
    }
  }

  // Then all of them in one file, in both readers.
  const bytes = file(CASES.map(([k, t]) => [k, t]));
  for (const [reader, read] of await readAll(bytes)) {
    let g: { metadata: Map<string, unknown> };
    try {
      g = await read();
    } catch (e) {
      check(`${reader} reads the file with every type`, false, `${(e as Error).name}: ${e}`);
      continue;
    }
    for (const [k, , want] of CASES) {
      const got = g.metadata.get(k);
      check(`${reader}: ${k}`, same(got, want), `${show(got)}`);
    }
  }
  if (!await errorOf(async () => readGGUF(bytes))) {
    const g = readGGUF(bytes);
    const t = g.tensors[0];
    const data = new Float32Array(t.data.buffer.slice(t.data.byteOffset, t.data.byteOffset + 16));
    check(
      "the tensor after the metadata is where the header says",
      t.name === "t" && t.dims[0] === 4 && same([...data], [1, 2, 3, 4]),
      `${t.name} [${t.dims}] ${[...data]}`,
    );
  }

  // Spec-invalid values and counts no number holds: refused, by name, in every reader.
  const bad: [string, Uint8Array, string][] = [
    ["a BOOL of 2", file([["b", { type: T.BOOL, value: 2 }]]), "GGUFValueError"],
    ["an unknown type, 13", file([["x", { type: 13, value: 0 }]]), "GGUFValueError"],
    ["an array of unknown type 13", file([["x", arr(13, [])]]), "GGUFValueError"],
    ["a tensor count past 2^53", file([], { tensorCount: 2n ** 63n }), "GGUFRangeError"],
    [
      "a general.alignment past 2^53 (a bigint)",
      file([["general.alignment", { type: T.UINT64, value: 2n ** 60n }]]),
      "GGUFValueError",
    ],
    [
      "a general.alignment of 0",
      file([["general.alignment", { type: T.UINT32, value: 0 }]]),
      "GGUFValueError",
    ],
  ];
  // A string length past 2^53: the key's length field.
  {
    const e = new Enc();
    e.u32(0x46554747).u32(3).u64(0).u64(1).u64(2n ** 60n);
    bad.push(["a string length past 2^53", e.bytes(), "GGUFRangeError"]);
  }
  for (const [what, b, name] of bad) {
    for (const [reader, read] of await readAll(b)) {
      const e = await errorOf(read);
      check(
        `${reader} refuses ${what} with ${name}`,
        e?.name === name,
        e ? `${e.name}: ${e.message}` : "read without error",
      );
    }
  }

  // GGUFWriter's own types, through the in-memory and the streamed write.
  {
    const w = new GGUFWriter()
      .meta_u32("u32", 4294967295)
      .meta_i32("i32", -7)
      .meta_u64("u64", EXACT)
      .meta_f32("f32", -0.75)
      .meta_bool("bool", true)
      .meta_string("string", "ok ✓")
      .meta_arr_str("arr_str", ["x", "y"])
      .meta_arr_i32("arr_i32", [-1, 2])
      .meta_arr_f32("arr_f32", [0.5, 8]);
    w.addTensor("t", [4], serialize(new Float32Array([1, 2, 3, 4]), "f32"));
    const want: [string, unknown][] = [
      ["u32", 4294967295],
      ["i32", -7],
      ["u64", EXACT],
      ["f32", -0.75],
      ["bool", true],
      ["string", "ok ✓"],
      ["arr_str", ["x", "y"]],
      ["arr_i32", [-1, 2]],
      ["arr_f32", [0.5, 8]],
    ];
    const p = tmp();
    await writeGGUFFile(p, w);
    for (
      const [how, g] of [
        ["build() + readGGUF", readGGUF(w.build())],
        ["writeGGUFFile + readGGUFFile", await readGGUFFile(p)],
      ] as const
    ) {
      const off = want.filter(([k, v]) => !same(g.metadata.get(k), v));
      check(
        `GGUFWriter's types round-trip: ${how}`,
        off.length === 0,
        off.map(([k]) => `${k}=${show(g.metadata.get(k))}`).join(", "),
      );
    }
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== GGUF metadata type checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} GGUF metadata type failures`);
