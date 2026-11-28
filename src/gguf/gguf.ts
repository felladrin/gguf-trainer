// Minimal, spec-faithful GGUF v3 writer and reader.
// Format reference: ggml-org/llama.cpp docs/development/gguf.md
//
// The writer is architecture-agnostic: callers add metadata key/values and
// tensors, then stream the file with writeGGUFFile, or call build() for the
// complete bytes in memory. The gemma3 specifics live in ../export/export-gguf.ts.
//
// Files go to and from disk piece by piece, never as one buffer: Bun's typed
// arrays stop at exactly 2^32 bytes, and an f32 checkpoint passes that at ~1.07B
// parameters. build() and readGGUF() are the in-memory forms, for tests and
// small files.

import type { GGMLTypeId, Serialized } from "./quantize.ts";
import { openReader, writeFilePieces } from "../io.ts";

const MAGIC = 0x46554747; // "GGUF" as little-endian uint32
const VERSION = 3;
const DEFAULT_ALIGNMENT = 32;

// gguf_metadata_value_type
export const MetaType = {
  UINT8: 0,
  INT8: 1,
  UINT16: 2,
  INT16: 3,
  UINT32: 4,
  INT32: 5,
  FLOAT32: 6,
  BOOL: 7,
  STRING: 8,
  ARRAY: 9,
  UINT64: 10,
  INT64: 11,
  FLOAT64: 12,
} as const;

// A growable little-endian byte writer.
class ByteWriter {
  private buf = new Uint8Array(1 << 16);
  private dv = new DataView(this.buf.buffer);
  len = 0;

  private ensure(extra: number) {
    if (this.len + extra <= this.buf.length) return;
    let cap = this.buf.length;
    while (cap < this.len + extra) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
    this.dv = new DataView(this.buf.buffer);
  }

  u8(v: number) {
    this.ensure(1);
    this.dv.setUint8(this.len, v);
    this.len += 1;
  }
  i8(v: number) {
    this.ensure(1);
    this.dv.setInt8(this.len, v);
    this.len += 1;
  }
  u32(v: number) {
    this.ensure(4);
    this.dv.setUint32(this.len, v, true);
    this.len += 4;
  }
  i32(v: number) {
    this.ensure(4);
    this.dv.setInt32(this.len, v, true);
    this.len += 4;
  }
  f32(v: number) {
    this.ensure(4);
    this.dv.setFloat32(this.len, v, true);
    this.len += 4;
  }
  f64(v: number) {
    this.ensure(8);
    this.dv.setFloat64(this.len, v, true);
    this.len += 8;
  }
  u64(v: number) {
    this.ensure(8);
    this.dv.setBigUint64(this.len, BigInt(v), true);
    this.len += 8;
  }
  i64(v: number) {
    this.ensure(8);
    this.dv.setBigInt64(this.len, BigInt(v), true);
    this.len += 8;
  }

  bytes(b: Uint8Array) {
    this.ensure(b.length);
    this.buf.set(b, this.len);
    this.len += b.length;
  }

  padTo(align: number) {
    const rem = this.len % align;
    if (rem !== 0) {
      const pad = align - rem;
      this.ensure(pad);
      this.len += pad; // zero-filled by construction
    }
  }

  ggufString(s: string) {
    const enc = new TextEncoder().encode(s);
    this.u64(enc.length);
    this.bytes(enc);
  }

  finish(): Uint8Array {
    return this.buf.slice(0, this.len);
  }
}

type MetaValue =
  | { t: "u32"; v: number }
  | { t: "i32"; v: number }
  | { t: "u64"; v: number }
  | { t: "f32"; v: number }
  | { t: "bool"; v: boolean }
  | { t: "string"; v: string }
  | { t: "arr_str"; v: string[] }
  | { t: "arr_i32"; v: number[] }
  | { t: "arr_f32"; v: number[] };

interface TensorEntry {
  name: string;
  dims: number[]; // ggml order: ne[0] is fastest-moving
  ser: Serialized;
}

export class GGUFWriter {
  private meta: [string, MetaValue][] = [];
  private tensors: TensorEntry[] = [];
  private alignment = DEFAULT_ALIGNMENT;

  meta_u32(key: string, v: number): GGUFWriter {
    this.meta.push([key, { t: "u32", v }]);
    return this;
  }
  meta_i32(key: string, v: number): GGUFWriter {
    this.meta.push([key, { t: "i32", v }]);
    return this;
  }
  meta_u64(key: string, v: number): GGUFWriter {
    this.meta.push([key, { t: "u64", v }]);
    return this;
  }
  meta_f32(key: string, v: number): GGUFWriter {
    this.meta.push([key, { t: "f32", v }]);
    return this;
  }
  meta_bool(key: string, v: boolean): GGUFWriter {
    this.meta.push([key, { t: "bool", v }]);
    return this;
  }
  meta_string(key: string, v: string): GGUFWriter {
    this.meta.push([key, { t: "string", v }]);
    return this;
  }
  meta_arr_str(key: string, v: string[]): GGUFWriter {
    this.meta.push([key, { t: "arr_str", v }]);
    return this;
  }
  meta_arr_i32(key: string, v: number[]): GGUFWriter {
    this.meta.push([key, { t: "arr_i32", v }]);
    return this;
  }
  meta_arr_f32(key: string, v: number[]): GGUFWriter {
    this.meta.push([key, { t: "arr_f32", v }]);
    return this;
  }

  addTensor(name: string, dims: number[], ser: Serialized): GGUFWriter {
    this.tensors.push({ name, dims, ser });
    return this;
  }

  private writeMetaValue(w: ByteWriter, mv: MetaValue) {
    switch (mv.t) {
      case "u32":
        w.u32(MetaType.UINT32);
        w.u32(mv.v);
        break;
      case "i32":
        w.u32(MetaType.INT32);
        w.i32(mv.v);
        break;
      case "u64":
        w.u32(MetaType.UINT64);
        w.u64(mv.v);
        break;
      case "f32":
        w.u32(MetaType.FLOAT32);
        w.f32(mv.v);
        break;
      case "bool":
        w.u32(MetaType.BOOL);
        w.u8(mv.v ? 1 : 0);
        break;
      case "string":
        w.u32(MetaType.STRING);
        w.ggufString(mv.v);
        break;
      case "arr_str":
        w.u32(MetaType.ARRAY);
        w.u32(MetaType.STRING);
        w.u64(mv.v.length);
        for (const s of mv.v) w.ggufString(s);
        break;
      case "arr_i32":
        w.u32(MetaType.ARRAY);
        w.u32(MetaType.INT32);
        w.u64(mv.v.length);
        for (const n of mv.v) w.i32(n);
        break;
      case "arr_f32":
        w.u32(MetaType.ARRAY);
        w.u32(MetaType.FLOAT32);
        w.u64(mv.v.length);
        for (const n of mv.v) w.f32(n);
        break;
    }
  }

  /**
   * Everything before the tensor data: magic, metadata, tensor infos, and the
   * padding up to the aligned data section. Returns each tensor's offset into
   * that section.
   */
  private writeHeader(w: ByteWriter): number[] {
    // Ensure alignment is advertised so readers agree with our padding.
    if (!this.meta.some(([k]) => k === "general.alignment")) {
      this.meta.push(["general.alignment", { t: "u32", v: this.alignment }]);
    }

    w.u32(MAGIC);
    w.u32(VERSION);
    w.u64(this.tensors.length);
    w.u64(this.meta.length);

    for (const [key, mv] of this.meta) {
      w.ggufString(key);
      this.writeMetaValue(w, mv);
    }

    // Tensor infos. Offsets are relative to the start of the tensor-data
    // section and must each be aligned.
    let runningOffset = 0;
    const offsets: number[] = [];
    for (const t of this.tensors) {
      offsets.push(runningOffset);
      let size = t.ser.bytes.length;
      const rem = size % this.alignment;
      if (rem !== 0) size += this.alignment - rem;
      runningOffset += size;
    }

    for (let i = 0; i < this.tensors.length; i++) {
      const t = this.tensors[i];
      w.ggufString(t.name);
      w.u32(t.dims.length);
      for (const d of t.dims) w.u64(d);
      w.u32(t.ser.type);
      w.u64(offsets[i]);
    }

    // Pad to alignment before the tensor-data section.
    w.padTo(this.alignment);
    return offsets;
  }

  /** The whole file in one buffer. Small files only: see the header comment. */
  build(): Uint8Array {
    const w = new ByteWriter();
    const offsets = this.writeHeader(w);
    const dataStart = w.len;

    for (let i = 0; i < this.tensors.length; i++) {
      // Align to the tensor's declared offset.
      const target = dataStart + offsets[i];
      while (w.len < target) w.u8(0);
      w.bytes(this.tensors[i].ser.bytes);
    }
    w.padTo(this.alignment);

    return w.finish();
  }

  /** The file as separate pieces, none larger than its largest tensor. */
  plan(): GGUFPlan {
    const w = new ByteWriter();
    this.writeHeader(w);
    return new GGUFPlan(w.finish(), this.tensors.map((t) => t.ser.bytes), this.alignment);
  }
}

/**
 * A GGUF file as its header followed by each tensor's bytes, each tensor padded
 * to the alignment. The same layout build() writes into one buffer: a tensor's
 * declared offset is the running sum of the padded sizes before it, so padding
 * after each tensor lands every one on its offset.
 */
export class GGUFPlan {
  readonly size: number;
  constructor(
    readonly header: Uint8Array,
    readonly tensors: Uint8Array[],
    readonly alignment: number,
  ) {
    let size = header.length;
    for (const t of tensors) size += t.length + this.padAfter(t);
    this.size = size;
  }

  private padAfter(t: Uint8Array): number {
    return (this.alignment - (t.length % this.alignment)) % this.alignment;
  }

  *pieces(): Generator<Uint8Array> {
    yield this.header;
    const zeros = new Uint8Array(this.alignment);
    for (const t of this.tensors) {
      yield t;
      const pad = this.padAfter(t);
      if (pad) yield zeros.subarray(0, pad);
    }
  }

  /** The pieces joined: the bytes build() returns. Small files only. */
  toBytes(): Uint8Array {
    const out = new Uint8Array(this.size);
    let o = 0;
    for (const p of this.pieces()) {
      out.set(p, o);
      o += p.length;
    }
    return out;
  }
}

/** Stream a GGUF to `path`, one piece at a time. Returns the bytes written. */
export function writeGGUFFile(path: string, w: GGUFWriter): Promise<number> {
  return writeFilePieces(path, w.plan().pieces());
}

// ---------------------------------------------------------------------------
// Reader: enough to verify round-trips (metadata + tensor infos + raw data).
// ---------------------------------------------------------------------------

export interface ReadTensorInfo {
  name: string;
  dims: number[];
  type: GGMLTypeId;
  offset: number;
  data: Uint8Array;
}

export interface GGUFFile {
  version: number;
  alignment: number;
  metadata: Map<string, unknown>;
  tensors: ReadTensorInfo[];
}

/**
 * The header ran past the bytes available. readGGUFFile catches it to read a
 * larger window; anywhere else it means a truncated file.
 */
class GGUFTruncatedError extends Error {
  override name = "GGUFTruncatedError";
}

/** A tensor whose offset does not follow the one before it, or lies past the end of the file. */
class GGUFOffsetError extends Error {
  override name = "GGUFOffsetError";
}

/**
 * A 64-bit count, length, dimension or offset past 2^53 - 1, the largest
 * integer a JS number holds exactly. Rounded, it would read the rest of the
 * header from the wrong place.
 */
export class GGUFRangeError extends Error {
  override name = "GGUFRangeError";
}

/** A metadata value the GGUF spec calls invalid: an unknown type, or a BOOL that is not 0 or 1. */
export class GGUFValueError extends Error {
  override name = "GGUFValueError";
}

const MAX_EXACT = BigInt(Number.MAX_SAFE_INTEGER);

class ByteReader {
  private dv: DataView;
  private buf: Uint8Array;
  pos = 0;
  constructor(buf: Uint8Array) {
    this.buf = buf;
    this.dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  /** Advance by n and return where the field starts. A string's subarray would
   * otherwise come back short without complaint. */
  private take(n: number): number {
    const at = this.pos;
    if (at + n > this.buf.length) {
      throw new GGUFTruncatedError(
        `GGUF header runs past the end of the ${this.buf.length} bytes available (at ${at})`,
      );
    }
    this.pos += n;
    return at;
  }
  u8() {
    return this.dv.getUint8(this.take(1));
  }
  i8() {
    return this.dv.getInt8(this.take(1));
  }
  u16() {
    return this.dv.getUint16(this.take(2), true);
  }
  i16() {
    return this.dv.getInt16(this.take(2), true);
  }
  u32() {
    return this.dv.getUint32(this.take(4), true);
  }
  i32() {
    return this.dv.getInt32(this.take(4), true);
  }
  f32() {
    return this.dv.getFloat32(this.take(4), true);
  }
  f64() {
    return this.dv.getFloat64(this.take(8), true);
  }
  /** A count, length, dimension or offset: refused where a number would round it. */
  u64() {
    const at = this.take(8);
    const v = this.dv.getBigUint64(at, true);
    if (v > MAX_EXACT) {
      throw new GGUFRangeError(
        `GGUF field at byte ${at} is ${v}, past ${MAX_EXACT}, the largest integer a number ` +
          `holds exactly`,
      );
    }
    return Number(v);
  }
  /** A UINT64 metadata value: a number when it holds the value exactly, else a bigint. */
  u64Value(): number | bigint {
    const v = this.dv.getBigUint64(this.take(8), true);
    return v <= MAX_EXACT ? Number(v) : v;
  }
  /** An INT64 metadata value: a number when it holds the value exactly, else a bigint. */
  i64Value(): number | bigint {
    const v = this.dv.getBigInt64(this.take(8), true);
    return v <= MAX_EXACT && v >= -MAX_EXACT ? Number(v) : v;
  }
  str() {
    const len = this.u64();
    const at = this.take(len);
    return new TextDecoder().decode(this.buf.subarray(at, at + len));
  }
}

const META_TYPES = new Set<number>(Object.values(MetaType));

/**
 * One metadata value, as the GGUF spec (ggml docs/gguf.md,
 * gguf_metadata_value_type) lays it out: the type id, then the value.
 */
function readMetaValue(r: ByteReader): unknown {
  return readTyped(r, r.u32());
}

/**
 * A value of a known type. An array's elements are values of its element
 * type, read by the same rules, so every type works in an array, arrays
 * included: the spec allows nesting. 64-bit integers come back as numbers when
 * a number holds them exactly and as bigints when it does not, never rounded.
 */
function readTyped(r: ByteReader, type: number): unknown {
  switch (type) {
    case MetaType.UINT8:
      return r.u8();
    case MetaType.INT8:
      return r.i8();
    case MetaType.UINT16:
      return r.u16();
    case MetaType.INT16:
      return r.i16();
    case MetaType.UINT32:
      return r.u32();
    case MetaType.INT32:
      return r.i32();
    case MetaType.FLOAT32:
      return r.f32();
    case MetaType.BOOL: {
      const b = r.u8();
      // The spec: "Anything else is invalid, and should be treated as either
      // the model being invalid or the reader being buggy."
      if (b > 1) throw new GGUFValueError(`GGUF BOOL holds ${b}; the spec allows only 0 and 1`);
      return b === 1;
    }
    case MetaType.STRING:
      return r.str();
    case MetaType.UINT64:
      return r.u64Value();
    case MetaType.INT64:
      return r.i64Value();
    case MetaType.FLOAT64:
      return r.f64();
    case MetaType.ARRAY: {
      const elemType = r.u32();
      // Checked before the count, so an empty array of an unknown type is refused too.
      if (!META_TYPES.has(elemType)) {
        throw new GGUFValueError(`Unsupported array elem type ${elemType}`);
      }
      const n = r.u64();
      const arr: unknown[] = [];
      for (let i = 0; i < n; i++) arr.push(readTyped(r, elemType));
      return arr;
    }
    default:
      throw new GGUFValueError(`Unsupported metadata type ${type}`);
  }
}

/**
 * What a reader of the shape needs: metadata and tensor infos. Both a header
 * read and a full read satisfy it, so a config can be built from the header
 * alone, without reading the weights.
 */
export type GGUFInfo = Pick<GGUFHeader, "metadata" | "tensors">;

/** A GGUF's metadata and tensor infos, without the tensor data. */
export interface GGUFHeader {
  version: number;
  alignment: number;
  metadata: Map<string, unknown>;
  tensors: Omit<ReadTensorInfo, "data">[];
  /** Absolute file offset of the aligned tensor-data section. */
  dataStart: number;
}

/**
 * general.alignment, or the spec's default of 32 when it is absent. Anything
 * but a positive whole number is refused by name: the padding arithmetic below
 * cannot use it, and a UINT64 past 2^53 (a bigint here) would otherwise fail
 * as a bare TypeError. The spec also asks for a multiple of 8, which is not
 * enforced: nothing here depends on it.
 */
function alignmentOf(v: unknown): number {
  if (v === undefined) return DEFAULT_ALIGNMENT;
  if (typeof v === "number" && Number.isInteger(v) && v > 0) return v;
  throw new GGUFValueError(`GGUF general.alignment is ${String(v)}, not a positive whole number`);
}

function parseHeader(buf: Uint8Array): GGUFHeader {
  const r = new ByteReader(buf);
  const magic = r.u32();
  if (magic !== MAGIC) throw new Error("Not a GGUF file (bad magic)");
  const version = r.u32();
  const tensorCount = r.u64();
  const metaCount = r.u64();

  const metadata = new Map<string, unknown>();
  for (let i = 0; i < metaCount; i++) {
    const key = r.str();
    metadata.set(key, readMetaValue(r));
  }

  const alignment = alignmentOf(metadata.get("general.alignment"));

  const infos: { name: string; dims: number[]; type: GGMLTypeId; offset: number }[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = r.str();
    const nDims = r.u32();
    const dims: number[] = [];
    for (let d = 0; d < nDims; d++) dims.push(r.u64());
    const type = r.u32() as GGMLTypeId;
    const offset = r.u64();
    infos.push({ name, dims, type, offset });
  }

  // Align to data section.
  if (r.pos % alignment !== 0) r.pos += alignment - (r.pos % alignment);
  return { version, alignment, metadata, tensors: infos, dataStart: r.pos };
}

/**
 * Where tensor i's bytes start and end in the file: from its offset to the next
 * tensor's, padding included, and the last one to the end of the file. export's
 * byte-for-byte comparison relies on the padding being part of the slice.
 */
function tensorSpan(h: GGUFHeader, i: number, fileSize: number): [number, number] {
  const t = h.tensors[i];
  const start = h.dataStart + t.offset;
  const next = h.tensors[i + 1];
  // A span is only defined when the offsets ascend: out of order, the end
  // would come before the start, and the in-memory reader returned an empty
  // tensor for it while the disk reader threw a bare RangeError.
  if (next && next.offset <= t.offset) {
    throw new GGUFOffsetError(
      `tensor "${next.name}" starts at data offset ${next.offset}, not after "${t.name}" at ` +
        `${t.offset}: tensor offsets must ascend`,
    );
  }
  if (start > fileSize) {
    throw new GGUFOffsetError(
      `tensor "${t.name}" starts at byte ${start}, past the end of the ${fileSize}-byte file`,
    );
  }
  return [start, next ? h.dataStart + next.offset : fileSize];
}

/** Parse a GGUF held in memory. Tensor data are views into `buf`. Small files only. */
export function readGGUF(buf: Uint8Array): GGUFFile {
  const h = parseHeader(buf);
  const tensors: ReadTensorInfo[] = h.tensors.map((info, i) => {
    const [start, end] = tensorSpan(h, i, buf.length);
    return { ...info, data: buf.subarray(start, end) };
  });
  return { version: h.version, alignment: h.alignment, metadata: h.metadata, tensors };
}

/** First header window. Doubles until the header fits: tokenizer metadata alone
 * is several MB for a 150k vocab, so no fixed prefix is safe. */
const HEADER_WINDOW = 1 << 20;
/** Where the doubling stops. A real header is tens of MB at most; past this, a
 * corrupt length field would make the window follow the file to its end, and
 * past 4 GiB fail to allocate rather than say what is wrong. */
const HEADER_MAX = 256 << 20;

function readHeaderFrom(
  reader: { size: number; readAt(offset: number, length: number): Uint8Array },
): GGUFHeader {
  for (let window = HEADER_WINDOW;; window *= 2) {
    const n = Math.min(window, reader.size, HEADER_MAX);
    try {
      return parseHeader(reader.readAt(0, n));
    } catch (e) {
      if (!(e instanceof GGUFTruncatedError) || n === reader.size) throw e;
      if (n === HEADER_MAX) {
        throw new Error(
          `GGUF header larger than ${HEADER_MAX >> 20} MiB or truncated (${e.message})`,
        );
      }
    }
  }
}

/** A GGUF file's header alone, read from disk without touching the tensor data. */
export async function readGGUFFileHeader(path: string): Promise<GGUFHeader> {
  const reader = await openReader(path);
  try {
    return readHeaderFrom(reader);
  } finally {
    reader.close();
  }
}

/**
 * Read a GGUF from disk, each tensor into its own buffer. Sliced exactly as
 * readGGUF slices, so the two agree byte for byte on the same file.
 */
export async function readGGUFFile(path: string): Promise<GGUFFile> {
  const reader = await openReader(path);
  try {
    const h = readHeaderFrom(reader);
    const tensors: ReadTensorInfo[] = h.tensors.map((info, i) => {
      const [start, end] = tensorSpan(h, i, reader.size);
      return { ...info, data: reader.readAt(start, end - start) };
    });
    return { version: h.version, alignment: h.alignment, metadata: h.metadata, tensors };
  } finally {
    reader.close();
  }
}
