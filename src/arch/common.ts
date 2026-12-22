// Shared building blocks for architecture files, so each one only has to
// express what is different about it.
//
// If you find yourself copying more than a few lines between two arch files,
// the shared part probably belongs here.

import { GGUFWriter } from "../gguf/gguf.ts";
import type { GGUFFile, GGUFInfo } from "../gguf/gguf.ts";
import { dequantize, serialize } from "../gguf/quantize.ts";
import type { QuantName } from "../gguf/quantize.ts";
import { assertRank, Tensor } from "../model/autograd.ts";
import type { TokenizerData } from "../tokenizer/bpe.ts";
import type { ExportOpts } from "../model/arch.ts";
import { writeRunRecord } from "../train/run-record.ts";

// llama.cpp token types.
const TOKEN_TYPE_NORMAL = 1;
const TOKEN_TYPE_CONTROL = 3;
const TOKEN_TYPE_USER_DEFINED = 4;

/** A norm weight: trains in gain-frame, so it starts at 1 and exports directly. */
export function ones(shape: number[]): Tensor {
  const t = Tensor.zeros(shape, true);
  t.data.fill(1);
  return t;
}

/**
 * Weight matrices are [out, in] row-major here, so ggml's ne is [in, out].
 * Block quantization runs along ne[0]; when that dimension is not a multiple of
 * 32 the tensor falls back to f16 rather than silently mis-encoding.
 */
export function addMatrix(w: GGUFWriter, name: string, t: Tensor, quant: QuantName) {
  // Before the destructure, which is where a wrong rank stops being visible: a
  // 1-D tensor leaves inDim undefined, so `inDim % 32 !== 0` is NaN !== 0 and
  // every such tensor silently becomes f16, and the ggml ne goes out as
  // [undefined, outDim]. A file, not an error.
  assertRank(t, 2, name, "addMatrix");
  const [outDim, inDim] = t.shape;
  let q = quant;
  if ((quant === "q8_0" || quant === "q4_0") && inDim % 32 !== 0) q = "f16";
  w.addTensor(name, [inDim, outDim], serialize(t.data, q));
}

/** Norm and other 1-D tensors stay f32; llama.cpp expects that. */
export function addVector(w: GGUFWriter, name: string, t: Tensor) {
  assertRank(t, 1, name, "addVector");
  w.addTensor(name, [t.shape[0]], serialize(t.data, "f32"));
}

/**
 * Per-token ggml token_type. Two kinds of atomic special are distinguished by
 * shape, because llama.cpp renders them differently:
 *   - CONTROL (3): the `<|...|>` turn and stop tokens. Handled by the chat
 *     machinery and never emitted as visible text.
 *   - USER_DEFINED (4): the visible `<...>` reasoning and tool tags, which must
 *     survive into the output for llama.cpp's parsers to see them.
 *   - NORMAL (1): everything else.
 */
function tokenTypes(tok: TokenizerData): number[] {
  const special = new Set(tok.specials ?? []);
  return tok.tokens.map((t) => {
    if (t.startsWith("<|") && t.endsWith("|>")) return TOKEN_TYPE_CONTROL;
    if (special.has(t)) return TOKEN_TYPE_USER_DEFINED;
    return TOKEN_TYPE_NORMAL;
  });
}

// ggml LLAMA_FTYPE values, reported in general.file_type.
function fileType(q: QuantName): number {
  switch (q) {
    case "f32":
      return 0;
    case "f16":
      return 1;
    case "q4_0":
      return 2;
    case "q8_0":
      return 7;
  }
}

/**
 * Open a GGUF and write everything that is the same for every architecture:
 * the general.* block and the whole tokenizer. The caller then writes its own
 * `<arch>.*` metadata and its tensors.
 *
 * The tokenizer is always exported as the "gpt2" model with the "qwen2"
 * pre-tokenizer, because that is what this project's byte-level BPE is,
 * whatever the model architecture around it.
 */
export function startGGUF(arch: string, tok: TokenizerData, opts: ExportOpts): GGUFWriter {
  const w = new GGUFWriter();
  w.meta_string("general.architecture", arch);
  w.meta_string("general.name", opts.name ?? `gguf-trainer-${arch}`);
  w.meta_u32("general.file_type", fileType(opts.quant));
  if (opts.run) writeRunRecord(w, opts.run);

  w.meta_string("tokenizer.ggml.model", "gpt2");
  w.meta_string("tokenizer.ggml.pre", "qwen2");
  w.meta_arr_str("tokenizer.ggml.tokens", tok.tokens);
  w.meta_arr_i32("tokenizer.ggml.token_type", tokenTypes(tok));
  w.meta_arr_str("tokenizer.ggml.merges", tok.merges);
  w.meta_u32("tokenizer.ggml.bos_token_id", tok.bosId);
  w.meta_u32("tokenizer.ggml.eos_token_id", tok.eosId);
  w.meta_bool("tokenizer.ggml.add_bos_token", false);
  w.meta_bool("tokenizer.ggml.add_eos_token", false);
  if (opts.chatTemplate) w.meta_string("tokenizer.chat_template", opts.chatTemplate);
  return w;
}

/** Read a numeric metadata key, failing with the key name rather than undefined. */
export function metaNum(g: Pick<GGUFInfo, "metadata">, key: string): number {
  const v = notTooLarge(g, key);
  if (typeof v !== "number") throw new Error(`GGUF missing numeric metadata "${key}"`);
  return v;
}

/** A 64-bit value no number holds exactly arrives as a bigint, not rounded: refuse it. */
function notTooLarge(g: Pick<GGUFInfo, "metadata">, key: string): unknown {
  const v = g.metadata.get(key);
  if (typeof v === "bigint") {
    throw new Error(`GGUF metadata "${key}" is ${v}, too large for a number to hold exactly`);
  }
  return v;
}

/** Read a numeric metadata key, or fall back when the writer omitted it. */
export function metaNumOr(g: Pick<GGUFInfo, "metadata">, key: string, fallback: number): number {
  const v = notTooLarge(g, key);
  return typeof v === "number" ? v : fallback;
}

/**
 * A by-name tensor loader for one GGUF. Each tensor is dequantized per its own
 * stored type, because an export may fall back to f16 for a single matrix whose
 * inner dimension is not a multiple of 32.
 */
export function tensorLoader(g: GGUFFile): (name: string, dst: Tensor) => void {
  const byName = new Map(g.tensors.map((t) => [t.name, t]));
  return (name, dst) => {
    const t = byName.get(name);
    if (!t) throw new Error(`GGUF missing tensor "${name}"`);
    // ggml writes ne fastest-moving first, so a file's dims are this repo's
    // shape reversed: addMatrix sends [outDim, inDim] out as [inDim, outDim].
    // Nothing compared them before, and the destination shape comes from the
    // metadata config rather than from the file, so a tensor whose stored dims
    // disagreed loaded without a word. Measured: a destination SMALLER than the
    // file's tensor takes a prefix of it and reports nothing (a [3,4] tensor
    // into a [4] destination loads 1,2,3,4), and a transposed pair of the same
    // element count scrambles the weight. The other direction threw, but as an
    // unnamed DataView RangeError; dequantize names it now.
    //
    // Trailing 1s are trimmed from both sides, which is llama.cpp's own rule:
    // check_tensor_dims compares over GGML_MAX_DIMS and requires cur->ne[i] == 1
    // for every i past the expected shape's length. GGUF itself stores an
    // explicit n_dims and exactly that many values, so a file is never padded;
    // a writer that emits the redundant trailing 1 makes a file llama.cpp
    // accepts, and an exact comparison here would refuse it. Trimming
    // still refuses [4] against [4, 3], which is the case the length clause is
    // for: [4] is a PREFIX of [4, 3], so comparing element-wise alone accepts a
    // 1-D destination against a 2-D tensor.
    const trim = (d: number[]) => {
      const out = [...d];
      while (out.length > 1 && out[out.length - 1] === 1) out.pop();
      return out;
    };
    const want = trim([...dst.shape].reverse());
    const have = trim(t.dims);
    if (have.length !== want.length || want.some((d, i) => d !== have[i])) {
      throw new Error(
        `GGUF tensor "${name}" has dims [${t.dims.join(", ")}], but this model wants ` +
          `[${want.join(", ")}] (shape [${dst.shape.join(", ")}] in this repo's order). ` +
          `For a file this repo wrote that means corruption. For a foreign one it means ` +
          `this repo's config and the file's tensors disagree about a dimension, so check ` +
          `the keys defaulted when absent: attention.key_length falls back to ` +
          `embedding_length / head_count, and vocab_size to the token list's length. A wrong ` +
          `default changes the shape this model allocates.`,
      );
    }
    const de = dequantize(t.type, t.data, dst.size);
    dst.data.set(de);
  };
}

/**
 * Two config fields match. GGUF stores floats as f32 and a flag value is f64,
 * so compare what the file can actually hold: --rope-base 12345.6789 comes back
 * as its f32 rounding and would never be `===`. fround is that exact
 * transformation, with no threshold to defend; integers below 2^24 stay exact
 * under it, so the shape fields keep rejecting every difference.
 */
function fieldsMatch(a: unknown, b: unknown): boolean {
  if (a === b) return true;
  return typeof a === "number" && typeof b === "number" &&
    Math.fround(a) === Math.fround(b);
}

/**
 * The generic shape check behind every `configMatches`: compare the listed
 * fields and report the first difference in the terms the CLI flags use.
 */
export function diffFields<C>(
  built: C,
  checkpoint: C,
  fields: { key: keyof C; flag: string; invert?: boolean }[],
): string | null {
  for (const { key, flag, invert } of fields) {
    const a = built[key], b = checkpoint[key];
    if (!fieldsMatch(a, b)) {
      // The flag may name the negation of the field (--untied-embeddings vs
      // tieEmbeddings); show each value in the flag's sense so the message
      // reads as the action to take.
      const show = (x: unknown) => String(invert ? !x : x);
      return `${flag}: built ${show(a)} vs checkpoint ${show(b)}`;
    }
  }
  return null;
}

/**
 * The largest divisor of nHeads no bigger than nHeads / ratio, so the derived
 * KV-head count keeps the GQA groups whole. Math.round(nHeads / ratio) can
 * miss: 8 query heads at 3:1 rounds to 3, and 8 % 3 is a group llama.cpp will
 * not load.
 */
export function defaultKVHeads(nHeads: number, ratio: number): number {
  for (let k = Math.max(1, Math.floor(nHeads / ratio)); k > 1; k--) {
    if (nHeads % k === 0) return k;
  }
  return 1;
}

/** GQA with a fractional group trains something llama.cpp cannot reproduce. */
export function assertWholeGQA(nHeads: number, nKVHeads: number): void {
  if (nHeads < 1) {
    throw new Error(`--heads ${nHeads} must be at least 1`);
  }
  if (nKVHeads < 1 || nHeads % nKVHeads !== 0) {
    throw new Error(
      `--kv-heads ${nKVHeads} does not divide --heads ${nHeads}; ` +
        `GQA needs a whole number of query heads per KV head`,
    );
  }
}
