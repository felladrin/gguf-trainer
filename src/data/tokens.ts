// Token corpus access for training. The trainer samples fixed-length windows
// from a token stream; a TokenSource abstracts where that stream lives so a
// corpus too large to hold in memory can be streamed off disk instead.
//
// Two implementations:
//   - memTokenSource: the whole corpus in a typed array (Uint16/Uint32) or a
//     plain number[]: fine up to ~10^8 tokens.
//   - diskTokenSource: windows read on demand from a pretokenized binary file
//     (writeTokenFile), so peak memory is O(window), not O(corpus). This is the
//     path for FineWeb-Edu-scale corpora.
//
// The on-disk format is bare little-endian tokens (no header): 2 bytes each
// when the vocab fits in u16, else 4. tokenBytes(vocabSize) picks the width;
// the reader is told the width (the model's config carries the vocab size).

import {
  chunkSpans,
  fileSize,
  openReader,
  openWriter,
  readFileTextIfPresent,
  removeIfPresent,
  truncateFile,
  WRITE_CHUNK_BYTES,
  writeFileBytes,
} from "../io.ts";
import { cardPath } from "./card.ts";

export interface TokenSource {
  /** Number of tokens in the corpus. */
  readonly length: number;
  /** Tokens [start, start+len) as a plain array (what the trainer feeds forward). */
  window(start: number, len: number): number[];
  /** Release any held file handle; no-op for in-memory sources. */
  close(): void;
}

/** Bytes per token for a given vocab: 2 (u16) when it fits, else 4 (u32). */
export function tokenBytes(vocabSize: number): 2 | 4 {
  return vocabSize <= 0x10000 ? 2 : 4;
}

/** Growable id buffers must match the file width, or a large vocab wraps. */
export type IdArray = Uint16Array | Uint32Array;

/**
 * The typed-array constructor an id buffer for this vocab must use.
 *
 * A u16 buffer does not fail on a vocab past 65,536: it truncates each id into a
 * smaller one that is itself a legal id, so nothing downstream can detect it.
 * Qwen3 is 151,936 tokens, Llama-3 128,256, Gemma 262,144, so any encoder that
 * may see a resumed foreign vocab has to ask before allocating.
 */
export function idArrayFor(vocabSize: number): Uint16ArrayConstructor | Uint32ArrayConstructor {
  return tokenBytes(vocabSize) === 2 ? Uint16Array : Uint32Array;
}

/** Wrap an in-memory token array (typed or plain) as a TokenSource. */
export function memTokenSource(data: ArrayLike<number>): TokenSource {
  return {
    length: data.length,
    window(start, len) {
      // The same bounds check diskTokenSource has always had. Without it a
      // window past the end returned `undefined` for every token past it, which
      // the losses now refuse as "not an integer", by an odd route.
      if (start < 0 || start + len > data.length) {
        throw new Error(`window [${start},${start + len}) out of range 0..${data.length}`);
      }
      const out = new Array<number>(len);
      for (let i = 0; i < len; i++) out[i] = data[start + i];
      return out;
    },
    close() {},
  };
}

/** Tokens per read in the corpus scan below: 8 MB of number[] at a time. */
const SCAN_CHUNK = 1 << 20;

/**
 * Refuse a corpus that does not fit the checkpoint's vocab, at the point the
 * source opens rather than on whichever window happens to contain the id.
 *
 * The losses and the embedding refuse an out-of-range id themselves
 * (docs/correctness.md, "Validate above the backend dispatch"), but they do it
 * mid-run. `pretrain`'s trust gate only reads the
 * first 16 tokens, so a `.tokens` file built with the wrong tokenizer passes it
 * and the run can be tens of thousands of steps in before some later window
 * happens to hold a high id. Everything written up to that point trained on
 * whatever the guards were catching.
 *
 * One sequential pass over a file the run is about to read thousands of times,
 * measured at 310M tokens/s on this machine, so a FineWeb-scale 10B-token corpus
 * costs about 32 seconds once. `from` exists because `eval-loss` scores only the
 * tail of its file and has no business reading the rest; `chunk` because the
 * chunking is otherwise untestable at a size a test can build. Returns the
 * number of tokens scanned, so a caller can say so.
 */
export function assertCorpusFitsVocab(
  src: TokenSource,
  vocabSize: number,
  path: string,
  { from = 0, chunk = SCAN_CHUNK }: { from?: number; chunk?: number } = {},
): number {
  if (!Number.isInteger(from) || from < 0 || from > src.length) {
    throw new Error(`scan start ${from} is outside 0..${src.length}`);
  }
  for (const { off, len } of chunkSpans(src.length - from, chunk)) {
    const start = from + off;
    const w = src.window(start, len);
    for (let i = 0; i < len; i++) {
      const id = w[i];
      if (!Number.isInteger(id) || id < 0 || id >= vocabSize) {
        throw new Error(
          `${path}: token ${id} at position ${start + i} is outside [0,${vocabSize}). ` +
            `The corpus was tokenized with a different vocab than the checkpoint; ` +
            `retokenize it with the checkpoint's own tokenizer.`,
        );
      }
    }
  }
  return src.length - from;
}

/** number[] -> memTokenSource; an existing TokenSource passes through. Lets the
 * trainers accept either without callers changing. */
export function toTokenSource(t: number[] | TokenSource): TokenSource {
  return Array.isArray(t) ? memTokenSource(t) : t;
}

/** Serialize a token array to the bare little-endian format above. */
export async function writeTokenFile(
  path: string,
  tokens: ArrayLike<number>,
  bytesPerToken: 2 | 4,
): Promise<void> {
  const w = await openTokenFile(path, bytesPerToken);
  try {
    w.write(tokens);
  } finally {
    w.close();
  }
}

/** Tokens serialized per write call: 4 MiB of u32. */
const TOKEN_CHUNK = 1 << 20;

/** A token file being written front to back. Call close() when done. */
export interface TokenFileWriter {
  /** Tokens written so far. */
  readonly tokens: number;
  /** Append `ids` to the file. */
  write(ids: ArrayLike<number>): void;
  close(): void;
}

/**
 * Open a token file to be written as the ids arrive, for a corpus that must
 * never exist as one buffer: Bun's typed arrays stop at 2^32 bytes, which a
 * u32 file reaches at 1.07B tokens, and Deno wrote such files whole. The ids
 * are serialized `chunk` at a time into one reused buffer, so the file is
 * byte-identical to a whole-buffer write of the same ids.
 *
 * `chunk` exists so a test can cross the flush boundary with a few ids.
 */
export async function openTokenFile(
  path: string,
  bytesPerToken: 2 | 4,
  chunk: number = TOKEN_CHUNK,
): Promise<TokenFileWriter> {
  chunkSpans(0, chunk);
  // Any stamp beside this path described the file being overwritten, not this
  // one. Dropping it makes the invariant unconditional: a stamp never describes
  // a file it did not see, whatever the new length turns out to be, and a crash
  // between here and stampTokenFile leaves an unstamped file rather than the
  // previous run's stamp looking valid.
  //
  // If the write below then fails, a correct stamp has been lost and the next
  // run says "unstamped". That degrades toward the warning, never toward a pass,
  // which is the direction this whole rule runs in; dropping afterwards instead
  // would put the same-length false ok back.
  await removeIfPresent(tokenIdPath(path));
  // The data card follows the same rule as the stamp.
  await removeIfPresent(cardPath(path));
  const file = await openWriter(path, WRITE_CHUNK_BYTES);
  const buf = new Uint8Array(chunk * bytesPerToken);
  const dv = new DataView(buf.buffer);
  let used = 0;
  const flush = () => {
    if (used > 0) file.write(buf.subarray(0, used * bytesPerToken));
    used = 0;
  };
  let count = 0;
  return {
    get tokens() {
      return count;
    },
    write(ids) {
      for (let i = 0; i < ids.length; i++) {
        if (bytesPerToken === 2) dv.setUint16(used * 2, ids[i], true);
        else dv.setUint32(used * 4, ids[i], true);
        if (++used === chunk) flush();
      }
      count += ids.length;
    },
    close() {
      try {
        flush();
      } finally {
        file.close();
      }
    },
  };
}

/**
 * A disk-backed TokenSource: each window() reads only its bytes from the file
 * (random access), so the corpus never fully enters memory. `bytesPerToken`
 * must match what writeTokenFile wrote (use tokenBytes(vocabSize)).
 */
export async function diskTokenSource(
  path: string,
  bytesPerToken: 2 | 4,
): Promise<TokenSource> {
  const reader = await openReader(path);
  if (reader.size % bytesPerToken !== 0) {
    throw new Error(`token file size ${reader.size} not a multiple of ${bytesPerToken}`);
  }
  const length = reader.size / bytesPerToken;
  return {
    length,
    window(start, len) {
      if (start < 0 || start + len > length) {
        throw new Error(`window [${start},${start + len}) out of range 0..${length}`);
      }
      const raw = reader.readAt(start * bytesPerToken, len * bytesPerToken);
      const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
      const out = new Array<number>(len);
      for (let i = 0; i < len; i++) {
        out[i] = bytesPerToken === 2 ? dv.getUint16(i * 2, true) : dv.getUint32(i * 4, true);
      }
      return out;
    },
    close() {
      reader.close();
    },
  };
}

/**
 * Why a chat corpus's mask cannot go with its token file, or null when it can.
 * `chat-corpus` writes one mask entry per token, at the token file's width.
 * `preview` and `finetune` both ask, before either opens the mask: a size that is
 * not a whole number of entries would otherwise come back from diskTokenSource
 * naming no file, or as a fractional length.
 */
export function maskMismatch(
  mask: { path: string; bytes: number },
  corpus: { path: string; tokens: number },
  bytesPerToken: 2 | 4,
): string | null {
  const problem = mask.bytes % bytesPerToken !== 0
    ? `${mask.path} is ${mask.bytes} bytes, not a whole number of ${bytesPerToken}-byte tokens`
    : mask.bytes / bytesPerToken !== corpus.tokens
    ? `mask ${mask.path} has ${mask.bytes / bytesPerToken} tokens, corpus has ${corpus.tokens}`
    : null;
  return problem &&
    `${problem}; ${mask.path} and ${corpus.path} must come from one chat-corpus run, so ` +
      `rebuild both together`;
}

/**
 * Tokenizer identity for a token file, written beside it as `<path>.id`.
 *
 * assertCorpusFitsVocab closes the case where a stale file holds ids the new
 * vocab does not have. It cannot close the rest of the class, because a stale
 * file's ids are all perfectly legal: a same-size or larger vocab passes every
 * range check, and so does a narrower one that flips the file's id width, since
 * the size check is only `% bytesPerToken`, so a 4-byte file read as 2-byte
 * doubles the count and splits each id into a low and a high half. Nothing about an id says
 * which vocab it came from, so this stores the vocab instead.
 *
 * The hash is over the whole exported tokenizer, not just the vocab size, so it
 * also catches the case a size check would miss: same number of tokens,
 * different merges, which retokenizes the same corpus into different ids.
 */
export interface TokenFileId {
  tokenizer: string;
  vocabSize: number;
  bytesPerToken: 2 | 4;
  /**
   * Size of the token file when it was stamped.
   *
   * After the drop above, no writer here can leave a stale stamp beside a file
   * it did not see, so the byte size is not what catches that. What it still
   * catches is a change that came from outside these writers: an external
   * truncation, an interrupted copy, a `.tokens` restored from backup while its
   * `.id` stayed, or an `.id` moved beside a different file.
   */
  bytes: number;
  /**
   * Which half of a `--holdout` split this file is, absent for an unsplit
   * stream. The stamp is otherwise identical before and after a split, so
   * without this a reader could not tell a truncated train part from the whole
   * corpus.
   */
  split?: "train" | "holdout";
}

export type TokenIdVerdict =
  | { status: "ok" }
  | { status: "unstamped" }
  | { status: "mismatch"; message: string };

export function tokenIdPath(tokensPath: string): string {
  return `${tokensPath}.id`;
}

/** SHA-256 over the exported tokenizer, which covers vocab, merges and specials. */
export async function tokenizerFingerprint(data: unknown): Promise<string> {
  const bytes = new TextEncoder().encode(JSON.stringify(data));
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

/** Stamp a token file with the tokenizer that produced it. Call after writing. */
export async function stampTokenFile(
  tokensPath: string,
  tokenizerData: unknown,
  vocabSize: number,
  bytesPerToken: 2 | 4,
  split?: TokenFileId["split"],
): Promise<void> {
  const id: TokenFileId = {
    tokenizer: await tokenizerFingerprint(tokenizerData),
    vocabSize,
    bytesPerToken,
    bytes: await fileSize(tokensPath),
    ...(split ? { split } : {}),
  };
  await writeFileBytes(tokenIdPath(tokensPath), new TextEncoder().encode(JSON.stringify(id)));
}

/**
 * Check a token file against the tokenizer about to read it.
 *
 * Returns "unstamped" for a file written before this existed, which is not an
 * error and not a pass: the check cannot be made, and the caller says so rather
 * than implying the file was verified. Refusing instead would strand every
 * corpus already on disk for a risk that has never been observed to fire, and
 * the flows this guards against (deleting the tokenizer json, changing the vocab
 * constant) leave the stamp in place, so they are caught either way.
 */
export async function checkTokenFileId(
  tokensPath: string,
  tokenizerData: unknown,
  vocabSize: number,
  bytesPerToken: 2 | 4,
): Promise<TokenIdVerdict> {
  const raw = await readFileTextIfPresent(tokenIdPath(tokensPath));
  if (raw === null) return { status: "unstamped" };
  const bad = (message: string): TokenIdVerdict => ({ status: "mismatch", message });
  const rebuild = `Delete it and let this run rebuild it, or point at a file that matches.`;
  let id: TokenFileId;
  try {
    id = JSON.parse(raw) as TokenFileId;
  } catch {
    return bad(
      `${tokenIdPath(tokensPath)} is not readable JSON; delete it and rebuild ${tokensPath}`,
    );
  }
  // JSON.parse("null") and JSON.parse("3") both succeed, and the field reads
  // below would throw out of the function rather than say what is wrong.
  if (
    typeof id !== "object" || id === null ||
    (id.bytesPerToken !== 2 && id.bytesPerToken !== 4)
  ) {
    return bad(
      `${tokenIdPath(tokensPath)} is not readable JSON; delete it and rebuild ${tokensPath}`,
    );
  }
  const bytes = await fileSize(tokensPath);
  if (id.bytes !== bytes) {
    return bad(
      `${tokensPath} is ${bytes} bytes and its stamp was written for ${id.bytes}. Something ` +
        `rewrote or truncated the file without restamping it, so the stamp says nothing about ` +
        `what is in there now. ${rebuild}`,
    );
  }
  // Compared on its own for the message, not for independence: bytesPerToken is
  // a pure function of vocabSize and vocabSize is inside the hash, so a width
  // mismatch already implies a fingerprint mismatch unless tokenBytes itself
  // changed. Checking it first turns "different tokenizer" into the actionable
  // "written 4 bytes, about to be read as 2", which is the failure that doubles
  // the token count and splits each id into a low and a high half, while passing
  // diskTokenSource's `% bytesPerToken`.
  if (id.bytesPerToken !== bytesPerToken) {
    return bad(
      `${tokensPath} was written ${id.bytesPerToken} bytes per token and is about to be ` +
        `read as ${bytesPerToken}, which doubles or halves its token count silently. ${rebuild}`,
    );
  }
  const want = await tokenizerFingerprint(tokenizerData);
  if (id.tokenizer === want) return { status: "ok" };
  const how = id.vocabSize !== vocabSize
    ? `vocab ${id.vocabSize} against the current ${vocabSize}`
    : `the same ${vocabSize} tokens but different merges or specials`;
  return bad(`${tokensPath} was tokenized with a different tokenizer: ${how}. ${rebuild}`);
}

/**
 * Width-only half of the check, for a caller holding a vocab size and no
 * tokenizer. It cannot false-refuse a correct pair, because bytesPerToken is a
 * pure function of the vocab size both sides already agree on.
 */
export async function checkTokenFileWidth(
  tokensPath: string,
  bytesPerToken: 2 | 4,
): Promise<TokenIdVerdict> {
  const raw = await readFileTextIfPresent(tokenIdPath(tokensPath));
  if (raw === null) return { status: "unstamped" };
  const bad = (message: string): TokenIdVerdict => ({ status: "mismatch", message });
  const unreadable = `${tokenIdPath(tokensPath)} is not readable JSON; delete it and rebuild ` +
    `${tokensPath}`;
  let id: Partial<TokenFileId>;
  try {
    id = JSON.parse(raw) as Partial<TokenFileId>;
  } catch {
    return bad(unreadable);
  }
  // A malformed stamp is refused rather than reported as absent, so this does
  // not go quiet on the file its sibling check stops.
  if (typeof id !== "object" || id === null) return bad(unreadable);
  if (id.bytesPerToken !== 2 && id.bytesPerToken !== 4) return bad(unreadable);
  // Free here too, and no tokenizer needed. Nothing in the tree appends to a
  // finished .tokens (openTokenFile truncates and writes front to back, before
  // the stamp), so it cannot false-refuse.
  const bytes = await fileSize(tokensPath);
  if (id.bytes !== bytes) {
    return bad(
      `${tokensPath} is ${bytes} bytes and its stamp was written for ${id.bytes}. Something ` +
        `rewrote or truncated the file without restamping it. Rebuild both.`,
    );
  }
  if (id.bytesPerToken === bytesPerToken) return { status: "ok" };
  return bad(
    `${tokensPath} was written ${id.bytesPerToken} bytes per token and is about to be ` +
      `read as ${bytesPerToken}, which doubles or halves its token count silently. Score against ` +
      `the checkpoint whose vocab the file was built for.`,
  );
}

/** `x.tokens` -> `x.holdout.tokens`: where `--holdout` puts the held-out tail. */
export function holdoutPath(tokensPath: string): string {
  return `${tokensPath.replace(/\.tokens$/, "")}.holdout.tokens`;
}

/**
 * Remove the held-out file split from `tokensPath`, with its stamp and card. Call before
 * rewriting `tokensPath` without a split: the old held-out tokens are then the
 * tail of the new training stream, and their stamp, which only names the
 * tokenizer, would still pass, so `eval-loss` would report the optimistic
 * number the split exists to avoid.
 */
export async function dropHoldout(tokensPath: string): Promise<void> {
  await removeIfPresent(tokenIdPath(holdoutPath(tokensPath)));
  await removeIfPresent(cardPath(holdoutPath(tokensPath)));
  await removeIfPresent(holdoutPath(tokensPath));
}

/** The split a token file's stamp records, or null for an unsplit, unstamped or unreadable one. */
export async function tokenFileSplit(tokensPath: string): Promise<TokenFileId["split"] | null> {
  const raw = await readFileTextIfPresent(tokenIdPath(tokensPath));
  if (raw === null) return null;
  try {
    const id = JSON.parse(raw) as Partial<TokenFileId> | null;
    return id?.split === "train" || id?.split === "holdout" ? id.split : null;
  } catch {
    return null;
  }
}

export interface HoldoutSplit {
  /** Tokens left in the train file. */
  train: number;
  /** Tokens moved to the held-out file. */
  holdout: number;
  /** Whether the cut landed on a document boundary. */
  atBoundary: boolean;
}

/**
 * Move the last `percent`% of a finished token file into `holdoutPath(tokensPath)`
 * and stamp both, so `eval-loss --holdout 1` can score a checkpoint on tokens it
 * never trained on. The tail of the training file itself is text the run has
 * seen, which makes its loss optimistic by construction.
 *
 * The cut moves back to just after the last EOS before it, so no document is
 * split between the files: the held-out half would continue a text the model
 * trained on. It looks back at most one held-out length, so the held-out file
 * holds between `percent`% and twice that. With no boundary in reach (one long
 * document, or text with no <|endoftext|> markers) it cuts mid-document. Either
 * way the two counts sum to the original exactly.
 *
 * The train file's stamp is dropped before anything changes and both stamps are
 * written last, so an interrupted split leaves unstamped files, never a stamp
 * over bytes it did not see. `chunk` exists so a test can cross the scan and
 * copy boundaries with a few tokens.
 */
export async function splitHoldout(
  tokensPath: string,
  percent: number,
  tokenizerData: unknown,
  vocabSize: number,
  eosId: number,
  chunk: number = SCAN_CHUNK,
): Promise<HoldoutSplit> {
  const bpt = tokenBytes(vocabSize);
  const heldPath = holdoutPath(tokensPath);
  await removeIfPresent(tokenIdPath(tokensPath));
  const split = await cutHoldout(tokensPath, heldPath, percent, vocabSize, eosId, chunk);
  await stampTokenFile(tokensPath, tokenizerData, vocabSize, bpt, "train");
  await stampTokenFile(heldPath, tokenizerData, vocabSize, bpt, "holdout");
  return split;
}

/**
 * The cut of `splitHoldout` without the stamps: the tail of `tokensPath` goes to
 * `heldPath` and `tokensPath` is truncated at the cut. `tokenize` runs it on its
 * .part file, so the held-out file arrives with the token file or not at all.
 */
export async function cutHoldout(
  tokensPath: string,
  heldPath: string,
  percent: number,
  vocabSize: number,
  eosId: number,
  chunk: number = SCAN_CHUNK,
): Promise<HoldoutSplit> {
  if (!(percent > 0 && percent < 100)) {
    throw new Error(`holdout percent must be in (0, 100), got ${percent}`);
  }
  const bpt = tokenBytes(vocabSize);
  const src = await diskTokenSource(tokensPath, bpt);
  const total = src.length;
  const held = Math.max(1, Math.round(total * percent / 100));
  const target = total - held;
  let cut = target;
  let atBoundary = false;
  try {
    if (target < 1) {
      throw new Error(`${tokensPath} has ${total} tokens, too few to hold out ${percent}%`);
    }
    // An EOS at index i puts the cut at i + 1, kept within [floor, target] so the
    // train file is never empty and the held-out file at most doubles.
    const floor = Math.max(1, target - held);
    search: for (let end = target; end > floor - 1; end -= chunk) {
      const start = Math.max(floor - 1, end - chunk);
      const w = src.window(start, end - start);
      for (let i = w.length - 1; i >= 0; i--) {
        if (w[i] === eosId) {
          cut = start + i + 1;
          atBoundary = true;
          break search;
        }
      }
    }
    const out = await openTokenFile(heldPath, bpt);
    try {
      for (const { off, len } of chunkSpans(total - cut, chunk)) {
        out.write(src.window(cut + off, len));
      }
    } finally {
      out.close();
    }
  } finally {
    src.close();
  }
  await truncateFile(tokensPath, cut * bpt);
  return { train: cut, holdout: total - cut, atBoundary };
}
