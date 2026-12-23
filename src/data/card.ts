// Data cards: what a corpus file is, written beside it as `<file>.card.json`.
//
// Where a corpus came from is gone once the download finishes, and
// docs/design.md ranks data quality above every other lever. `corpus` writes a
// card beside each text part, and `tokenize` one beside the token file that
// carries each input part's card, so a .tokens file answers "what is this"
// without re-deriving it. Every number is read from the files; the license is
// what the dataset's Hub metadata says, or "unknown".

import { createHash } from "node:crypto";
import { openReader, readFileTextIfPresent, writeFileBytes } from "../io.ts";
import { UsageError } from "../cli/args.ts";

export const CARD_FORMAT = 1;
/** Characters of the first document a token card keeps as its sample. */
export const CARD_SAMPLE_CHARS = 500;
const HASH_CHUNK = 8 << 20;

export function cardPath(path: string): string {
  return `${path}.card.json`;
}

/** One dataset a corpus part was drawn from, as `corpus` pulled it. */
export interface CardSource {
  id: string;
  config: string;
  split: string;
  field: string;
  weight: number;
  /** From the Hub's dataset metadata (`cardData.license`), or "unknown". */
  license: string;
  /**
   * The dataset repo's `main` commit on the Hub when the download started, or
   * "unknown". The download is not pinned to it: Parquet comes from the
   * Datasets Server's conversion, which can lag `main`, and the raw-file
   * fallback reads `main`, which can move during a long download.
   */
  hubMainSha: string;
}

export interface TextCard {
  format: typeof CARD_FORMAT;
  kind: "text";
  file: string;
  bytes: number;
  sha256: string;
  docs: number;
  date: string;
  corpus: {
    sources: CardSource[];
    sizeMb: number;
    parts: number;
    part: number;
    seed: number;
    smoke: boolean;
  };
}

export interface TokensCard {
  format: typeof CARD_FORMAT;
  kind: "tokens";
  file: string;
  bytes: number;
  tokens: number;
  docs: number;
  vocabSize: number;
  bytesPerToken: 2 | 4;
  /** The tokenizer fingerprint, copied from the `.tokens.id` stamp. */
  tokenizer: string;
  date: string;
  /** The first document, decoded, up to CARD_SAMPLE_CHARS characters. */
  sample: string;
  /**
   * UTF-8 bytes of the documents' text per token of this file, EOS included: how
   * well the tokenizer fits the text. Not `bytesPerToken`, the width of one id.
   */
  textBytesPerToken: number;
  /** The share of the vocab (0 to 1) that appears in this file at least once. */
  vocabCoverage: number;
  /** How many times each of the tokenizer's special tokens occurs in this file. */
  specialCounts: Record<string, number>;
  /** Documents whose text is an exact copy of an earlier document in this file. */
  duplicateDocs: number;
  /**
   * With `tokenize --holdout`: which half of the split this file is. `bytes`,
   * `tokens`, `docs` and the diagnostics count this file only; a document the cut
   * splits (when `atBoundary` is false) counts whole in both halves.
   */
  split?: { part: "train" | "holdout"; percent: number; atBoundary: boolean };
  /** Each text part, with the card `corpus` wrote for it (null when it has none). */
  inputs: { path: string; bytes: number; sha256: string; card: TextCard | null }[];
}

export type DataCard = TextCard | TokensCard;

/** SHA-256 of a file, read in chunks so a 480 MB part is never held whole. */
export async function fileSha256(path: string): Promise<string> {
  const h = createHash("sha256");
  const r = await openReader(path);
  try {
    for (let off = 0; off < r.size; off += HASH_CHUNK) {
      h.update(r.readAt(off, Math.min(HASH_CHUNK, r.size - off)));
    }
  } finally {
    r.close();
  }
  return h.digest("hex");
}

export async function writeCard(path: string, card: DataCard): Promise<void> {
  await writeFileBytes(
    cardPath(path),
    new TextEncoder().encode(JSON.stringify(card, null, 2) + "\n"),
  );
}

/** The card beside `path`, or null when there is none. A card that is there but
 * unreadable is refused: carrying it forward as "no card" would lose provenance quietly. */
export async function readCard(path: string): Promise<DataCard | null> {
  const p = cardPath(path);
  const raw = await readFileTextIfPresent(p);
  if (raw === null) return null;
  let card: DataCard;
  try {
    card = JSON.parse(raw) as DataCard;
  } catch (e) {
    throw new UsageError(`cannot read data card ${p} (${e}); fix or remove it`);
  }
  if (card?.format !== CARD_FORMAT || (card.kind !== "text" && card.kind !== "tokens")) {
    throw new UsageError(`${p} is not a format ${CARD_FORMAT} data card; fix or remove it`);
  }
  return card;
}
