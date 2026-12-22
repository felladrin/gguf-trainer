// `--json`: stdout carries exactly one JSON document, so a caller can parse it
// rather than scrape prose. The prose a command prints while it works (progress,
// checks) still matters to a person watching, so it moves to stderr for the run
// instead of being dropped. Training is the exception: it runs for minutes, so
// it writes JSON Lines as it goes (withJsonLines).

import process from "node:process";
import { format } from "node:util";
import type { Flag } from "./args.ts";

/** Run `body` with console.log on stderr when `json` is set, restoring it after. */
export async function withJsonOutput(json: boolean, body: () => Promise<void>): Promise<void> {
  if (!json) return body();
  const log = console.log;
  console.log = console.error;
  try {
    await body();
  } finally {
    console.log = log;
  }
}

/** The one document, on stdout whatever console.log points at. */
export function writeJson(doc: unknown): void {
  process.stdout.write(`${JSON.stringify(doc, null, 2)}\n`);
}

/**
 * A training run's `--json`: the run goes on for minutes, so stdout carries one
 * JSON object per line (JSON Lines) instead of one document. Every line the run
 * prints still goes to stderr as text; a line `toObject` recognizes (a step or
 * a checkpoint) is also written to stdout as its object.
 */
export async function withJsonLines(
  json: boolean,
  toObject: (line: string) => object | null,
  body: () => Promise<void>,
): Promise<void> {
  if (!json) return body();
  const log = console.log;
  console.log = (...args: unknown[]) => {
    console.error(...args);
    const obj = toObject(format(...args));
    if (obj) writeJsonLine(obj);
  };
  try {
    await body();
  } finally {
    console.log = log;
  }
}

/** One object on one stdout line. */
export function writeJsonLine(doc: unknown): void {
  process.stdout.write(`${JSON.stringify(doc)}\n`);
}

/** The `--json` flag, worded the same on every command that has it. */
export const JSON_FLAG: Flag = {
  name: "json",
  type: "boolean",
  describe: "print the result as one JSON document on stdout; progress goes to stderr",
};
