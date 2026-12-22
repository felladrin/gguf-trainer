// `--json`: stdout carries exactly one JSON document, so a caller can parse it
// rather than scrape prose. The prose a command prints while it works (progress,
// checks) still matters to a person watching, so it moves to stderr for the run
// instead of being dropped.

import process from "node:process";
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

/** The `--json` flag, worded the same on every command that has it. */
export const JSON_FLAG: Flag = {
  name: "json",
  type: "boolean",
  describe: "print the result as one JSON document on stdout; progress goes to stderr",
};
