// Verifiable rewards shared by GRPO training and held-out evaluation.
//
// A reward is a host function, not a GPU op: it runs between rollout and
// backward. Built-ins read the row's `answer` field. A custom reward is loaded
// from `path/to/file.ts:name` and receives the prompt, completion and whole row.

import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import type { Row } from "../data/parse.ts";

export type RewardFunction = (
  prompt: string,
  completion: string,
  row: Row,
) => number | Promise<number>;

export const BUILTIN_REWARD_NAMES = ["last-number", "boxed", "exact", "substring"] as const;
export type BuiltinRewardName = (typeof BUILTIN_REWARD_NAMES)[number];

function rowLabel(row: Row): string {
  try {
    return JSON.stringify(row).slice(0, 240);
  } catch {
    return "<unprintable row>";
  }
}

function answerText(row: Row, reward: string): string {
  const answer = row.answer;
  if (answer === undefined || answer === null || String(answer).trim() === "") {
    throw new Error(`reward ${reward}: row has no usable answer field: ${rowLabel(row)}`);
  }
  return String(answer).trim();
}

/** The last numeric token, including commas and scientific notation. */
export function lastNumber(text: string): string | null {
  const matches = text.match(/-?\d[\d,]*(?:\.\d+)?(?:[eE][+-]?\d+)?/g);
  return matches && matches.length > 0 ? matches[matches.length - 1] : null;
}

/** Contents of the last balanced \boxed{...} group, or null. */
export function boxedAnswer(text: string): string | null {
  const marker = "\\boxed{";
  const start = text.lastIndexOf(marker);
  if (start < 0) return null;
  const body = start + marker.length;
  let depth = 1;
  for (let i = body; i < text.length; i++) {
    if (text[i] === "{") depth++;
    else if (text[i] === "}") {
      depth--;
      if (depth === 0) return text.slice(body, i).trim();
    }
  }
  return null;
}

function numeric(text: string): number | null {
  const normalized = text.trim().replaceAll(",", "");
  if (normalized === "") return null;
  const value = Number(normalized);
  return Number.isFinite(value) ? value : null;
}

function answersEqual(extracted: string, answer: string): boolean {
  const a = numeric(extracted);
  const b = numeric(answer);
  if (a !== null && b !== null) return a === b;
  return extracted.trim() === answer.trim();
}

function builtin(name: BuiltinRewardName): RewardFunction {
  return (_prompt, completion, row) => {
    const answer = answerText(row, name);
    if (name === "last-number") {
      const found = lastNumber(completion);
      return found !== null && answersEqual(found, answer) ? 1 : 0;
    }
    if (name === "boxed") {
      const found = boxedAnswer(completion);
      return found !== null && answersEqual(found, answer) ? 1 : 0;
    }
    if (name === "exact") return completion.trim() === answer ? 1 : 0;
    return answer.length > 0 && completion.includes(answer) ? 1 : 0;
  };
}

const BUILTINS: Record<BuiltinRewardName, RewardFunction> = {
  "last-number": builtin("last-number"),
  boxed: builtin("boxed"),
  exact: builtin("exact"),
  substring: builtin("substring"),
};

function checked(spec: string, fn: RewardFunction): RewardFunction {
  return async (prompt, completion, row) => {
    let value: number;
    try {
      value = await fn(prompt, completion, row);
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      throw new Error(`reward ${spec} failed for row ${rowLabel(row)}: ${message}`);
    }
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new Error(
        `reward ${spec} returned ${String(value)} for row ${rowLabel(row)}; ` +
          "a reward must be a finite number",
      );
    }
    return value;
  };
}

/**
 * Resolve a built-in name or `path/to/file.ts:name`. Relative custom paths are
 * resolved from the caller's working directory, not from this module's folder.
 */
export async function loadReward(spec: string): Promise<RewardFunction> {
  const name = spec.trim();
  if (BUILTIN_REWARD_NAMES.includes(name as BuiltinRewardName)) {
    return checked(name, BUILTINS[name as BuiltinRewardName]);
  }
  const split = name.lastIndexOf(":");
  if (split <= 0 || split === name.length - 1) {
    throw new Error(
      `reward ${spec}: expected a built-in name or path/to/file.ts:name; ` +
        `built-ins: ${BUILTIN_REWARD_NAMES.join(", ")}`,
    );
  }
  const file = name.slice(0, split);
  const exportName = name.slice(split + 1);
  let module: Record<string, unknown>;
  try {
    const url = file.startsWith("file:") ? file : pathToFileURL(resolve(file)).href;
    module = (await import(url)) as Record<string, unknown>;
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    throw new Error(`cannot load reward ${spec}: ${message}`);
  }
  const fn = module[exportName];
  if (typeof fn !== "function") {
    throw new Error(`reward ${spec}: export ${exportName} is not a function`);
  }
  return checked(name, fn as RewardFunction);
}
