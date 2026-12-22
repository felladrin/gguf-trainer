// The eval comparison: the `--json` results of finished eval-loss and
// eval-choice jobs, as one row per checkpoint and one column per eval set.
// Pure, so the like-with-like rule is testable without the window.
//
// It reads recorded results and never runs an eval. Two scores share a column
// only when every setting that changes the number is equal (the "set"), so a
// column is always a fair comparison. What cannot be read is returned with its
// reason rather than dropped.

import type { JobState } from "./jobs.ts";

export const EVAL_COMMANDS = new Set(["eval-loss", "eval-choice"]);

export interface EvalScore {
  jobId: string;
  command: "eval-loss" | "eval-choice";
  /** When the job ended: the later of two scores for one checkpoint and set wins. */
  at: number;
  /** The checkpoint file as the eval was given it. */
  model: string;
  /** The step the checkpoint recorded (gguf_trainer.run.step), or null without a run record. */
  step: number | null;
  /** Every setting that changes the number, as one key. */
  set: string;
  /** The set in words, for the column header. */
  setLabel: string;
  /** eval-loss: the mean loss. eval-choice: acc_norm, a fraction. */
  value: number;
  higherIsBetter: boolean;
}

export type ScoreRead =
  | { ok: true; score: EvalScore }
  | { ok: false; jobId: string; command: string; at: number; reason: string };

const base = (p: string) => p.split(/[\\/]/).filter(Boolean).pop() ?? p;

function field<T extends "string" | "number">(
  doc: Record<string, unknown>,
  name: string,
  type: T,
): T extends "string" ? string : number {
  const v = doc[name];
  if (typeof v !== type || (type === "number" && !Number.isFinite(v))) {
    throw new Error(`its ${name} is ${JSON.stringify(v)}, not a ${type}`);
  }
  return v as never;
}

function stepOf(doc: Record<string, unknown>): number | null {
  // Documents written before the step field existed have none; that is the same
  // as a checkpoint without a run record: the step is unknown.
  if (doc.step === undefined || doc.step === null) return null;
  return field(doc, "step", "number");
}

/**
 * The score a finished job recorded, its reason when it has none, or null when
 * the job is not an eval at all.
 */
export function scoreFromJob(job: JobState, stdout: string[]): ScoreRead | null {
  if (!EVAL_COMMANDS.has(job.command)) return null;
  const at = job.endedAt ?? job.queuedAt;
  const refuse = (reason: string): ScoreRead => ({
    ok: false,
    jobId: job.id,
    command: job.command,
    at,
    reason,
  });
  if (job.status !== "succeeded") return refuse(`it ${job.status}, so it has no result`);
  if (!job.argv.includes("--json")) {
    return refuse(
      "it ran without --json, so it printed no result to read; run it again with --json",
    );
  }
  let doc: Record<string, unknown>;
  try {
    const parsed = JSON.parse(stdout.join("\n"));
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
      throw new Error("not an object");
    }
    doc = parsed as Record<string, unknown>;
  } catch (e) {
    return refuse(`its output is not one JSON document (${(e as Error).message})`);
  }
  try {
    const model = field(doc, "model", "string");
    const step = stepOf(doc);
    if (job.command === "eval-loss") {
      const data = field(doc, "data", "string");
      const holdout = field(doc, "holdout", "number");
      const windows = field(doc, "windows", "number");
      const seqLen = field(doc, "seqLen", "number");
      const seed = field(doc, "seed", "number");
      // The region's size: a rebuilt token file under the same name samples
      // other windows, so it is a different set. --loss-chunk is left out: it
      // changes the memory, not the number.
      const scoredTokens = field(doc, "scoredTokens", "number");
      const loss = field(doc, "loss", "number");
      return {
        ok: true,
        score: {
          jobId: job.id,
          command: "eval-loss",
          at,
          model,
          step,
          set: JSON.stringify(["eval-loss", data, holdout, windows, seqLen, seed, scoredTokens]),
          setLabel: `loss on ${base(data)} (${
            holdout >= 1 ? "whole file" : `last ${+(holdout * 100).toFixed(2)}%`
          }, ${windows} x ${seqLen}, seed ${seed})`,
          value: loss,
          higherIsBetter: false,
        },
      };
    }
    const task = field(doc, "task", "string");
    const shots = field(doc, "shots", "number");
    const limit = field(doc, "limit", "number");
    // The items actually scored: the same --limit on a revised dataset is another set.
    const items = field(doc, "items", "number");
    const accNorm = field(doc, "accNorm", "number");
    return {
      ok: true,
      score: {
        jobId: job.id,
        command: "eval-choice",
        at,
        model,
        step,
        set: JSON.stringify(["eval-choice", task, shots, limit, items]),
        setLabel: `${task} acc_norm (${shots}-shot, ${items} items${limit ? "" : ", whole set"})`,
        value: accNorm,
        higherIsBetter: true,
      },
    };
  } catch (e) {
    return refuse(`its result is not the expected shape: ${(e as Error).message}`);
  }
}

export interface CompareSet {
  key: string;
  label: string;
  command: EvalScore["command"];
  higherIsBetter: boolean;
  /** How many rows have a score in this set. */
  scored: number;
  /** The best value in the column. */
  best: number;
}

export interface CompareRow {
  model: string;
  step: number | null;
  /** Set key to the score shown for this checkpoint. */
  cells: Record<string, EvalScore>;
}

export interface Comparison {
  sets: CompareSet[];
  rows: CompareRow[];
  /** Scores hidden because the same checkpoint was scored on the same set again later. */
  replaced: number;
  /** Two or more checkpoints, and no set that scores more than one of them. */
  noCommonSet: boolean;
}

export function compareScores(scores: EvalScore[]): Comparison {
  const rows = new Map<string, CompareRow>();
  let replaced = 0;
  for (const s of [...scores].sort((a, b) => a.at - b.at)) {
    // Without a recorded step, two scores of one file may be two different
    // checkpoints (--out is overwritten at every save), so they are never merged.
    const id = s.step === null ? `${s.model}\0?${s.jobId}` : `${s.model}\0${s.step}`;
    const row = rows.get(id) ?? { model: s.model, step: s.step, cells: {} };
    if (row.cells[s.set]) replaced++;
    row.cells[s.set] = s;
    rows.set(id, row);
  }
  const ordered = [...rows.values()].sort((a, b) =>
    a.model !== b.model
      ? (a.model < b.model ? -1 : 1)
      : a.step === b.step
      ? 0
      : a.step === null
      ? 1
      : b.step === null
      ? -1
      : a.step - b.step
  );
  const sets = new Map<string, CompareSet>();
  for (const r of ordered) {
    for (const s of Object.values(r.cells)) {
      const set = sets.get(s.set);
      if (!set) {
        sets.set(s.set, {
          key: s.set,
          label: s.setLabel,
          command: s.command,
          higherIsBetter: s.higherIsBetter,
          scored: 1,
          best: s.value,
        });
      } else {
        set.scored++;
        set.best = set.higherIsBetter ? Math.max(set.best, s.value) : Math.min(set.best, s.value);
      }
    }
  }
  const list = [...sets.values()].sort((a, b) =>
    a.command !== b.command ? (a.command === "eval-loss" ? -1 : 1) : b.scored - a.scored
  );
  return {
    sets: list,
    rows: ordered,
    replaced,
    noCommonSet: ordered.length > 1 && list.every((s) => s.scored < 2),
  };
}

export interface TrendLine {
  model: string;
  points: { step: number; value: number }[];
}

/** One line per checkpoint file over its recorded steps, for one set. Scores without a step have no place on it. */
export function trend(c: Comparison, setKey: string): TrendLine[] {
  const lines = new Map<string, TrendLine>();
  for (const r of c.rows) {
    const s = r.cells[setKey];
    if (!s || r.step === null) continue;
    const line = lines.get(r.model) ?? { model: r.model, points: [] };
    line.points.push({ step: r.step, value: s.value });
    lines.set(r.model, line);
  }
  return [...lines.values()];
}
