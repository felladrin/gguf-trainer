// The Models page: every .gguf the workspace holds, with what `inspect --json`
// says about it and the run that wrote it. Pure: the scan itself is in
// app/src/bun/models.ts, and this is what the window makes of its result.

import { flagValue, stepFromCheckpointPath } from "./runs.ts";

/** What a `<file>.run.json` beside a model says about the command that wrote it last. */
export type ManifestRead =
  | { command: string; date: string; entries: number }
  | { error: string };

export interface ModelFile {
  path: string;
  bytes: number;
  modifiedAt: number;
  /** Null when the file has no `<file>.run.json` beside it. */
  manifest: ManifestRead | null;
}

export interface ModelGroup {
  file: ModelFile;
  /** `--keep-checkpoints` step files of `file`, the highest step first. */
  steps: (ModelFile & { step: number })[];
  /** The newest modification in the group, which orders the list. */
  modifiedAt: number;
}

/**
 * One row per file, newest first, with each `<stem>-step<N>.gguf` folded under
 * its `<stem>.gguf` when that file is listed too, as the run page pairs them. A
 * step file whose canonical file is gone keeps a row of its own.
 */
export function groupModels(files: ModelFile[]): ModelGroup[] {
  const byPath = new Map(files.map((f) => [f.path, f]));
  const groups = new Map<string, ModelGroup>();
  const parentOf = (f: ModelFile) => {
    const m = /^(.*)-step[0-9]+\.gguf$/.exec(f.path);
    const parent = m ? byPath.get(`${m[1]}.gguf`) : undefined;
    const step = parent ? stepFromCheckpointPath(parent.path, f.path) : null;
    return parent && step !== null ? { parent, step } : null;
  };
  for (const f of files) {
    if (!parentOf(f)) groups.set(f.path, { file: f, steps: [], modifiedAt: f.modifiedAt });
  }
  for (const f of files) {
    const p = parentOf(f);
    if (!p) continue;
    const g = groups.get(p.parent.path)!;
    g.steps.push({ ...f, step: p.step });
    g.modifiedAt = Math.max(g.modifiedAt, f.modifiedAt);
  }
  for (const g of groups.values()) g.steps.sort((a, b) => b.step - a.step);
  return [...groups.values()].sort((a, b) =>
    b.modifiedAt - a.modifiedAt || a.file.path.localeCompare(b.file.path)
  );
}

export interface ModelFacts {
  /** Null when this build has no architecture for the file. */
  architecture: string | null;
  parameters: number;
  /** The run record's step, and its --steps, when the file carries a record. */
  step: number | null;
  steps: number | null;
}

/** The fields the Models page shows, from `inspect --json`'s stdout. */
export function modelFacts(stdout: string): ModelFacts {
  const j = JSON.parse(stdout) as {
    architecture?: string;
    parameterCount: number;
    metadata?: Record<string, unknown>;
  };
  if (typeof j.parameterCount !== "number") throw new Error("inspect gave no parameterCount");
  const num = (key: string) => {
    const v = j.metadata?.[key];
    return typeof v === "number" ? v : null;
  };
  return {
    architecture: j.architecture ?? null,
    parameters: j.parameterCount,
    step: num("gguf_trainer.run.step"),
    steps: num("gguf_trainer.run.steps"),
  };
}

/**
 * The newest run the app knows that wrote `path` as its `--out` (job argv
 * holds resolved paths), of `command` when the manifest names one. Null when
 * the app has no such run any more.
 */
export function runForModel(
  path: string,
  command: string | null,
  runs: Iterable<{ id: string; command: string; argv: string[]; queuedAt: number }>,
): string | null {
  const wrote = [...runs]
    .filter((r) => flagValue(r.argv, "out") === path)
    .sort((a, b) => b.queuedAt - a.queuedAt);
  return wrote.find((r) => command === null || r.command === command)?.id ?? null;
}
