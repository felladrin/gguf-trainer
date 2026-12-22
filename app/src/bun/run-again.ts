// "Run again" from the run manifest beside a job's --out (src/train/manifest.ts).
//
// The entry for this job is the one whose argv, resolved under its tree root,
// is the argv the job ran: a resumed job re-runs its resume, not the original.
// Through it, Run again refuses when a recorded .tokens input no longer matches
// its stamp. A job with no such entry (it predates the manifest, writes no
// --out, a later run has replaced the file, or it read a file from outside its
// folder, which the manifest records by name only) re-queues the argv.json the
// app saved, and says so.

import { existsSync, readFileSync } from "node:fs";
import {
  type FlagSpec,
  manifestPath,
  outputOf,
  parseManifest,
  resolveArgv,
  stampMismatch,
  treeRoot,
} from "../../../src/train/manifest.ts";
import { flagValue } from "../shared/runs.ts";
import type { RunAgainPlan } from "../shared/runs.ts";

export function runAgainPlan(
  job: { command: string; argv: string[] },
  cmd: FlagSpec | undefined,
): RunAgainPlan {
  const saved = (note: string): RunAgainPlan => ({
    ok: true,
    from: "argv.json",
    command: job.command,
    argv: job.argv,
    note,
  });
  const out = cmd ? outputOf(cmd, (name) => flagValue(job.argv, name) ?? undefined) : null;
  if (!cmd || out === null) {
    return saved(
      "This command writes no --out, so it has no run manifest; Run again uses the argv the app saved.",
    );
  }
  const path = manifestPath(out);
  if (!existsSync(path)) {
    return saved(
      `No run manifest at ${path} (the run predates it), so Run again uses the argv the app saved.`,
    );
  }
  let manifest;
  try {
    manifest = parseManifest(readFileSync(path, "utf8"), path);
  } catch (e) {
    return { ok: false, reason: (e as Error).message };
  }
  const same = (a: string[]) =>
    a.length === job.argv.length && a.every((t, i) => t === job.argv[i]);
  const rootOf = (e: (typeof manifest.runs)[number]) =>
    e.external.length === 0 ? treeRoot(e, path) : null;
  const entry = manifest.runs.find((e) => {
    const root = rootOf(e);
    return e.command === job.command && root !== null && same(resolveArgv(cmd, e, root));
  });
  if (!entry) {
    return saved(
      `${path} has no entry that resolves to this run (a later run replaced it, or the run read a ` +
        `file from outside its folder), so Run again uses the argv the app saved.`,
    );
  }
  const mismatch = stampMismatch(entry, rootOf(entry)!);
  if (mismatch !== null) return { ok: false, reason: mismatch };
  return { ok: true, from: "manifest", command: job.command, argv: job.argv, note: null };
}
