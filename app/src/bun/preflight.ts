// A guide's dry run (#217): before a Train or Fine-tune step queues its run, the
// same argv runs with `--dry-run --json` as a quick query, and the window shows
// its checks beside the step's Run button.
//
// It passes this machine's newest successful report as --bench-report, so the
// dry run takes the adapter's limits from it and opens no GPU adapter while a
// training run may hold the GPU. With no report yet, the dry run opens one to
// read them. It also passes the run manifests of the app's finished training
// runs as --rate-from, so the ETA can come from this machine's own runs.

import { manifestPath } from "../../../src/train/manifest.ts";
import { type PathOps, resolveArgvPaths } from "../shared/argv.ts";
import type { JobState } from "../shared/jobs.ts";
import { isReportJob } from "../shared/machine-report.ts";
import type { PreflightResult } from "../shared/rpc.ts";
import type { CliCommand } from "../shared/schema.ts";

export const PREFLIGHT_COMMANDS = ["pretrain", "finetune"];

interface Ops extends PathOps {
  dirname(p: string): string;
  basename(p: string): string;
}

/** The newest succeeded `bench --suite shapes --json` job's stdout file, or null. */
export function reportFile(runs: JobState[], runsDir: string, ops: Ops): string | null {
  const done = runs.filter((r) => isReportJob(r) && r.status === "succeeded")
    .sort((a, b) => b.queuedAt - a.queuedAt)[0];
  if (!done) return null;
  const file = ops.join(ops.join(runsDir, done.id), "log.out");
  return ops.exists(file) ? file : null;
}

/**
 * The manifests of the app's training runs that have ended, one per output, that
 * exist on disk. A path with a comma cannot ride in the comma-separated flag, so it
 * is left out.
 */
export function rateManifests(runs: JobState[], ops: Ops): string[] {
  const found = new Set<string>();
  for (const r of runs) {
    if (!PREFLIGHT_COMMANDS.includes(r.command)) continue;
    if (r.status === "queued" || r.status === "running") continue;
    const out = r.paths.find((p) => p.flag === "out")?.value;
    if (!out) continue;
    const m = manifestPath(out);
    if (!m.includes(",") && ops.exists(m)) found.add(m);
  }
  return [...found].sort();
}

/**
 * The dry run's argv: the step's argv with its paths resolved as the job runner
 * resolves them, then the report and the manifests. The runner makes an output's
 * folder only when the job starts, and the dry run's disk check fails on a folder
 * that does not exist yet, so a missing --out folder is replaced by its nearest
 * existing parent: the free space there is the space the run will write into.
 */
export function preflightArgs(
  cmd: CliCommand,
  argv: string[],
  where: { workspace: string; cwd: string; report: string | null; manifests: string[] },
  ops: Ops,
): string[] {
  const resolved = resolveArgvPaths(cmd, argv, where, ops).argv;
  for (let i = 0; i < resolved.length - 1; i++) {
    if (resolved[i] !== "--out" || !ops.isAbsolute(resolved[i + 1])) continue;
    let dir = ops.dirname(resolved[i + 1]);
    while (!ops.exists(dir) && ops.dirname(dir) !== dir) dir = ops.dirname(dir);
    if (dir !== ops.dirname(resolved[i + 1])) {
      resolved[i + 1] = ops.join(dir, ops.basename(resolved[i + 1]));
    }
  }
  return [
    cmd.name,
    ...resolved,
    "--dry-run",
    "--json",
    ...(where.report ? ["--bench-report", where.report] : []),
    ...(where.manifests.length > 0 ? ["--rate-from", where.manifests.join(",")] : []),
  ];
}

/** The dry run's `{"type":"preflight"}` line, or why there is none. */
export function parsePreflight(
  r: { code: number | null; stdout: string; stderr: string },
): PreflightResult {
  for (const line of r.stdout.split("\n").reverse()) {
    if (!line.startsWith("{")) continue;
    try {
      const j = JSON.parse(line);
      if (j?.type === "preflight" && Array.isArray(j.checks)) {
        return { ok: j.ok === true, checks: j.checks };
      }
    } catch {
      // Not the result line: keep looking.
    }
  }
  const err = r.stderr.trim().split("\n").filter((l) => l.startsWith("error:")).at(-1);
  return { error: err ?? `the dry run printed no checks (exit ${r.code})` };
}
