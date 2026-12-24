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
import { latestReportJob } from "../shared/machine-report.ts";
import { parsePreflight, type PreflightResult } from "../shared/preflight.ts";
import type { CliCommand } from "../shared/schema.ts";

export const PREFLIGHT_COMMANDS = ["pretrain", "finetune"];

interface Ops extends PathOps {
  dirname(p: string): string;
  basename(p: string): string;
}

/** The newest succeeded `bench --suite shapes --json` job's stdout file, or null. */
export function reportFile(runs: JobState[], runsDir: string, ops: Ops): string | null {
  const done = latestReportJob(runs.filter((r) => r.status === "succeeded"));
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

/** What a dry run printed. */
export interface DryRunOutput {
  code: number | null;
  stdout: string;
  stderr: string;
}

/** A dry run's process, as far as latestOnly needs it (a Bun.spawn subprocess). */
export interface DryRunChild {
  stdout: ReadableStream<Uint8Array>;
  stderr: ReadableStream<Uint8Array>;
  exited: Promise<number | null>;
  kill(): void;
}

/** The dry runs of the window's requests, one request at a time. */
export interface DryRuns {
  /**
   * A new request: ends the older request's dry run. Every run of the returned
   * function belongs to this request, so the second run `dryRun` may make is not a
   * newer request that would end the dry run of one that came in between.
   */
  request(): (args: string[]) => Promise<DryRunOutput>;
  /** Ends the dry run in progress and any still starting (the app quits). */
  stop(): void;
}

/**
 * Runs one dry run at a time. A newer request ends the older one, whose answer the
 * window drops anyway, and a dry run still going after `ms` is ended: the window
 * stops waiting at its request limit, and an adapter open can hang. Without this,
 * each field change could leave one more process running.
 */
export function latestOnly(
  spawn: (args: string[]) => Promise<DryRunChild>,
  ms: number,
): DryRuns {
  let latest = 0;
  let current: DryRunChild | null = null;
  const run = (mine: number) => async (args: string[]): Promise<DryRunOutput> => {
    // A newer request came (or the app quits), so this answer is dropped: start nothing.
    if (mine !== latest) return { code: null, stdout: "", stderr: "" };
    const child = await spawn(args);
    // A newer request came while this one was starting.
    if (mine !== latest) child.kill();
    else current = child;
    let late = false;
    const timer = setTimeout(() => {
      late = true;
      child.kill();
    }, ms);
    try {
      const [stdout, stderr, code] = await Promise.all([
        new Response(child.stdout).text(),
        new Response(child.stderr).text(),
        child.exited,
      ]);
      const stopped = late
        ? `\nerror: the dry run took over ${ms / 1000} s, so it was stopped`
        : "";
      return { code, stdout, stderr: stderr + stopped };
    } finally {
      clearTimeout(timer);
      if (current === child) current = null;
    }
  };
  const stop = () => {
    latest++;
    current?.kill();
  };
  return {
    request() {
      stop();
      return run(latest);
    },
    stop,
  };
}

/**
 * The dry run, with this machine's report when there is one. The CLI checks the
 * buffers and the memory against the report's limits, so a report it cannot use
 * would leave those checks out. Then the dry run runs again without the report,
 * opening the adapter as it does before the first report, and the report's
 * problem becomes a note.
 */
export async function dryRun(
  argsWith: (report: string | null) => string[],
  report: string | null,
  run: (args: string[]) => Promise<DryRunOutput>,
): Promise<PreflightResult> {
  const first = parsePreflight(await run(argsWith(report)));
  const bad = "checks" in first
    ? first.checks.find((c) => c.name === "bench-report" && c.status === "FAIL")
    : undefined;
  if (!report || !bad) return first;
  const again = parsePreflight(await run(argsWith(null)));
  if (!("checks" in again)) return again;
  const note = `${bad.detail}; the checks opened the GPU adapter instead`;
  return {
    ...again,
    checks: [...again.checks, { name: "bench-report", status: "WARN", detail: note }],
  };
}
