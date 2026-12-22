// The home page's "What this machine can train" report: the job that measures it,
// and its JSON turned into table rows. The numbers are `bench --suite shapes`'s own;
// nothing here estimates.

import type { JobState } from "./jobs.ts";

export const REPORT_COMMAND = "bench";
export const REPORT_ARGV = ["--suite", "shapes", "--json"];

export function isReportJob(j: Pick<JobState, "command" | "argv">): boolean {
  return j.command === REPORT_COMMAND && REPORT_ARGV.every((a) => j.argv.includes(a)) &&
    j.argv[j.argv.indexOf("--suite") + 1] === "shapes";
}

/** The newest report job, whatever its status, or null. */
export function latestReportJob(runs: Iterable<JobState>): JobState | null {
  let best: JobState | null = null;
  for (const r of runs) if (isReportJob(r) && (!best || r.queuedAt > best.queuedAt)) best = r;
  return best;
}

/** First launch: no report job was ever started in this workspace. */
export function shouldAutoStart(runs: Iterable<JobState>, selftest: boolean): boolean {
  return !selftest && latestReportJob(runs) === null;
}

export interface ReportRow {
  id: string;
  label: string;
  params: number;
  seqLen: number;
  batch: number;
  verdict: "fits" | "tight" | "does not fit";
  binding: { name: string; bytes: number; limit: number; limitName: string } | null;
  totalBytes: number;
  measured: { tokPerSec: number; peakBytes: number } | null;
  skipped: string | null;
}

export interface MachineReport {
  device: string;
  limits: { maxStorageBufferBindingSize: number; maxBufferSize: number };
  memoryBytes: number;
  rows: ReportRow[];
}

/** The report from the job's stdout; throws with the reason when it is not one. */
export function parseReport(stdout: string): MachineReport {
  let j: MachineReport;
  try {
    j = JSON.parse(stdout) as MachineReport;
  } catch (e) {
    throw new Error(`the report is not JSON (${(e as Error).message})`);
  }
  if (typeof j?.device !== "string" || !Array.isArray(j.rows) || !(j.memoryBytes > 0)) {
    throw new Error("the report has no device, memory or rows");
  }
  for (const r of j.rows) {
    if (typeof r.id !== "string" || !["fits", "tight", "does not fit"].includes(r.verdict)) {
      throw new Error(`the report has a row without an id or a known verdict`);
    }
    if (r.measured === null && typeof r.skipped !== "string") {
      throw new Error(`row ${r.id} was neither measured nor says why it was skipped`);
    }
  }
  return j;
}

const gib = (n: number) => `${(n / 2 ** 30).toFixed(1)} GiB`;

/** The table cells for one row, in column order. */
export function rowCells(r: ReportRow): {
  shape: string;
  params: string;
  context: string;
  rate: string;
  billion: string;
  memory: string;
  verdict: string;
} {
  const rate = r.measured?.tokPerSec ?? 0;
  return {
    shape: r.label,
    params: `${(r.params / 1e6).toFixed(1)}M`,
    context: `${r.seqLen} x ${r.batch}`,
    rate: r.measured ? `${rate.toFixed(0)} tok/s` : `not measured: ${r.skipped}`,
    // Wall clock for 1B tokens at the measured rate, the unit agents.md plans in.
    billion: r.measured ? `${(1e9 / rate / 86400).toFixed(1)} days` : "",
    memory: `${gib(r.totalBytes)}${r.measured ? "" : " (estimate)"}`,
    verdict: r.binding
      ? `${r.verdict}: ${r.binding.name} needs ${gib(r.binding.bytes)} of ${
        gib(r.binding.limit)
      } (${r.binding.limitName})`
      : r.verdict,
  };
}
