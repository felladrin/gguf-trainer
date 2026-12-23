// A guide step's dry run (#217), as the window shows it beside the step's Run
// button: the `{"type":"preflight"}` object `pretrain --dry-run --json` prints.

/** One `preflight <check>` line of a dry run (src/train/preflight.ts). */
export interface PreflightCheck {
  name: string;
  status: "PASS" | "WARN" | "FAIL" | "INFO";
  detail: string;
  fix?: string;
}

/** A guide step's dry run: its checks, or why it printed none. */
export type PreflightResult = { ok: boolean; checks: PreflightCheck[] } | { error: string };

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

/**
 * What the step shows: a FAIL with its fix blocks Run, a WARN is a note, the
 * passing checks are a list, and the plan line comes last. A dry run that printed
 * no checks blocks nothing: the run's own error will say what is wrong.
 */
export function preflightView(r: PreflightResult): {
  blocked: boolean;
  fails: string[];
  warns: string[];
  passes: string[];
  plan: string | null;
  error: string | null;
} {
  if ("error" in r) {
    return { blocked: false, fails: [], warns: [], passes: [], plan: null, error: r.error };
  }
  const line = (c: PreflightCheck) => `${c.name}: ${c.detail}`;
  const rest = r.checks.filter((c) => c.name !== "plan");
  const fails = rest.filter((c) => c.status === "FAIL")
    .map((c) => `${line(c)}. Fix: ${c.fix ?? "change what the message names"}.`);
  return {
    blocked: fails.length > 0,
    fails,
    warns: rest.filter((c) => c.status === "WARN").map(line),
    passes: rest.filter((c) => c.status === "PASS" || c.status === "INFO")
      .map((c) => `${c.status === "PASS" ? "✓" : "·"} ${line(c)}`),
    plan: r.checks.find((c) => c.name === "plan")?.detail ?? null,
    error: null,
  };
}
