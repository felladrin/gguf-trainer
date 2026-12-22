// The prompt battery (`battery --json`) as the app starts and reads it: one job over the
// checkpoints a person picked, queued like every other GPU job, whose stdout is the record.

export const BATTERY_COMMAND = "battery";

/** The argv for a battery over these checkpoints, in this column order. */
export function batteryArgv(paths: string[]): string[] {
  if (paths.length === 0) throw new Error("pick at least one checkpoint");
  // --models is comma-separated, so a comma inside a path would split it in two.
  const comma = paths.find((p) => p.includes(","));
  if (comma) throw new Error(`${comma} has a comma in its path, which --models cannot take`);
  return ["--models", paths.join(","), "--json"];
}

/** A battery job whose output the app can read: it asked for --json. */
export const readsAsBattery = (j: { command: string; argv: string[] }) =>
  j.command === BATTERY_COMMAND && j.argv.includes("--json");

export interface BatteryReport {
  prompts: string[];
  maxTokens: number;
  sampler: { temperature: number; seed: number; repeatPenalty: number };
  checkpoints: { path: string; step: number | null; completions: string[] }[];
}

/** Parse a battery's stdout, refusing anything that would not line up as a table. */
export function parseBatteryReport(stdout: string): BatteryReport {
  let r: BatteryReport;
  try {
    r = JSON.parse(stdout) as BatteryReport;
  } catch (e) {
    throw new Error(`the output is not JSON: ${(e as Error).message}`);
  }
  const strings = (x: unknown) => Array.isArray(x) && x.every((s) => typeof s === "string");
  if (!strings(r?.prompts) || r.prompts.length === 0) throw new Error("it has no prompts");
  if (typeof r.sampler?.temperature !== "number") throw new Error("it has no sampler");
  if (!Array.isArray(r.checkpoints) || r.checkpoints.length === 0) {
    throw new Error("it has no checkpoints");
  }
  for (const c of r.checkpoints) {
    if (typeof c?.path !== "string") throw new Error("a checkpoint has no path");
    if (!strings(c.completions) || c.completions.length !== r.prompts.length) {
      throw new Error(`${c.path} has a completion count that does not match the prompts`);
    }
  }
  return r;
}

/** Column headings: the file name, and the step it recorded when there is one. */
export function batteryHeadings(r: BatteryReport): string[] {
  return r.checkpoints.map((c) => {
    const name = c.path.split(/[\\/]/).at(-1) ?? c.path;
    return c.step === null ? name : `${name} (step ${c.step})`;
  });
}

/** How it decoded, in a line: greedy, or the temperature and seed that reproduce it. */
export function batteryDecoding(r: BatteryReport): string {
  const s = r.sampler;
  const how = s.temperature > 0 ? `temperature ${s.temperature}, seed ${s.seed}` : "greedy";
  return `${r.prompts.length} prompts, ${how}, repeat penalty ${s.repeatPenalty}, ` +
    `up to ${r.maxTokens} tokens each`;
}
