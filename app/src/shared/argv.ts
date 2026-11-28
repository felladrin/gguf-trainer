// From form values to the argv a job runs with. An argv, never a shell string:
// each value is one element, so nothing is quoted and nothing is expanded.

import type { CliCommand, CliFlag, PathKind } from "./schema.ts";

/**
 * What a form holds for each flag: text for string and number fields (exactly
 * as typed), a boolean for a checkbox. A flag missing from the map was never
 * touched and takes its default.
 */
export type FormValues = Record<string, string | boolean>;

function isDefault(flag: CliFlag, value: string | boolean): boolean {
  if (flag.type === "boolean") return value === (flag.default === true);
  const text = String(value).trim();
  if (text === "") return true;
  if (flag.default === null) return false;
  if (flag.type === "number") return Number(text) === Number(flag.default);
  return text === String(flag.default);
}

/**
 * The flags a form sets, as argv after the command name. A flag left at its
 * default is omitted, so the CLI's own default applies and the command line
 * stays short. An empty text field counts as left alone: a required flag left
 * empty is omitted too, and the CLI reports it by name.
 */
export function buildArgv(command: CliCommand, values: FormValues): string[] {
  const known = new Set(command.flags.map((f) => f.name));
  for (const name of Object.keys(values)) {
    if (!known.has(name)) throw new Error(`${command.name} has no flag --${name}`);
  }
  const argv: string[] = [];
  for (const flag of command.flags) {
    if (!(flag.name in values)) continue;
    const value = values[flag.name];
    if (flag.type === "boolean") {
      if (typeof value !== "boolean") {
        throw new Error(`--${flag.name} is a boolean, got ${JSON.stringify(value)}`);
      }
      if (!isDefault(flag, value)) argv.push(value ? `--${flag.name}` : `--no-${flag.name}`);
      continue;
    }
    if (typeof value !== "string") {
      throw new Error(`--${flag.name} takes text, got ${JSON.stringify(value)}`);
    }
    if (!isDefault(flag, value)) argv.push(`--${flag.name}`, value.trim());
  }
  return argv;
}

/** The path operations resolution needs, passed in so this stays testable. */
export interface PathOps {
  isAbsolute(p: string): boolean;
  join(a: string, b: string): string;
  exists(p: string): boolean;
}

export interface ResolvedPath {
  flag: string;
  kind: PathKind;
  value: string;
  /** True when the flag was not in the argv and this is its default, under the cwd. */
  fromDefault: boolean;
}

/** Placeholders like `PATH[,PATH]` take a comma-separated list of paths. */
const isList = (f: CliFlag) => (f.placeholder ?? "").includes(",");

function resolveOne(kind: PathKind, p: string, base: string, ops: PathOps): string {
  if (p === "" || ops.isAbsolute(p)) return p;
  const candidate = ops.join(base, p);
  // An input that does not exist under the base is passed through unchanged:
  // `--data` also takes a Hugging Face dataset id, which looks like a relative
  // path, and a real typo still fails in the CLI with the path it was given.
  if (kind.endsWith("-in") && !ops.exists(candidate)) return p;
  return candidate;
}

/**
 * Resolve the relative path values in an argv against the workspace folder, so
 * the job gets absolute paths and its own working folder does not change where
 * anything lands. Path flags left at their default are listed too, resolved
 * against the job's cwd, which is where the CLI will put them.
 */
export function resolveArgvPaths(
  command: CliCommand,
  argv: string[],
  where: { workspace: string; cwd: string },
  ops: PathOps,
): { argv: string[]; paths: ResolvedPath[] } {
  const byName = new Map(command.flags.map((f) => [f.name, f]));
  const out = [...argv];
  const paths: ResolvedPath[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < out.length; i++) {
    if (!out[i].startsWith("--")) continue;
    const flag = byName.get(out[i].slice(2));
    if (!flag || flag.type !== "string") continue;
    const at = ++i;
    if (!flag.path || at >= out.length) continue;
    const kind = flag.path;
    const parts = isList(flag) ? out[at].split(",") : [out[at]];
    out[at] = parts.map((p) => resolveOne(kind, p.trim(), where.workspace, ops)).join(",");
    paths.push({ flag: flag.name, kind, value: out[at], fromDefault: false });
    seen.add(flag.name);
  }
  for (const flag of command.flags) {
    if (!flag.path || seen.has(flag.name) || typeof flag.default !== "string") continue;
    const value = ops.isAbsolute(flag.default) ? flag.default : ops.join(where.cwd, flag.default);
    paths.push({ flag: flag.name, kind: flag.path, value, fromDefault: true });
  }
  return { argv: out, paths };
}

/** A command line for people to read. Display only: jobs never run through a shell. */
export function displayCommand(bin: string, command: string, argv: string[]): string {
  const show = (a: string) => (/^[\w@%+=:,./-]+$/.test(a) ? a : JSON.stringify(a));
  // The program name is printed as given: it may be two words, like "bun cli.ts".
  return [bin, ...[command, ...argv].map(show)].join(" ");
}
