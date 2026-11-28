// The CLI's `help --json` output, as the app reads it.
//
// The app never imports the engine's command modules: it learns every command
// and flag from the JSON the CLI prints, so the form for a new flag appears the
// moment the flag exists. The checks below are strict on purpose. A schema the
// app half-understands would render a form that builds the wrong argv.

export type PathKind = "file-in" | "file-out" | "dir-in" | "dir-out" | "prefix-out";
export type FlagType = "string" | "number" | "boolean";
export type FlagValue = string | number | boolean;

export interface CliFlag {
  name: string;
  type: FlagType;
  describe: string;
  alias: string | null;
  required: boolean;
  default: FlagValue | null;
  choices: string[] | null;
  placeholder: string | null;
  path: PathKind | null;
}

export interface CliCommand {
  name: string;
  summary: string;
  details: string | null;
  examples: string[];
  group: string;
  gpu: boolean;
  flags: CliFlag[];
}

export interface CliSchema {
  bin: string;
  commands: CliCommand[];
}

const PATH_KINDS: PathKind[] = ["file-in", "file-out", "dir-in", "dir-out", "prefix-out"];
const FLAG_TYPES: FlagType[] = ["string", "number", "boolean"];

function fail(where: string, what: string): never {
  throw new Error(`help --json: ${where}: ${what}`);
}

function str(v: unknown, where: string): string {
  if (typeof v !== "string") fail(where, `expected a string, got ${JSON.stringify(v)}`);
  return v;
}

function parseFlag(raw: Record<string, unknown>, where: string): CliFlag {
  const type = raw.type as FlagType;
  if (!FLAG_TYPES.includes(type)) fail(where, `unknown type ${JSON.stringify(raw.type)}`);
  const path = raw.path ?? null;
  if (path !== null && !PATH_KINDS.includes(path as PathKind)) {
    fail(where, `unknown path kind ${JSON.stringify(path)}`);
  }
  const choices = raw.choices ?? null;
  if (
    choices !== null && !(Array.isArray(choices) && choices.every((c) => typeof c === "string"))
  ) {
    fail(where, "choices must be a list of strings");
  }
  const def = raw.default ?? null;
  if (def !== null && !["string", "number", "boolean"].includes(typeof def)) {
    fail(where, `default ${JSON.stringify(def)} is not a string, number or boolean`);
  }
  return {
    name: str(raw.name, where),
    type,
    describe: str(raw.describe, where),
    alias: (raw.alias as string | null) ?? null,
    required: raw.required === true,
    default: def as FlagValue | null,
    choices: choices as string[] | null,
    placeholder: (raw.placeholder as string | null) ?? null,
    path: path as PathKind | null,
  };
}

/** Validate the parsed JSON of `help --json`. Throws, naming the first problem. */
export function parseSchema(json: unknown): CliSchema {
  const root = json as { bin?: unknown; commands?: unknown };
  if (!root || !Array.isArray(root.commands)) fail("root", "no commands list");
  const commands = (root.commands as Record<string, unknown>[]).map((c, i) => {
    const where = `command ${typeof c.name === "string" ? c.name : i}`;
    if (typeof c.gpu !== "boolean") fail(where, "gpu is not declared");
    if (!Array.isArray(c.flags)) fail(where, "no flags list");
    return {
      name: str(c.name, where),
      summary: str(c.summary, where),
      details: (c.details as string | undefined) ?? null,
      examples: Array.isArray(c.examples) ? (c.examples as string[]) : [],
      group: str(c.group, where),
      gpu: c.gpu,
      flags: (c.flags as Record<string, unknown>[]).map((f, j) =>
        parseFlag(f, `${where}, flag ${typeof f.name === "string" ? f.name : j}`)
      ),
    };
  });
  return { bin: str(root.bin, "root"), commands };
}

/** Commands under their `help` headings, both in the order `help` prints them. */
export function groupCommands(s: CliSchema): { group: string; commands: CliCommand[] }[] {
  const groups = new Map<string, CliCommand[]>();
  for (const c of s.commands) groups.set(c.group, [...(groups.get(c.group) ?? []), c]);
  return [...groups].map(([group, commands]) => ({ group, commands }));
}
