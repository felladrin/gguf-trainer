// Flag parsing, validation and help, shared by every subcommand.
//
// Written for an agent as much as for a person: every flag carries its own
// description and default, `--help` renders them, `--json` dumps the same thing
// as a machine-readable schema, and every error names the flag it is about and
// suggests the closest valid spelling. A caller should never have to read the
// source to find out what an argument is called.

export type FlagType = "string" | "number" | "boolean";

/**
 * What a path flag names, so a UI can offer the right picker: an existing file
 * or folder to read, or a file, folder or filename prefix to write. A flag that
 * also takes something else (a Hugging Face dataset id) still declares the path
 * kind; the value stays free text.
 */
export type PathKind = "file-in" | "file-out" | "dir-in" | "dir-out" | "prefix-out";

/** The headings `help` groups commands under, in the order they print. */
export type CommandGroup =
  | "prepare data"
  | "train"
  | "evaluate"
  | "ship a model"
  | "check the install";

export interface Flag {
  name: string; // kebab-case, e.g. "seq-len"
  type: FlagType;
  describe: string;
  alias?: string; // single letter, e.g. "o"
  required?: boolean;
  default?: string | number | boolean;
  placeholder?: string; // shown in help, e.g. "PATH"
  choices?: string[];
  path?: PathKind;
  /**
   * The flag imports any value outside this list as a module, so its top-level
   * code runs. `rerun` accepts only these values from a manifest.
   */
  loadsCode?: readonly string[];
}

export interface Command {
  name: string;
  summary: string; // one line, shown in the command list
  details?: string; // paragraphs shown under `<cmd> --help`
  examples?: string[];
  group: CommandGroup;
  /** Needs a GPU adapter. A caller running jobs side by side runs these one at a time. */
  gpu: boolean;
  flags: Flag[];
  run: (v: Values) => Promise<void> | void;
}

export class UsageError extends Error {}

/**
 * A `.catch` handler that turns a file-system failure (missing, unreadable, a
 * directory) into a UsageError with `message`, exit 1, and rethrows anything
 * else. A file that opens but does not parse is a runtime failure, exit 2, and
 * a blanket catch would report it as a bad flag.
 */
export function unreadable(message: string): (e: unknown) => never {
  return (e) => {
    if (typeof (e as { code?: unknown })?.code === "string") throw new UsageError(message);
    throw e;
  };
}

/** Parsed flag values, typed by the command's own spec. */
export class Values {
  private readonly v: Map<string, string | number | boolean>;
  /** Flags the caller actually passed, as opposed to defaults filled in. */
  private readonly explicit: Set<string>;

  /** The names the command's spec declares, or null for a hand-built Values with no spec to check against. */
  private readonly declared: Set<string> | null;

  // Assigned in the body rather than declared as parameter properties: those do
  // not survive Node's type-stripping, and this file runs there too.
  constructor(
    v: Map<string, string | number | boolean>,
    explicit: Set<string> = new Set(),
    declared?: Iterable<string>,
  ) {
    this.v = v;
    this.explicit = explicit;
    this.declared = declared ? new Set(declared) : null;
  }

  // An accessor naming a flag the spec does not declare is a bug in the
  // command, not a bad input from the user, so it is a plain Error, not a
  // UsageError: no default or `false` may quietly stand in for a typo.
  private assertDeclared(name: string): void {
    if (this.declared && !this.declared.has(name)) {
      throw new Error(`no declared flag --${name}`);
    }
  }

  /**
   * True only when the caller passed this flag. `has` cannot answer that: a
   * flag with a default is always present, so "did they ask for it" needs its
   * own question (it is what tells an arch-owned flag apart from a default).
   */
  given(name: string): boolean {
    this.assertDeclared(name);
    return this.explicit.has(name);
  }

  str(name: string): string {
    this.assertDeclared(name);
    const x = this.v.get(name);
    if (x === undefined) throw new UsageError(`--${name} is required`);
    return String(x);
  }
  /** A string flag that may be absent (no default declared). */
  opt(name: string): string | undefined {
    this.assertDeclared(name);
    const x = this.v.get(name);
    return x === undefined ? undefined : String(x);
  }
  num(name: string): number {
    this.assertDeclared(name);
    const x = this.v.get(name);
    if (x === undefined) throw new UsageError(`--${name} is required`);
    return Number(x);
  }
  bool(name: string): boolean {
    this.assertDeclared(name);
    return this.v.get(name) === true;
  }
  has(name: string): boolean {
    this.assertDeclared(name);
    return this.v.has(name);
  }
}

function closest(word: string, options: string[]): string | undefined {
  // Plain edit distance: with a handful of flags this is instant, and a
  // "did you mean" line saves an agent a whole retry cycle.
  const dist = (a: string, b: string): number => {
    const d: number[][] = Array.from(
      { length: a.length + 1 },
      (_, i) => [i, ...Array(b.length).fill(0)],
    );
    for (let j = 0; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        d[i][j] = Math.min(
          d[i - 1][j] + 1,
          d[i][j - 1] + 1,
          d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1),
        );
      }
    }
    return d[a.length][b.length];
  };
  let best: string | undefined, bestD = Infinity;
  for (const o of options) {
    const dd = dist(word, o);
    if (dd < bestD) [best, bestD] = [o, dd];
  }
  return bestD <= Math.max(2, Math.floor(word.length / 3)) ? best : undefined;
}

/**
 * Parse argv against a command's flags. Accepts `--flag value`, `--flag=value`,
 * `-a value` for aliases, `--flag` / `--no-flag` for booleans. Positional
 * arguments are rejected on purpose: a named flag is self-documenting in a
 * transcript, a bare path is not.
 */
export function parse(cmd: Command, argv: string[]): Values {
  const byName = new Map(cmd.flags.map((f) => [f.name, f]));
  const byAlias = new Map(cmd.flags.filter((f) => f.alias).map((f) => [f.alias!, f]));
  const out = new Map<string, string | number | boolean>();

  const setValue = (f: Flag, raw: string) => {
    if (f.type === "number") {
      const n = Number(raw);
      if (!Number.isFinite(n)) {
        throw new UsageError(`--${f.name} expects a number, got "${raw}" (${f.describe})`);
      }
      out.set(f.name, n);
    } else {
      if (f.choices && !f.choices.includes(raw)) {
        throw new UsageError(
          `--${f.name} must be one of ${f.choices.join(", ")}, got "${raw}"`,
        );
      }
      out.set(f.name, raw);
    }
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg.startsWith("-")) {
      throw new UsageError(
        `unexpected argument "${arg}": every input is a named flag, see \`${cmd.name} --help\``,
      );
    }
    let key = arg.replace(/^--?/, "");
    let inline: string | undefined;
    const eq = key.indexOf("=");
    if (eq >= 0) {
      inline = key.slice(eq + 1);
      key = key.slice(0, eq);
    }

    let negated = false;
    let flag = byName.get(key) ?? (key.length === 1 ? byAlias.get(key) : undefined);
    if (!flag && key.startsWith("no-")) {
      const target = byName.get(key.slice(3));
      if (target?.type === "boolean") {
        flag = target;
        negated = true;
      }
    }
    if (!flag) {
      const suggestion = closest(key, cmd.flags.map((f) => f.name));
      throw new UsageError(
        `unknown flag --${key}${suggestion ? `, did you mean --${suggestion}?` : ""} ` +
          `(see \`${cmd.name} --help\`)`,
      );
    }

    if (flag.type === "boolean") {
      let value: boolean;
      if (negated && inline !== undefined) {
        // --no-x=false is a double negative: refuse it rather than guess.
        throw new UsageError(`--no-${flag.name} takes no value, got "${inline}"`);
      } else if (inline === undefined) {
        value = true;
      } else if (inline === "true" || inline === "1") {
        value = true;
      } else if (inline === "false" || inline === "0") {
        value = false;
      } else {
        throw new UsageError(`--${flag.name} expects true or false, got "${inline}"`);
      }
      out.set(flag.name, negated ? !value : value);
      continue;
    }
    let raw: string;
    if (inline !== undefined) {
      // An empty inline value is a missing value, not "": Number("") is 0,
      // which would otherwise pass as a plausible number.
      if (inline === "") throw new UsageError(`--${flag.name} needs a value`);
      raw = inline;
    } else {
      const next = argv[i + 1];
      if (next === undefined) throw new UsageError(`--${flag.name} needs a value`);
      // The next flag is not this flag's value: taking it would swallow the
      // flag and leave its own value stray. Only `--x` and a declared alias
      // (`-o`) are flags; any other dash is a value ("- a list", -5).
      const isAlias = next.length === 2 && next[0] === "-" && byAlias.has(next[1]);
      if (next.startsWith("--") || isAlias) {
        throw new UsageError(`--${flag.name} needs a value, got the flag ${next}`);
      }
      raw = next;
      i++;
    }
    setValue(flag, raw);
  }

  const explicit = new Set(out.keys());
  for (const f of cmd.flags) {
    if (!out.has(f.name) && f.default !== undefined) out.set(f.name, f.default);
    if (!out.has(f.name) && f.required) {
      throw new UsageError(`--${f.name} is required: ${f.describe}`);
    }
  }
  return new Values(out, explicit, byName.keys());
}

function flagLine(f: Flag): string {
  const value = f.type === "boolean" ? "" : ` <${f.placeholder ?? f.type}>`;
  const head = `  --${f.name}${value}${f.alias ? `, -${f.alias}` : ""}`;
  const tail = [
    f.describe,
    f.choices ? `one of: ${f.choices.join(", ")}` : "",
    f.default !== undefined ? `default: ${f.default}` : "",
    f.required ? "REQUIRED" : "",
  ].filter(Boolean).join(". ");
  // A head that would leave fewer than two spaces before its text takes its own line.
  return head.length <= 32 ? `${head.padEnd(34)}${tail}` : `${head}\n${" ".repeat(34)}${tail}`;
}

export function helpFor(cmd: Command, bin: string): string {
  const parts = [`${bin} ${cmd.name} - ${cmd.summary}`, ""];
  if (cmd.details) parts.push(cmd.details.trim(), "");
  parts.push("Flags:");
  for (const f of cmd.flags) parts.push(flagLine(f));
  if (cmd.examples?.length) {
    parts.push("", "Examples:");
    for (const e of cmd.examples) parts.push(`  ${e}`);
  }
  return parts.join("\n");
}

/** The whole CLI as JSON: what an agent should read instead of scraping help text. */
export function schema(commands: Command[], bin: string): unknown {
  return {
    bin,
    commands: commands.map((c) => ({
      name: c.name,
      summary: c.summary,
      details: c.details?.trim(),
      examples: c.examples ?? [],
      group: c.group,
      gpu: c.gpu,
      // Every key is always present, null when absent: a consumer can read
      // flag.default without checking whether the key exists.
      flags: c.flags.map((f) => ({
        name: f.name,
        type: f.type,
        describe: f.describe,
        alias: f.alias ?? null,
        required: !!f.required,
        default: f.default ?? null,
        choices: f.choices ?? null,
        placeholder: f.placeholder ?? null,
        path: f.path ?? null,
      })),
    })),
  };
}
