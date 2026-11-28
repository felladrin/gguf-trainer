// What the desktop app relies on in `help --json`.
//
// The app builds every form from the CLI's own schema, so a gap here is a gap in
// the app: a path flag without a `path` kind gets no file picker, a command
// without `gpu` cannot be queued safely, and a flag the form cannot show is a
// flag nobody can set from the app.
//
// `gpu` is checked against the code, not trusted: a command module that calls
// requireGPU must declare it, and one that does not must not.
//
// Run:  bun tests/cli-schema.ts
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { Command } from "../src/cli/args.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { describeForm, FIELD_KINDS } from "../app/src/shared/form.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const GROUPS = ["prepare data", "train", "evaluate", "ship a model", "check the install"];

// 1. Path flags. PATH, PREFIX and DIR are the placeholders that name a location.
const NAMES_A_PATH = /\b(PATH|PREFIX|DIR)\b/;
let pathFlags = 0;
for (const c of COMMANDS) {
  for (const f of c.flags) {
    const looksLikePath = NAMES_A_PATH.test(f.placeholder ?? "");
    if (looksLikePath) {
      pathFlags++;
      check(`${c.name} --${f.name} (${f.placeholder}) declares a path kind`, f.path !== undefined);
    }
    if (f.path) {
      check(`${c.name} --${f.name} has a path kind and takes text`, f.type === "string");
      check(`${c.name} --${f.name} has a path kind and a path placeholder`, looksLikePath);
    }
  }
}
check("the path check found path flags to check", pathFlags > 20, `${pathFlags} path flags`);

// 2. gpu, against the source of each command module.
const commandsDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "../src/commands");
const seen = new Set<string>();
for (const file of fs.readdirSync(commandsDir).filter((f) => f.endsWith(".ts")).sort()) {
  const mod = await import(path.join(commandsDir, file)) as Record<string, unknown>;
  const callsGpu = /\brequireGPU\(/.test(fs.readFileSync(path.join(commandsDir, file), "utf8"));
  for (const v of Object.values(mod)) {
    const c = v as Partial<Command>;
    if (!c || typeof c !== "object" || typeof c.run !== "function" || !Array.isArray(c.flags)) {
      continue;
    }
    seen.add(c.name!);
    check(`${c.name} declares gpu`, typeof c.gpu === "boolean");
    check(
      `${c.name}: gpu is ${c.gpu}, and ${file} ${callsGpu ? "calls" : "does not call"} requireGPU`,
      c.gpu === callsGpu,
    );
    check(`${c.name} is in a help group`, GROUPS.includes(c.group as string));
  }
}
check(
  "every registered command was found in src/commands",
  COMMANDS.every((c) => seen.has(c.name)),
  COMMANDS.filter((c) => !seen.has(c.name)).map((c) => c.name).join(", "),
);

// 3. The schema the app reads, through the app's own parser and form builder.
const parsed = parseSchema(JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts"))));
check(
  "help --json lists every command, in registry order",
  parsed.commands.map((c) => c.name).join() === COMMANDS.map((c) => c.name).join(),
);
for (const c of parsed.commands) {
  const form = describeForm(c);
  check(
    `${c.name} renders one known field per flag`,
    form.title === c.name && form.fields.length === c.flags.length &&
      form.fields.every((f) => FIELD_KINDS.includes(f.kind)),
    `${form.fields.length} fields for ${c.flags.length} flags`,
  );
  const pathFields = form.fields.filter((f) => f.kind === "path").length;
  check(
    `${c.name}: every path flag gets a path field`,
    pathFields === c.flags.filter((f) => f.path && !f.choices).length,
  );
}

// Controls: the parser refuses what the form could not show, so a schema the
// app half-understands stops at startup instead of rendering a wrong form.
const refuses = (mutate: (s: { commands: Record<string, unknown>[] }) => void, why: string) => {
  const s = JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts")));
  mutate(s);
  let threw = false;
  try {
    parseSchema(s);
  } catch {
    threw = true;
  }
  check(`control: the parser refuses ${why}`, threw);
};
refuses((s) => delete s.commands[0].gpu, "a command without gpu");
refuses((s) => ((s.commands[0].flags as { type: string }[])[0].type = "date"), "an unknown type");
refuses(
  (s) => ((s.commands[0].flags as { path: string }[])[0].path = "file"),
  "an unknown path kind",
);

console.log(failures === 0 ? "cli-schema: all checks passed" : `\n=== ${failures} FAILURES ===`);
if (failures > 0) throw new Error(`${failures} cli-schema failures`);
