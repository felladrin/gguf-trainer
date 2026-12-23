// `help` and `<command> --help` print a name column and a text column. A name
// as wide as the column ran straight into its text ("compare-corporaTrain a
// short run..."), so every row must keep at least two spaces between the two.
//
// Run: bun --no-install tests/help-columns.ts

import { helpFor } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

// 1. The command list: each command's summary follows its name after two or
//    more spaces, and every summary starts in the same column.
const proc = Bun.spawn(["bun", "--no-install", "cli.ts", "help"], {
  cwd: import.meta.dir + "/..",
  stdout: "pipe",
  stderr: "pipe",
});
const [code, out] = await Promise.all([proc.exited, new Response(proc.stdout).text()]);
check("`help` exits 0", code === 0, `exit ${code}`);
const lines = out.split("\n");
const columns = new Set<number>();
for (const c of COMMANDS) {
  const line = lines.find((l) => l.startsWith(`  ${c.name}`) && l.endsWith(c.summary)) ?? "";
  const gap = line.slice(2 + c.name.length, line.length - c.summary.length);
  check(
    `help row for ${c.name} keeps two spaces before its summary`,
    line !== "" && gap.length >= 2 && gap.trim() === "",
    JSON.stringify(line),
  );
  if (line) columns.add(line.length - c.summary.length);
}
check("every summary starts in the same column", columns.size === 1, JSON.stringify([...columns]));

// 2. Each command's flag table: the description starts two or more spaces
//    after the flag's head, on the same line or on the next one.
for (const c of COMMANDS) {
  const text = helpFor(c, "bun cli.ts");
  for (const f of c.flags) {
    const head = new RegExp(`^  --${f.name}(?![a-z0-9-])`, "m").exec(text);
    const at = head ? text.indexOf(f.describe, head.index) : -1;
    check(
      `${c.name} --${f.name} keeps two spaces before its description`,
      at >= 2 && /\s\s$/.test(text.slice(at - 2, at)),
      at < 0 ? "row not found" : JSON.stringify(text.slice(head!.index, at + 10)),
    );
  }
}

console.log(
  failures === 0 ? "\n=== help column checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} help column failures`);
