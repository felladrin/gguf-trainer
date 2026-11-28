// Every test file on disk is run by `bun run test` (package.json's `test`
// script), and CI runs that script, the formatter check and the linter.
//
// tests/generate-penalty.ts is what this is for: nothing ever blocked it from
// running, it was simply never added to the task, and it sat in tests/ unrun
// for weeks looking exactly like a file that ran. The script string is
// hand-maintained, so a check is what keeps it honest rather than a doc rule.
// The CI half is the same shape one level up: a correct script that no runner
// invokes guarantees nothing (#89, #97).
//
// `--no-install` is asserted on every invocation. Without it Bun downloads a
// missing npm package from the registry at runtime (measured in #101), so a
// suite that runs a file plainly satisfies "no npm install" by installing, and
// every other check here would still pass. bunfig.toml turns auto-install off
// too; the flag is the half that does not depend on which directory Bun was
// started from.
//
// Run:  bun tests/task-coverage.ts
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8")) as {
  scripts?: Record<string, unknown>;
};
const body = pkg.scripts?.test;
ok(typeof body === "string", "package.json has no `test` script, or it is not a string");
const task = body as string;

ok(
  /^bun run check\s+&&/.test(task),
  "package.json's `test` script does not start with `bun run check &&`: the type-check is the " +
    "only thing that reads files no test imports, and running it last would let a test pass first",
);

/** Every .ts under tests/, at any depth, minus the fixture data. */
function testFiles(dir: string, prefix = ""): string[] {
  const out: string[] = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${e.name}` : e.name;
    if (e.isDirectory()) {
      if (e.name === "fixtures") continue; // data the tests read, not tests
      out.push(...testFiles(path.join(dir, e.name), rel));
    } else if (e.name.endsWith(".ts")) out.push(rel);
  }
  return out.sort();
}
const onDisk = testFiles(path.join(root, "tests"));

// Any flags, not just today's: `bun --smol` would otherwise make a listed file
// look missing, and the error would point at the wrong thing. `bun run x.ts`
// and `bun x.ts` are both valid, so the `run` is optional.
const INVOCATION = /bun(?:\s+run)?((?:\s+--?[\w=./-]+)*)\s+tests\/([A-Za-z0-9._/-]+\.ts)/g;
const invocations = Array.from(task.matchAll(INVOCATION), (m) => ({ flags: m[1], file: m[2] }));
const invoked = new Set(invocations.map((i) => i.file));

for (const f of onDisk) {
  ok(
    invoked.has(f),
    `tests/${f} is not run by \`bun run test\`. Add it; a shared helper rather than a runnable ` +
      `test belongs in src/ or under tests/fixtures/, not as a bare tests/*.ts`,
  );
}
for (const f of invoked) {
  ok(onDisk.includes(f), `\`bun run test\` runs tests/${f}, which is not on disk`);
}
for (const { flags, file } of invocations) {
  ok(
    /(^|\s)--no-install(\s|$)/.test(flags),
    `\`bun run test\` runs tests/${file} without --no-install, so a missing npm package is ` +
      `downloaded at runtime instead of failing`,
  );
}
// Per PATH, not per file: `&& node tests/eta-fmt.ts` appended to the script
// would otherwise hide behind the correct invocation on the line before it.
// Occurrences against occurrences, not against `invoked`, which is a Set: a
// file invoked twice on purpose would otherwise fail here, blaming a cause that
// is not there.
const mentioned = task.match(/tests\/[A-Za-z0-9._/-]+\.ts/g) ?? [];
ok(
  mentioned.length === invocations.length,
  `package.json's test script mentions ${mentioned.length} tests/ paths but ` +
    `${invocations.length} are invoked by \`bun\`; one is handed to another runtime, written ` +
    `./tests/, or passed as an argument rather than as the entry point`,
);

// The same holds for the formatter and the linter: a script nobody runs in CI
// lets the tree drift until the next person to run it reformats everything.
// `bun run test` may be piped (CI keeps its output for the GPU-skip check).
const workflow = fs.readFileSync(path.join(root, ".github/workflows/test.yml"), "utf8");
for (
  const [script, re] of [
    ["test", /run:\s+bun run test(\s|$)/m],
    ["fmt:check", /run:\s+bun run fmt:check\s*$/m],
    ["lint", /run:\s+bun run lint\s*$/m],
  ] as [string, RegExp][]
) {
  ok(
    re.test(workflow),
    `.github/workflows/test.yml has no \`run: bun run ${script}\` step, so it is checked only ` +
      "by whoever runs it by hand. That is what #89 and #97 were",
  );
}

// The desktop app is built in CI on all three systems, and the build is
// checked by running the bundled engine, not only by the build exiting 0.
for (
  const [what, re] of [
    ["the app build", /run:\s+bunx electrobun build --env=stable\s*$/m],
    ["the bundled-engine check", /run:\s+bun scripts\/check-bundle\.ts\s*$/m],
    [
      "the three systems",
      /os: \[ubuntu-latest, macos-latest, windows-latest\][\s\S]*electrobun build/,
    ],
  ] as [string, RegExp][]
) {
  ok(re.test(workflow), `.github/workflows/test.yml has no step for ${what} (${re})`);
}

console.log(
  `task-coverage: ${onDisk.length} test files, all run by \`bun run test\` with --no-install ✓`,
);
