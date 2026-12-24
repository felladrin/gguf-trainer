// Every test file on disk is run by `bun run test` (package.json's `test`
// script), and CI runs that script, the formatter check and the linter.
//
// tests/generate-penalty.ts is what this is for: nothing ever blocked it from
// running, it was simply never added to the task, and it sat in tests/ unrun
// for weeks looking exactly like a file that ran. The script now finds the
// files itself (scripts/run-tests.ts), so a test cannot be left off a list;
// this checks the finder against a walk of its own, so a finder that skips a
// file cannot pass by agreeing with itself. The CI half is the same shape one
// level up: a correct script that no runner invokes guarantees nothing (#89, #97).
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
import { runTests, type Spawn } from "../scripts/run-tests.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8")) as {
  scripts?: Record<string, unknown>;
};
const RUN = "bun run check && bun --no-install scripts/run-tests.ts";
ok(
  pkg.scripts?.test === RUN,
  `package.json's \`test\` script is not \`${RUN}\`. The type-check goes first: it is the only ` +
    "thing that reads files no test imports, and running it last would let a test pass first",
);

/** Every .ts under tests/, at any depth, minus the fixture data. */
function testFiles(dir: string, prefix = ""): string[] {
  const out: string[] = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${e.name}` : e.name;
    if (e.isDirectory()) {
      if (e.name === "fixtures") continue; // data the tests read, not tests
      out.push(...testFiles(path.join(dir, e.name), rel));
    } else if (e.name.endsWith(".ts") && !e.name.endsWith(".d.ts")) out.push(rel);
  }
  return out.sort();
}
const onDisk = testFiles(path.join(root, "tests"));
// The runner's own loop, with a stub in place of spawning: what it would run, and how.
const quiet = () => {};
const plan: { file: string; argv: string[] }[] = [];
const code = runTests((cmd, args) => {
  const argv = [cmd, ...args];
  const entry = argv.findIndex((a) => a.endsWith(".ts"));
  plan.push({
    file: path.relative(path.join(root, "tests"), argv[entry]).split(path.sep).join("/"),
    argv,
  });
  return { status: 0, signal: null };
}, quiet);
ok(code === 0, `scripts/run-tests.ts exits ${code} when every test passes`);
const run = new Set(plan.map((p) => p.file));

for (const f of onDisk) {
  ok(
    run.has(f),
    `tests/${f} is not run by \`bun run test\` (scripts/run-tests.ts). A shared helper rather ` +
      `than a runnable test belongs in src/ or under tests/fixtures/, not as a bare tests/*.ts`,
  );
}
for (const { file } of plan) {
  ok(onDisk.includes(file), `\`bun run test\` runs tests/${file}, which is not on disk`);
}
ok(
  plan.length === onDisk.length,
  `\`bun run test\` runs ${plan.length} files for ${onDisk.length}`,
);
for (const { file, argv } of plan) {
  const entry = argv.findIndex((a) => path.resolve(a) === path.join(root, "tests", file));
  ok(
    entry > 0 && argv.slice(1, entry).includes("--no-install"),
    `\`bun run test\` runs tests/${file} without --no-install before it (${argv.join(" ")}), ` +
      `so a missing npm package is downloaded at runtime instead of failing`,
  );
}

// A failing file stops the run with its own code, as the && chain did; a signal gives 128 + n.
const failing = (result: ReturnType<Spawn>) => {
  let calls = 0;
  const c = runTests(() => {
    calls++;
    return result;
  }, quiet);
  return { code: c, calls };
};
const three = failing({ status: 3, signal: null });
ok(
  three.code === 3 && three.calls === 1,
  `a first file that exits 3 gives exit ${three.code} after ${three.calls} files, not 3 after 1`,
);
const term = failing({ status: null, signal: "SIGTERM" });
ok(
  term.code === 143 && term.calls === 1,
  `a first file killed by SIGTERM gives exit ${term.code} after ${term.calls} files, not 143 after 1`,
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

// The desktop app is built in CI on Linux and Windows, and the build is
// checked by running the bundled engine, not only by the build exiting 0.
for (
  const [what, re] of [
    ["the app build", /run:\s+bunx electrobun build --env=stable\s*$/m],
    ["the bundled-engine check", /run:\s+bun scripts\/check-bundle\.ts\s*$/m],
    [
      "the two systems",
      /os: \[ubuntu-latest, windows-latest\][\s\S]*electrobun build/,
    ],
  ] as [string, RegExp][]
) {
  ok(re.test(workflow), `.github/workflows/test.yml has no step for ${what} (${re})`);
}

// The root check covers only the app files that need no Electrobun types; the
// app's own check covers the rest. Its types come from the devkit Hutch projects
// into app/.hutch, so on a clone that never built the app, tsc alone fails on the
// missing tsconfig it extends (74 errors, #248).
const appPkg = JSON.parse(fs.readFileSync(path.join(root, "app/package.json"), "utf8")) as {
  scripts?: Record<string, unknown>;
};
const APP_CHECK = "electrobun prepare && tsc --noEmit -p .";
ok(
  appPkg.scripts?.check === APP_CHECK,
  `app/package.json's \`check\` script is not \`${APP_CHECK}\`: without the prepare, it fails ` +
    "on a fresh clone",
);
ok(
  /working-directory: app\s+run:\s+bun run check\s*$[\s\S]*run:\s+bunx electrobun build/m.test(
    workflow,
  ),
  ".github/workflows/test.yml does not run `bun run check` in app/ before the app build: after " +
    "the build, the devkit is there already and the check cannot fail the way a fresh clone does",
);

console.log(
  `task-coverage: ${onDisk.length} test files, all run by \`bun run test\` with --no-install ✓`,
);
