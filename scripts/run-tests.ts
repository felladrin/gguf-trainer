// `bun run test`'s runner: every test file in tests/, one process each, in name order. It finds
// them instead of reading a list, so a pull request that adds a test changes no shared line.
//
// A test file is any .ts under tests/, at any depth, outside tests/fixtures/ (data the tests
// read). A shared helper belongs in src/ or under tests/fixtures/.
//
// The first file that fails stops the run with its exit code, as the `&&` chain this replaces
// did (128 + the signal number for a file killed by one). Each runs with `--no-install`: tests/task-coverage.ts says why, and checks both.
//
// Run:  bun --no-install scripts/run-tests.ts
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const testsDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "tests");

/** Every test file, as a path under tests/ with forward slashes, sorted. */
export function testFiles(dir = testsDir, prefix = ""): string[] {
  const out: string[] = [];
  for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${e.name}` : e.name;
    if (e.isDirectory()) {
      if (rel !== "fixtures") out.push(...testFiles(path.join(dir, e.name), rel));
    } else if (e.name.endsWith(".ts") && !e.name.endsWith(".d.ts")) out.push(rel);
  }
  return out.sort();
}

/** What runTests needs from a spawned process: spawnSync's result, or a test's stub. */
export type Spawn = (
  cmd: string,
  args: string[],
  opts: { stdio: "inherit" },
) => { status: number | null; signal: NodeJS.Signals | null; error?: Error };

/**
 * Run every test file in order and return the exit code: 0, or the first failing file's code.
 * A file killed by a signal gives 128 + its number, as a shell does. tests/task-coverage.ts runs
 * this with a stub `spawn`, so the loop itself is what it checks.
 */
export function runTests(spawn: Spawn = spawnSync, report = console.error): number {
  for (const file of testFiles()) {
    const r = spawn(process.execPath, ["--no-install", path.join(testsDir, file)], {
      stdio: "inherit",
    });
    if (r.status === 0) continue;
    report(`run-tests: tests/${file} failed (${r.error?.message ?? r.signal ?? r.status})`);
    if (r.status !== null) return r.status;
    return r.signal ? 128 + (os.constants.signals[r.signal] ?? 0) : 1;
  }
  return 0;
}

if (import.meta.main) process.exit(runTests());
