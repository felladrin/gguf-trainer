// `bun run test`'s runner: every test file in tests/, one process each, in name order. It finds
// them instead of reading a list, so a pull request that adds a test changes no shared line.
//
// A test file is any .ts under tests/, at any depth, outside tests/fixtures/ (data the tests
// read). A shared helper belongs in src/ or under tests/fixtures/.
//
// The first file that fails stops the run with its exit code, as the `&&` chain this replaces
// did. Each runs with `--no-install`: tests/task-coverage.ts says why, and checks both.
//
// Run:  bun --no-install scripts/run-tests.ts
import { spawnSync } from "node:child_process";
import * as fs from "node:fs";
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
    } else if (e.name.endsWith(".ts")) out.push(rel);
  }
  return out.sort();
}

/** The command each file runs with. */
export function testPlan(): { file: string; argv: string[] }[] {
  return testFiles().map((file) => ({
    file,
    argv: [process.execPath, "--no-install", path.join(testsDir, file)],
  }));
}

if (import.meta.main) {
  for (const { file, argv } of testPlan()) {
    const r = spawnSync(argv[0], argv.slice(1), { stdio: "inherit" });
    if (r.status !== 0) {
      console.error(
        `run-tests: tests/${file} failed (${r.error?.message ?? r.signal ?? r.status})`,
      );
      process.exit(r.status || 1);
    }
  }
}
