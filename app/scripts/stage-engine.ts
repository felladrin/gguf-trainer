// preBuild hook: copy the trainer into app/.engine, which build.copy then puts
// in the bundle at Resources/app/engine.
//
// build.copy only accepts paths inside the app folder, and the engine is the
// repository one level up, so it is staged here first. Only what `bun cli.ts`
// needs at runtime goes in: the CLI, src/, agents.md and the runtime npm packages, with
// webgpu cut down to this machine's dawn.node (21 MB on macOS) instead of all
// five platforms. Electrobun builds for the host OS only.
//
// Electrobun's hook runner imports this file and calls its default export, so
// importing it does nothing else, and a test can check runtimePackages alone.

import { cpSync, existsSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { basename, dirname, join } from "node:path";

const readDeps = (pkgJson: string): string[] =>
  Object.keys(JSON.parse(readFileSync(pkgJson, "utf8")).dependencies ?? {});

/**
 * The npm packages `bun cli.ts` loads at runtime: the root package.json's
 * `dependencies` and, through each installed package.json, theirs, in the
 * order found. Derived rather than listed, so a new dependency cannot be left
 * out of the bundle. A package missing from node_modules is an error: the
 * bundle would fail on the first job that loads it.
 */
export function runtimePackages(repo: string): string[] {
  const seen: string[] = [];
  const queue = readDeps(join(repo, "package.json"));
  while (queue.length > 0) {
    const name = queue.shift()!;
    if (seen.includes(name)) continue;
    const pkgJson = join(repo, "node_modules", name, "package.json");
    if (!existsSync(pkgJson)) {
      throw new Error(
        `stage-engine: ${name} is a runtime dependency but is not in ${
          join(repo, "node_modules")
        }; run bun install at the repo root`,
      );
    }
    seen.push(name);
    queue.push(...readDeps(pkgJson));
  }
  return seen;
}

export default function stageEngine() {
  const app = process.cwd();
  if (!existsSync(join(app, "electrobun.config.ts")) || basename(app) !== "app") {
    throw new Error(`stage-engine: expected to run in the app folder, ran in ${app}`);
  }
  const repo = dirname(app);
  const stage = join(app, ".engine");

  // Restaged from scratch every build, so a file deleted from src/ does not
  // survive in the bundle. Only this one generated folder is ever removed.
  rmSync(stage, { recursive: true, force: true });
  mkdirSync(stage);

  const copy = (rel: string) => cpSync(join(repo, rel), join(stage, rel), { recursive: true });
  // agents.md too: the run page shows its failure table's fix for a failed run.
  for (const rel of ["cli.ts", "package.json", "bunfig.toml", "src", "agents.md"]) copy(rel);

  const platform = `${process.platform}-${
    process.platform === "darwin" ? "universal" : process.arch
  }`;
  const packages = runtimePackages(repo);
  for (const pkg of packages) {
    if (pkg !== "webgpu") {
      copy(join("node_modules", pkg));
      continue;
    }
    const dawn = join("node_modules", "webgpu", "dist", platform);
    if (!existsSync(join(repo, dawn, "dawn.node"))) {
      throw new Error(
        `stage-engine: no dawn.node for ${platform} at ${
          join(repo, dawn)
        }; run bun install at the repo root`,
      );
    }
    for (const rel of ["index.js", "package.json", "types.d.ts"]) {
      copy(join("node_modules", "webgpu", rel));
    }
    copy(dawn);
  }

  console.log(
    `stage-engine: staged the engine from ${repo} into ${stage} (dawn.node: ${platform}; ` +
      `packages: ${packages.join(", ")})`,
  );
}
