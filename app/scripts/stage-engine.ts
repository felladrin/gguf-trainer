// preBuild hook: copy the trainer into app/.engine, which build.copy then puts
// in the bundle at Resources/app/engine.
//
// build.copy only accepts paths inside the app folder, and the engine is the
// repository one level up, so it is staged here first. Only what `bun cli.ts`
// needs at runtime goes in: the CLI, src/, and the runtime npm packages, with
// webgpu cut down to this machine's dawn.node (21 MB on macOS) instead of all
// five platforms. Electrobun builds for the host OS only.

import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { basename, dirname, join } from "node:path";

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
for (const rel of ["cli.ts", "package.json", "bunfig.toml", "src"]) copy(rel);
for (const pkg of ["hyparquet", "@huggingface/jinja", "debug", "ms"]) {
  copy(join("node_modules", pkg));
}

const platform = `${process.platform}-${
  process.platform === "darwin" ? "universal" : process.arch
}`;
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

console.log(`stage-engine: staged the engine from ${repo} into ${stage} (dawn.node: ${platform})`);
