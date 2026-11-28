// Where the trainer is. The PATH its jobs run with is in shell-path.ts.

import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { BuildConfig, PATHS } from "electrobun/main";

export interface EngineLocation {
  dir: string;
  source: "bundle" | "repo";
}

const isEngine = (dir: string) =>
  existsSync(join(dir, "cli.ts")) && existsSync(join(dir, "src", "cli", "registry.ts"));

/**
 * The one place that decides which engine the app runs. A packaged app uses the
 * copy inside its bundle. A dev build uses the checkout it was built from, so a
 * change to the trainer shows up without rebuilding the app: the dev bundle
 * lives under app/build/, so the repository root is one of its ancestors.
 */
export function locateEngine(): EngineLocation {
  if (BuildConfig.getSync().isPackaged) {
    const dir = join(PATHS.RESOURCES_FOLDER, "app", "engine");
    if (!isEngine(dir)) throw new Error(`the app bundle has no engine at ${dir}`);
    return { dir, source: "bundle" };
  }
  for (let dir = PATHS.RESOURCES_FOLDER;; dir = dirname(dir)) {
    if (isEngine(dir)) return { dir, source: "repo" };
    if (dirname(dir) === dir) {
      throw new Error(`a dev build found no checkout above ${PATHS.RESOURCES_FOLDER}`);
    }
  }
}
