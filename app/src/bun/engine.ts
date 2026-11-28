// Where the trainer is, and the environment its jobs run in.

import { existsSync } from "node:fs";
import { userInfo } from "node:os";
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

/**
 * The PATH the user's own terminal has. An app started from the Finder or a
 * desktop launcher gets a minimal PATH, and a command like `style-restyle`
 * needs the `pi` CLI from the user's shell setup. The markers keep whatever
 * the shell's startup files print out of the value.
 */
export async function loginShellPath(timeoutMs = 5000): Promise<{ path: string; source: string }> {
  const inherited = process.env.PATH ?? "";
  if (process.platform === "win32") return { path: inherited, source: "inherited" };
  const shell = process.env.SHELL || userInfo().shell || "/bin/sh";
  const mark = "__GGUF_TRAINER_PATH__";
  try {
    const proc = Bun.spawn([shell, "-lic", `printf '${mark}%s${mark}' "$PATH"`], {
      stdin: "ignore",
      stdout: "pipe",
      stderr: "ignore",
    });
    const timer = setTimeout(() => proc.kill(), timeoutMs);
    const out = await new Response(proc.stdout).text();
    clearTimeout(timer);
    const found = out.match(new RegExp(`${mark}(.*)${mark}`, "s"))?.[1];
    if (found) return { path: found, source: `login shell (${shell})` };
    console.warn(`PATH: ${shell} -lic printed no PATH; children use the app's own PATH`);
  } catch (e) {
    console.warn(
      `PATH: ${shell} -lic failed (${(e as Error).message}); children use the app's own PATH`,
    );
  }
  return { path: inherited, source: "inherited" };
}
