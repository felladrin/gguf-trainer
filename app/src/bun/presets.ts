// Guide presets on disk: one JSON file per preset in the presets folder, beside
// the guides' own state. Sharing a preset is copying its file into another
// machine's folder. The window checks each file against its recipes and CLI
// (parsePreset in shared/recipes.ts); this only reads and writes them.

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import type { Preset } from "../shared/recipes.ts";
import { writeJson } from "./jobs.ts";

/** A preset's file name: its name with what a file name cannot carry made "-". */
export function presetFile(name: string): string {
  const stem = name.trim().replace(/[^\w.-]+/g, "-").replace(/^[-.]+|[-.]+$/g, "");
  if (!stem) throw new Error("Type a name with at least one letter or number.");
  return `${stem}.json`;
}

/**
 * A preset is under a kilobyte. Home reads the folder on each visit, so a big
 * file copied there by mistake is listed with its size and never read.
 */
export const MAX_PRESET_BYTES = 256 * 1024;

const kb = (bytes: number) => `${Math.ceil(bytes / 1024)} KB`;

/** Every .json in the folder, parsed, or with why it could not be. */
export function listPresets(dir: string): { file: string; data?: unknown; error?: string }[] {
  mkdirSync(dir, { recursive: true });
  return readdirSync(dir).filter((f) => f.endsWith(".json")).sort().map((file) => {
    try {
      const path = join(dir, file);
      // A device or a pipe has no size to check, and reading one may never end.
      const stat = statSync(path);
      if (!stat.isFile()) return { file, error: "it is not a file" };
      if (stat.size > MAX_PRESET_BYTES) {
        return {
          file,
          error: `it is ${kb(stat.size)}, more than the ${
            kb(MAX_PRESET_BYTES)
          } a preset file can be`,
        };
      }
      return { file, data: JSON.parse(readFileSync(path, "utf8")) };
    } catch (e) {
      return { file, error: (e as Error).message };
    }
  });
}

/** Write a preset; a file of that name stays, and saved is false, unless `replace`. */
export function savePreset(
  dir: string,
  preset: Preset,
  replace: boolean,
): { path: string; saved: boolean } {
  const path = join(dir, presetFile(preset.name));
  mkdirSync(dir, { recursive: true });
  if (existsSync(path) && !replace) return { path, saved: false };
  writeJson(path, preset);
  return { path, saved: true };
}
