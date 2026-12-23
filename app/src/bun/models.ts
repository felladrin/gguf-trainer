// The Models page's scan: every .gguf under the workspace folder, with the
// `<file>.run.json` beside it when there is one. The window groups the files
// and reads each one's header with `inspect --json` (app/src/shared/models.ts).
//
// Asynchronous, so a workspace pointed at a large folder does not hold up the
// main process: the job runner's flushes and a cancel's escalation run between
// the reads.

import { existsSync } from "node:fs";
import { readdir, readFile, stat } from "node:fs/promises";
import { join } from "node:path";
import type { ManifestRead, ModelFile } from "../shared/models.ts";

export interface ModelScan {
  files: ModelFile[];
  /** Folders that could not be listed, so the page can say what it did not see. */
  skipped: { path: string; error: string }[];
}

/** The command that wrote a model last, from its run manifest (src/train/manifest.ts). */
export async function readManifest(path: string): Promise<ManifestRead | null> {
  if (!existsSync(path)) return null;
  try {
    const m = JSON.parse(await readFile(path, "utf8")) as {
      runs?: { command?: unknown; date?: unknown }[];
    };
    const last = Array.isArray(m.runs) ? m.runs.at(-1) : undefined;
    if (typeof last?.command !== "string" || typeof last.date !== "string") {
      throw new Error("it lists no run with a command and a date");
    }
    return { command: last.command, date: last.date, entries: m.runs!.length };
  } catch (e) {
    return { error: (e as Error).message };
  }
}

/**
 * Walk `root` for files named `*.gguf`. A symlinked folder is not entered (a
 * link back up would never end); a symlinked file counts, with its target's
 * size and time. A missing root is an empty workspace, not an error.
 */
export async function scanModels(root: string): Promise<ModelScan> {
  const scan: ModelScan = { files: [], skipped: [] };
  if (!existsSync(root)) return scan;
  const walk = async (dir: string) => {
    let entries;
    try {
      entries = await readdir(dir, { withFileTypes: true });
    } catch (e) {
      scan.skipped.push({ path: dir, error: (e as Error).message });
      return;
    }
    for (const d of entries) {
      const path = join(dir, d.name);
      if (d.isDirectory()) await walk(path);
      else if ((d.isFile() || d.isSymbolicLink()) && d.name.endsWith(".gguf")) {
        let st;
        try {
          st = await stat(path);
        } catch (e) {
          scan.skipped.push({ path, error: (e as Error).message });
          continue;
        }
        if (!st.isFile()) continue;
        scan.files.push({
          path,
          bytes: st.size,
          modifiedAt: st.mtimeMs,
          manifest: await readManifest(`${path}.run.json`),
        });
      }
    }
  };
  await walk(root);
  return scan;
}
