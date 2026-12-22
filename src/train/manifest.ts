// The run manifest: `<out>.run.json`, written beside a job's output when it
// starts, so the run can be shared and re-run as a file.
//
// It holds the argv and its provenance: versions, the token files' `.id`
// stamps, the seed, the machine. It never copies the schedule: the GGUF run
// record (run-record.ts) stays the only record of that, and the argv is what it
// came from. A resume appends an entry, so the original argv and every resume's
// argv are kept in order.
//
// Sharing is the point, so the file holds no absolute path: every path value is
// stored relative to the manifest's own folder, with `/` separators, and the
// flags holding one are listed in `pathFlags`. It holds no environment, no
// token, no cwd and no user name. Hugging Face dataset ids and URLs stay as given.

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { isAbsolute, join, relative, resolve } from "node:path";
import { UsageError } from "../cli/args.ts";
import type { TokenFileId } from "../data/tokens.ts";

export const MANIFEST_FORMAT = 1;

export interface RunEntry {
  command: string;
  /** The argv after the command name, with path values relative to the manifest's folder. */
  argv: string[];
  /** Flags whose values in `argv` are paths (comma-separated where the flag takes several). */
  pathFlags: string[];
  date: string;
  versions: { cli: string; bun: string; webgpu: string };
  /** Each `.tokens` input, by its path in `argv`, with its `.id` stamp (null when unstamped). */
  stamps: Record<string, TokenFileId | null>;
  /** The command's --seed, or the fixed seeds a training run uses, or null when it has none. */
  seed: number | Record<string, number> | null;
  machine: {
    platform: string;
    arch: string;
    release: string;
    /** Filled when the command opens a GPU adapter; null for one that never does. */
    adapter: { description: string; vendor: string; architecture: string } | null;
  };
}

export interface RunManifest {
  format: typeof MANIFEST_FORMAT;
  runs: RunEntry[];
}

export function manifestPath(out: string): string {
  return `${out.replace(/[\\/]+$/, "")}.run.json`;
}

/** The output path a command writes, from its --out or --out-dir, or null. */
export function outputOf(
  cmd: FlagSpec,
  value: (name: string) => string | undefined,
): string | null {
  for (const name of ["out", "out-dir"]) {
    const f = cmd.flags.find((x) => x.name === name);
    if (f?.path && f.path !== "file-in" && f.path !== "dir-in") {
      const v = value(name);
      if (v) return v;
    }
  }
  return null;
}

const toSlash = (p: string) => p.split(/[\\/]/).join("/");

/** What the path rewriting needs of a command spec, so the app's parsed schema fits too. */
export interface FlagSpec {
  flags: { name: string; alias?: string | null; type?: string; path?: string | null }[];
}

/** `argv` with each value of a string flag passed through `fn`, in every form `parse` accepts. */
function mapValues(
  cmd: FlagSpec,
  argv: string[],
  fn: (flag: FlagSpec["flags"][number], value: string) => string,
): string[] {
  const byName = new Map(cmd.flags.map((f) => [f.name, f]));
  const byAlias = new Map(cmd.flags.filter((f) => f.alias).map((f) => [f.alias!, f]));
  const out = [...argv];
  for (let i = 0; i < out.length; i++) {
    const arg = out[i];
    if (!arg.startsWith("-")) continue;
    let key = arg.replace(/^--?/, "");
    const eq = key.indexOf("=");
    if (eq >= 0) key = key.slice(0, eq);
    const f = byName.get(key) ?? (key.length === 1 ? byAlias.get(key) : undefined);
    if (!f || f.type === "boolean" || f.type === "number") continue;
    if (eq >= 0) {
      const at = arg.indexOf("=") + 1;
      out[i] = arg.slice(0, at) + fn(f, arg.slice(at));
    } else if (i + 1 < out.length) {
      out[i + 1] = fn(f, out[i + 1]);
      i++;
    }
  }
  return out;
}

const isOutput = (path?: string | null) =>
  path === "file-out" || path === "prefix-out" || path === "dir-out";

/**
 * The argv with every path value made relative to `base` (the manifest's
 * folder), and which flags hold paths. An output path is always a path. An
 * input value is a path when it is absolute or names something on disk; a
 * relative value naming nothing (a Hugging Face id) or a URL stays as given.
 */
export function relativizeArgv(
  cmd: FlagSpec,
  argv: string[],
  cwd: string,
  base: string,
): { argv: string[]; pathFlags: string[]; files: string[] } {
  const pathFlags = new Set<string>();
  const files: string[] = [];
  const out = mapValues(cmd, argv, (f, value) => {
    if (!f.path) return value;
    const parts = value.split(",");
    const isPath = (p: string) =>
      isOutput(f.path) || isAbsolute(p) ||
      (!/^[a-z]+:\/\//i.test(p) && p.length > 0 && existsSync(resolve(cwd, p)));
    if (!parts.every(isPath)) return value;
    pathFlags.add(f.name);
    return parts.map((p) => {
      const abs = resolve(cwd, p);
      if (!isOutput(f.path)) files.push(abs);
      return relativeTo(base, abs, f.name);
    }).join(",");
  });
  return { argv: out, pathFlags: [...pathFlags], files };
}

function relativeTo(base: string, abs: string, flag: string): string {
  const rel = relative(base, abs);
  if (isAbsolute(rel)) {
    throw new UsageError(
      `--${flag} ${abs} cannot be written relative to ${base} (another drive?), and the run ` +
        `manifest holds no absolute path; keep the files on the same drive as the manifest`,
    );
  }
  return toSlash(rel);
}

const fromSlash = (root: string, rel: string) => join(root, ...rel.split("/"));

/** The entry's argv with its path values resolved against `root`. */
export function resolveArgv(cmd: FlagSpec, entry: RunEntry, root: string): string[] {
  const paths = new Set(entry.pathFlags);
  return mapValues(
    cmd,
    entry.argv,
    (f, v) => paths.has(f.name) ? v.split(",").map((p) => fromSlash(root, p)).join(",") : v,
  );
}

/** The entry with its paths, found under `root`, made relative to `base` instead. */
export function rebaseEntry(cmd: FlagSpec, entry: RunEntry, root: string, base: string): RunEntry {
  const paths = new Set(entry.pathFlags);
  const move = (p: string, flag: string) => relativeTo(base, fromSlash(root, p), flag);
  return {
    ...entry,
    argv: mapValues(
      cmd,
      entry.argv,
      (f, v) => paths.has(f.name) ? v.split(",").map((p) => move(p, f.name)).join(",") : v,
    ),
    stamps: Object.fromEntries(
      Object.entries(entry.stamps).map(([p, id]) => [move(p, "data"), id]),
    ),
  };
}

/** The `.id` stamp of each `.tokens` file among `files`, keyed by its path relative to `base`. */
export function stampsOf(files: string[], base: string): Record<string, TokenFileId | null> {
  const stamps: Record<string, TokenFileId | null> = {};
  for (const abs of files) {
    if (!abs.endsWith(".tokens")) continue;
    const id = `${abs}.id`;
    stamps[toSlash(relative(base, abs))] = existsSync(id)
      ? JSON.parse(readFileSync(id, "utf8")) as TokenFileId
      : null;
  }
  return stamps;
}

/**
 * Why a recorded `.tokens` file under `root` is not the one the run used, or
 * null when every stamped input matches its stamp.
 */
export function stampMismatch(entry: RunEntry, root: string): string | null {
  for (const [rel, want] of Object.entries(entry.stamps)) {
    if (want === null) continue;
    const path = fromSlash(root, rel);
    if (!existsSync(path) || !existsSync(`${path}.id`)) {
      return `${path} or its .id stamp is missing; the run used it (tokenizer ${want.tokenizer})`;
    }
    const got = JSON.parse(readFileSync(`${path}.id`, "utf8")) as TokenFileId;
    if (got.tokenizer !== want.tokenizer || got.bytes !== want.bytes) {
      return `${path} is not the file the run used: its stamp says tokenizer ${got.tokenizer}, ` +
        `${got.bytes} bytes; the manifest recorded tokenizer ${want.tokenizer}, ${want.bytes} bytes`;
    }
  }
  return null;
}

/** Parse a manifest file's text, refusing anything that is not format 1. */
export function parseManifest(text: string, path: string): RunManifest {
  let m: RunManifest;
  try {
    m = JSON.parse(text) as RunManifest;
  } catch (e) {
    throw new UsageError(`cannot read run manifest ${path} (${e}); fix or remove it`);
  }
  if (m?.format !== MANIFEST_FORMAT || !Array.isArray(m.runs) || m.runs.length === 0) {
    throw new UsageError(
      `${path} is not a format ${MANIFEST_FORMAT} run manifest; fix or remove it`,
    );
  }
  return m;
}

// The manifest the running command wrote, so the backend can add the adapter
// once it opens one. One command runs per process.
let active: { path: string; manifest: RunManifest } | null = null;

export function setActiveManifest(next: { path: string; manifest: RunManifest } | null): void {
  active = next;
}

/** Record the GPU adapter in the running command's manifest entry. */
export function noteAdapter(description: string, vendor: string, architecture: string): void {
  if (!active) return;
  active.manifest.runs[active.manifest.runs.length - 1].machine.adapter = {
    description,
    vendor,
    architecture,
  };
  writeFileSync(active.path, JSON.stringify(active.manifest, null, 2) + "\n");
}
