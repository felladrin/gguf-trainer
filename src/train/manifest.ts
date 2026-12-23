// The run manifest: `<out>.run.json`, written beside a job's output when it
// starts, so the run can be shared and re-run as a file.
//
// It holds the argv and its provenance: versions, the token files' `.id`
// stamps, the seed, the machine. It never copies the schedule: the GGUF run
// record (run-record.ts) stays the only record of that, and the argv is what it
// came from. A resume of the same output appends an entry, so the original argv
// and every resume's argv are kept in order; a --resume from another file (a
// base model) starts a new manifest.
//
// Sharing is the point, so the file holds no absolute path, home path or user
// name. Every path value is stored relative to the run's tree root, with `/`
// separators and never a `..`: the nearest folder holding the manifest and the
// run's files, `rootUp` folders above the manifest. A file that would put the
// tree root at the filesystem root or above the home folder (data in the home
// folder, output under the OS temp folder) is stored as its file name alone and
// listed in `external`, so `rerun` asks for a --root holding it instead of
// guessing. It holds no environment, no token, no cwd. Hugging Face dataset ids
// and URLs stay as given.

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { UsageError } from "../cli/args.ts";
import type { TokenFileId } from "../data/tokens.ts";

export const MANIFEST_FORMAT = 1;

export interface RunEntry {
  command: string;
  /** The argv after the command name, with path values relative to the tree root. */
  argv: string[];
  /** Flags whose values in `argv` are paths (comma-separated where the flag takes several). */
  pathFlags: string[];
  /** How many folders above the manifest the tree root is; null when it cannot be said safely. */
  rootUp: number | null;
  /** Path values stored as a file name alone, because their folder would leak a home path. */
  external: string[];
  date: string;
  versions: { cli: string; bun: string; webgpu: string };
  /** Each `.tokens` input, by its value in `argv`, with its `.id` stamp (null when unstamped). */
  stamps: Record<string, TokenFileId | null>;
  /** The command's --seed, or the fixed seeds a training run uses, or null when it has none. */
  seed: number | Record<string, number> | null;
  machine: {
    platform: string;
    arch: string;
    release: string;
    /** Filled when the command opens a GPU adapter; null for one that never does. */
    adapter: AdapterId | null;
  };
  /**
   * A training run's measured rate, written when it ends or stops on request after a
   * checkpoint. Absent for other commands, a run that ended before its first checkpoint,
   * and manifests written before the field existed.
   */
  rate?: RunRate;
}

export interface AdapterId {
  description: string;
  vendor: string;
  architecture: string;
}

/**
 * What a training run's speed depends on. A finished run's rate stands in for a new
 * run's only when every field is equal (src/train/preflight.ts, findRunRate); the
 * parameter count stands in for the shape fields no flag here names (KV heads, FFN
 * width), as it does for a bench row.
 */
export interface RateKey {
  arch: string;
  hidden: number;
  layers: number;
  headDim: number;
  vocab: number;
  params: number;
  seqLen: number;
  batch: number;
  lossChunk: number;
  reclaim: boolean;
  recompute: boolean;
  loraRank: number;
  gradRank: number;
}

export interface RunRate {
  /** The steps it trained, (fromStep, toStep], times batch and sequence length, over `seconds`. */
  tokensPerSecond: number;
  fromStep: number;
  toStep: number;
  /** Wall time of the training loop, its checkpoints and held-out scoring included. */
  seconds: number;
  /** When the run ended or stopped (ISO 8601). */
  ended: string;
  key: RateKey;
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
  flags: {
    name: string;
    alias?: string | null;
    type?: string;
    path?: string | null;
    loadsCode?: readonly string[];
  }[];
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
 * A folder paths may be written relative to without naming the machine: not
 * the filesystem root, and not a folder above the home folder (the climb from
 * there back down names the user).
 */
function shareable(dir: string): boolean {
  const home = homedir();
  return dirname(dir) !== dir &&
    !(home !== dir && home.startsWith(dir.endsWith(sep) ? dir : dir + sep));
}

/** The nearest folder holding both, or null across drives. */
function commonDir(a: string, b: string): string | null {
  let d = a;
  for (;;) {
    const rel = relative(d, b);
    if (!isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + sep)) return d;
    if (dirname(d) === d) return null;
    d = dirname(d);
  }
}

/**
 * How a file written in `fromDir` (a data card) names `abs` without naming the
 * machine, by the rule the manifest's paths follow: relative when the folder
 * they share is shareable, otherwise the file's name alone.
 */
export function sharedPath(fromDir: string, abs: string): string {
  const c = commonDir(fromDir, abs);
  return c !== null && shareable(c) ? toSlash(relative(fromDir, abs)) : basename(abs);
}

const depth = (from: string, to: string) => {
  const rel = relative(from, to);
  return rel === "" ? 0 : rel.split(sep).length;
};

/**
 * The argv with every path value made relative to the tree root (see the file
 * header), which flags hold paths, and each input file by its stored value. An
 * output path is always a path. An input value is a path when it is absolute or
 * names something on disk; a relative value naming nothing (a Hugging Face id)
 * or a URL stays as given.
 */
export function relativizeArgv(
  cmd: FlagSpec,
  argv: string[],
  cwd: string,
  base: string,
): {
  argv: string[];
  pathFlags: string[];
  rootUp: number | null;
  external: string[];
  files: { abs: string; stored: string }[];
} {
  // First pass: which values are paths, and the tree root they share.
  const found: { flag: string; abs: string; output: boolean }[] = [];
  const isPath = (f: FlagSpec["flags"][number], p: string) =>
    isOutput(f.path) || isAbsolute(p) ||
    (!/^[a-z]+:\/\//i.test(p) && p.length > 0 && existsSync(resolve(cwd, p)));
  mapValues(cmd, argv, (f, value) => {
    if (f.path && value.split(",").every((p) => isPath(f, p))) {
      for (const p of value.split(",")) {
        found.push({ flag: f.name, abs: resolve(cwd, p), output: isOutput(f.path) });
      }
    }
    return value;
  });
  let root: string | null = shareable(base) ? base : null;
  const externalAbs = new Set<string>();
  for (const { abs } of found) {
    const c = root === null ? null : commonDir(root, abs);
    if (c !== null && shareable(c)) root = c;
    else externalAbs.add(abs);
  }
  const store = (abs: string) =>
    externalAbs.has(abs) || root === null ? basename(abs) : toSlash(relative(root, abs));

  const pathFlags = new Set(found.map((x) => x.flag));
  const out = mapValues(
    cmd,
    argv,
    (f, value) =>
      pathFlags.has(f.name) ? value.split(",").map((p) => store(resolve(cwd, p))).join(",") : value,
  );
  return {
    argv: out,
    pathFlags: [...pathFlags],
    rootUp: root === null ? null : depth(root, base),
    external: [...new Set([...externalAbs].map((abs) => basename(abs)))],
    files: found.filter((x) => !x.output).map((x) => ({ abs: x.abs, stored: store(x.abs) })),
  };
}

const fromSlash = (root: string, rel: string) => join(root, ...rel.split("/"));

/**
 * Why a stored path value cannot be trusted under a root: the manifest promises
 * relative paths without `..`, so anything else came from somewhere else.
 */
function unsafeValue(value: string): string | null {
  if (value === "") return "is empty";
  if (isAbsolute(value) || /^[a-zA-Z]:/.test(value) || value.startsWith("~")) {
    return "is absolute, and a run manifest holds only relative paths";
  }
  if (value.includes("\\")) return "uses a backslash; a run manifest separates with /";
  if (value.split("/").includes("..")) return "climbs out of --root with ..";
  return null;
}

/**
 * Refuse an entry from a manifest someone else may have written before it runs.
 * Every comma-separated part of every value of a flag the CLI declares a path
 * is checked. A part the manifest lists as a path must be relative, without
 * `..`, so it resolves inside `root`. A part it does not list stays raw and
 * would be read relative to the process's cwd, so it passes only as a Hugging
 * Face dataset id (`owner/name`, the one non-path value a path flag takes:
 * chat-corpus --data) that names nothing on disk under `root` or `cwd`.
 * Anything else, a URL included, is refused. An output must be listed, and
 * every stamp key must be a contained path. The CLI's own flag definitions
 * decide which flags are paths, so a new path flag is covered without a list.
 * A flag marked `loadsCode` takes only its built-in values: anything else would
 * be imported, and a manifest never decides what code runs.
 */
export function checkContained(cmd: FlagSpec, entry: RunEntry, root: string, cwd: string): void {
  const listed = new Set(entry.pathFlags);
  const hfId = /^[A-Za-z0-9][\w.-]*\/[A-Za-z0-9][\w.-]*$/;
  mapValues(cmd, entry.argv, (f, value) => {
    // Decided by the flag's kind, not the value's shape: the loader imports any
    // file name and any file: URL, query and hash included.
    if (f.loadsCode && !f.loadsCode.includes(value.trim())) {
      throw new UsageError(
        `--${f.name} ${value} is not one of its built-in values (${f.loadsCode.join(", ")}), ` +
          `and anything else is imported as code; rerun never loads code a manifest names. ` +
          `Read it, then run the command yourself`,
      );
    }
    if (!f.path) return value;
    if (!listed.has(f.name) && isOutput(f.path)) {
      throw new UsageError(
        `--${f.name} ${value} is an output the manifest does not list in pathFlags; refusing to write it`,
      );
    }
    for (const p of value.split(",")) {
      const why = listed.has(f.name)
        ? unsafeValue(p)
        : !hfId.test(p) || p.split("/").includes("..")
        ? "is not listed in pathFlags and is not a Hugging Face dataset id"
        : existsSync(resolve(root, p)) || existsSync(resolve(cwd, p))
        ? "is not listed in pathFlags but names a local file"
        : null;
      if (why) throw new UsageError(`--${f.name} ${p} ${why}; refusing to run this entry`);
    }
    return value;
  });
  for (const key of Object.keys(entry.stamps)) {
    const why = unsafeValue(key);
    if (why) throw new UsageError(`the stamp for ${key} ${why}; refusing to run this entry`);
  }
}

/** The entry's argv with its path values resolved under the tree root `root`. */
export function resolveArgv(cmd: FlagSpec, entry: RunEntry, root: string): string[] {
  const paths = new Set(entry.pathFlags);
  return mapValues(
    cmd,
    entry.argv,
    (f, v) => paths.has(f.name) ? v.split(",").map((p) => fromSlash(root, p)).join(",") : v,
  );
}

/** The tree root of an entry the manifest at `manifestFile` holds, or null when it does not say. */
export function treeRoot(entry: RunEntry, manifestFile: string): string | null {
  if (entry.rootUp === null) return null;
  let d = dirname(manifestFile);
  for (let i = 0; i < entry.rootUp; i++) d = dirname(d);
  return d;
}

/**
 * The entry as a manifest at `exportFile` holds it, its files still under
 * `root`. The tree root moves up to hold the export too, unless that would leak
 * a home path; then `rootUp` is null and a rerun needs --root.
 */
export function rebaseEntry(
  cmd: FlagSpec,
  entry: RunEntry,
  root: string,
  exportFile: string,
): RunEntry {
  const exportDir = dirname(exportFile);
  const next = commonDir(root, exportDir);
  if (next === null || !shareable(next)) return { ...entry, rootUp: null };
  const prefix = toSlash(relative(next, root));
  const ext = new Set(entry.external);
  const move = (p: string) => (prefix === "" || ext.has(p) ? p : `${prefix}/${p}`);
  const paths = new Set(entry.pathFlags);
  return {
    ...entry,
    rootUp: depth(next, exportDir),
    argv: mapValues(
      cmd,
      entry.argv,
      (f, v) => paths.has(f.name) ? v.split(",").map(move).join(",") : v,
    ),
    stamps: Object.fromEntries(Object.entries(entry.stamps).map(([p, id]) => [move(p), id])),
  };
}

/** The `.id` stamp of each `.tokens` input, keyed by its value in the argv. */
export function stampsOf(
  files: { abs: string; stored: string }[],
): Record<string, TokenFileId | null> {
  const stamps: Record<string, TokenFileId | null> = {};
  for (const { abs, stored } of files) {
    if (!abs.endsWith(".tokens")) continue;
    const id = `${abs}.id`;
    stamps[stored] = existsSync(id) ? JSON.parse(readFileSync(id, "utf8")) as TokenFileId : null;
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

const RATE_KEY_TYPES: Record<keyof RateKey, "string" | "number" | "boolean"> = {
  arch: "string",
  hidden: "number",
  layers: "number",
  headDim: "number",
  vocab: "number",
  params: "number",
  seqLen: "number",
  batch: "number",
  lossChunk: "number",
  reclaim: "boolean",
  recompute: "boolean",
  loraRank: "number",
  gradRank: "number",
};

/** A rate a dry run can divide by: anyone may write a manifest. */
function validRate(r: RunRate): boolean {
  const key = r?.key as unknown as Record<string, unknown> | undefined;
  return Number.isFinite(r?.tokensPerSecond) && r.tokensPerSecond > 0 &&
    Number.isInteger(r.fromStep) && Number.isInteger(r.toStep) && r.toStep > r.fromStep &&
    Number.isFinite(r.seconds) && typeof r.ended === "string" &&
    typeof key === "object" && key !== null &&
    Object.entries(RATE_KEY_TYPES).every(([k, t]) => typeof key[k] === t);
}

/** Parse a manifest file's text, refusing anything that is not format 1. */
export function parseManifest(text: string, path: string): RunManifest {
  let m: RunManifest;
  try {
    m = JSON.parse(text) as RunManifest;
  } catch (e) {
    throw new UsageError(`cannot read run manifest ${path} (${e}); fix or remove it`);
  }
  const strings = (x: unknown) => Array.isArray(x) && x.every((t) => typeof t === "string");
  const valid = m?.format === MANIFEST_FORMAT && Array.isArray(m.runs) && m.runs.length > 0 &&
    m.runs.every((e) =>
      typeof e?.command === "string" && strings(e.argv) && strings(e.pathFlags) &&
      strings(e.external) && typeof e.stamps === "object" && e.stamps !== null &&
      (e.rootUp === null || (Number.isInteger(e.rootUp) && e.rootUp >= 0)) &&
      (e.rate === undefined || validRate(e.rate))
    );
  if (!valid) {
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

/** Change the running command's manifest entry, and write the file when its folder exists. */
function updateActive(fn: (entry: RunEntry) => void): void {
  if (!active) return;
  fn(active.manifest.runs[active.manifest.runs.length - 1]);
  // A manifest whose folder the run has not made yet is written when it ends.
  if (!existsSync(dirname(active.path))) return;
  writeFileSync(active.path, JSON.stringify(active.manifest, null, 2) + "\n");
}

/** Record the GPU adapter in the running command's manifest entry. */
export function noteAdapter(description: string, vendor: string, architecture: string): void {
  updateActive((e) => (e.machine.adapter = { description, vendor, architecture }));
}

/**
 * Record a training run's measured rate in its manifest entry. A rate that
 * parseManifest refuses is not written, and the false return says so: the
 * manifest must stay readable for the run's resume and rerun.
 */
export function noteRate(rate: RunRate): boolean {
  if (!validRate(rate)) return false;
  updateActive((e) => (e.rate = rate));
  return true;
}
