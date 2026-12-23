// Hugging Face dataset resolution. Preview uses the Datasets Server JSON API
// (cheap, uniform across Parquet/JSONL/CSV); training downloads the actual data
// files (the auto-converted Parquet the Datasets Server exposes, or a direct
// file URL) and parses them locally: see parse.ts. At the end, the model repo
// side that fetch-model uses: a repo's .gguf files and their download.

import { createHash } from "node:crypto";
import { closeSync, openSync, renameSync, rmSync, writeSync } from "node:fs";

const DS = "https://datasets-server.huggingface.co";
const HUB = "https://huggingface.co";
const DATA_EXT = /\.(jsonl|json|txt|csv|parquet|tsv)(\?|$)/i;

export interface Resolved {
  kind: "repo" | "file";
  id: string; // "owner/name" for repo; the file URL for file
  url: string; // original
}

/** Parse a HF dataset URL (or "owner/name", or a direct file URL) into a target. */
export function resolveDataset(input: string): Resolved {
  const url = input.trim();
  if (DATA_EXT.test(url) && /^https?:\/\//i.test(url)) return { kind: "file", id: url, url };

  // https://huggingface.co/datasets/owner/name[/...]
  const m = url.match(/huggingface\.co\/datasets\/([^/\s]+\/[^/\s?#]+)/i);
  if (m) return { kind: "repo", id: decodeURIComponent(m[1]), url };

  // Bare "owner/name".
  if (/^[^/\s]+\/[^/\s]+$/.test(url)) return { kind: "repo", id: url, url };

  if (/^https?:\/\//i.test(url)) return { kind: "file", id: url, url };
  throw new Error(`Not a recognizable Hugging Face dataset URL: ${input}`);
}

export function hfHeaders(token?: string): Record<string, string> {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function getJSON(url: string, token?: string): Promise<unknown> {
  const r = await fetch(url, { headers: hfHeaders(token) });
  if (!r.ok) {
    const body = await r.text().catch(() => "");
    throw new Error(
      `HF request failed ${r.status} ${r.statusText} for ${url}: ${body.slice(0, 300)}`,
    );
  }
  return r.json();
}

/** The license a dataset's Hub metadata declares (`cardData.license`, a string
 * or a list), or "unknown" when it declares none. */
export function licenseOf(meta: unknown): string {
  const license = (meta as { cardData?: { license?: unknown } | null })?.cardData?.license;
  const list = (Array.isArray(license) ? license : [license])
    .filter((l): l is string => typeof l === "string" && l.length > 0);
  return list.length > 0 ? list.join(", ") : "unknown";
}

/** A dataset's declared license and its repo's current `main` commit, for its data card. */
export async function fetchDatasetInfo(
  id: string,
  token?: string,
): Promise<{ license: string; hubMainSha: string }> {
  const meta = await getJSON(`${HUB}/api/datasets/${id}`, token);
  const sha = (meta as { sha?: unknown }).sha;
  return { license: licenseOf(meta), hubMainSha: typeof sha === "string" ? sha : "unknown" };
}

export interface SplitInfo {
  configs: string[];
  splits: string[]; // splits available for the default/first config
  byConfig: Record<string, string[]>;
}

/** List configs (subsets) and splits for a dataset. */
export async function fetchSplits(id: string, token?: string): Promise<SplitInfo> {
  const data = await getJSON(`${DS}/splits?dataset=${encodeURIComponent(id)}`, token) as {
    splits: { config: string; split: string }[];
  };
  const byConfig: Record<string, string[]> = {};
  for (const s of data.splits) (byConfig[s.config] ??= []).push(s.split);
  const configs = Object.keys(byConfig);
  return { configs, splits: byConfig[configs[0]] ?? [], byConfig };
}

export interface FirstRows {
  features: string[];
  rows: unknown[];
}

/** Up to 100 sample rows + column names, for the wizard preview. */
export async function fetchFirstRows(
  id: string,
  config: string,
  split: string,
  token?: string,
): Promise<FirstRows> {
  const q = `dataset=${encodeURIComponent(id)}&config=${encodeURIComponent(config)}&split=${
    encodeURIComponent(split)
  }`;
  const data = await getJSON(`${DS}/first-rows?${q}`, token) as {
    features: { name: string }[];
    rows: { row: unknown }[];
  };
  return {
    features: data.features.map((f) => f.name),
    rows: data.rows.map((r) => r.row),
  };
}

/** Direct Parquet file URLs for a config/split (HF's canonical raw data). */
export async function fetchParquetUrls(
  id: string,
  config: string,
  split: string,
  token?: string,
): Promise<string[]> {
  const data = await getJSON(`${DS}/parquet?dataset=${encodeURIComponent(id)}`, token) as {
    parquet_files: { config: string; split: string; url: string }[];
  };
  return data.parquet_files
    .filter((f) => f.config === config && f.split === split)
    .map((f) => f.url);
}

export interface RepoFile {
  path: string;
  size: number;
  url: string; // resolve URL to download the raw file
}

/**
 * Enumerate a dataset repo's file tree and return the original data files
 * (jsonl/json/csv/tsv/txt/parquet). This is the fallback for datasets the
 * Datasets Server never auto-converted to Parquet (unconvertible layouts, or
 * gated/private repos): list the repo, then download the source files directly.
 * When `split` is given, prefer files whose path names that split (train/…);
 * otherwise return every data file found. Order is smallest-first so a bounded
 * run pulls whole files rather than a fraction of one giant shard.
 */
export async function fetchRepoDataFiles(
  id: string,
  split?: string,
  token?: string,
): Promise<RepoFile[]> {
  const tree = await getJSON(
    `${HUB}/api/datasets/${id}/tree/main?recursive=true`,
    token,
  ) as { type: string; path: string; size?: number }[];
  const files = tree
    .filter((e) => e.type === "file" && DATA_EXT.test(e.path))
    .map((e) => ({
      path: e.path,
      size: e.size ?? 0,
      url: `${HUB}/datasets/${id}/resolve/main/${
        e.path.split("/").map(encodeURIComponent).join("/")
      }`,
    }))
    .sort((a, b) => a.size - b.size);
  if (split) {
    const named = files.filter((f) => new RegExp(`(^|[/_.-])${split}([/_.-]|$)`, "i").test(f.path));
    if (named.length) return named;
  }
  return files;
}

/** Optional total row count for a config/split (nice-to-have; may be absent). */
export async function fetchNumRows(
  id: string,
  config: string,
  split: string,
  token?: string,
): Promise<number | undefined> {
  try {
    const data = await getJSON(`${DS}/size?dataset=${encodeURIComponent(id)}`, token) as {
      size: { splits: { config: string; split: string; num_rows: number }[] };
    };
    return data.size.splits.find((s) => s.config === config && s.split === split)?.num_rows;
  } catch {
    return undefined;
  }
}

// --- Model repos (fetch-model) ---------------------------------------------------

/** "owner/name" from a model repo id or a huggingface.co model URL. */
export function resolveModelRepo(input: string): string {
  const s = input.trim();
  if (/huggingface\.co\/datasets\//i.test(s)) {
    throw new Error(`${input} is a dataset, not a model repo`);
  }
  const m = s.match(/huggingface\.co\/([^/\s?#]+\/[^/\s?#]+)/i);
  let id = s;
  try {
    if (m) id = decodeURIComponent(m[1]);
  } catch {
    // A malformed escape: refused below, like any other id that is not owner/name.
  }
  // The same rule for an id from a URL as for a plain one, so an encoded slash
  // or a `..` never becomes part of an API path.
  const ok = /^[\w.-]+\/[\w.-]+$/.test(id) && id.split("/").every((p) => p !== "." && p !== "..");
  if (ok) return id;
  throw new Error(`not a Hugging Face model repo: ${input} (expected owner/name)`);
}

/** One entry of `/api/models/<id>/tree/main`, as the Hub returns it. */
export interface TreeEntry {
  type: string;
  path: string;
  size?: number;
  lfs?: { oid: string; size: number };
}

/**
 * A model repo's file tree, or null when the Hub answers 401 or 404: it gives
 * 401 for a repo that does not exist as well as for a private or gated one,
 * and no token is sent, so only public repos can be read.
 */
export async function fetchModelTree(id: string, hub = HUB): Promise<TreeEntry[] | null> {
  const url = `${hub}/api/models/${id}/tree/main?recursive=true`;
  const r = await fetch(url);
  if (r.status === 401 || r.status === 404) return null;
  if (!r.ok) throw new Error(`HF request failed ${r.status} ${r.statusText} for ${url}`);
  return await r.json() as TreeEntry[];
}

/** A file to download: its path in the repo, its size, and its sha256 when it is stored in LFS. */
export interface ModelFile {
  path: string;
  bytes: number;
  sha256: string | null;
}

/** A .gguf in the repo, with the size of its `.optstate` sidecar when the repo has one. */
export interface GgufEntry extends ModelFile {
  optstateBytes: number | null;
}

export type ModelSelection =
  | {
    model: ModelFile;
    optstate: ModelFile | null;
    tokenizer: ModelFile | null;
    ggufs: GgufEntry[];
  }
  | { error: string; ggufs: GgufEntry[] };

const mb = (bytes: number) => `${(bytes / 1e6).toFixed(1)} MB`;

/** The repo's .gguf files, one line each with its size and its optimizer state's. */
export function ggufLines(ggufs: GgufEntry[]): string[] {
  return ggufs.map((g) =>
    `  ${g.path}  ${mb(g.bytes)}${
      g.optstateBytes === null ? "" : ` (its .optstate: ${mb(g.optstateBytes)})`
    }`
  );
}

/** What `fetch-model --list --json` prints: the desktop app's guide reads it. */
export function ggufListDoc(id: string, ggufs: GgufEntry[]) {
  return {
    repo: id,
    ggufs: ggufs.map((g) => ({ file: g.path, bytes: g.bytes, optstateBytes: g.optstateBytes })),
  };
}

/**
 * Which files fetch-model downloads from a repo's tree: the named .gguf, or
 * the only one; its `.optstate` sidecar when the repo has it; and
 * `tokenizer.json` from the same folder, or else from the repo's root. A repo
 * with no .gguf, a name that is not one of them, or several with none named is
 * an error that says what to do.
 */
export function selectModelFiles(id: string, tree: TreeEntry[], file?: string): ModelSelection {
  const files = tree.filter((e) => e.type === "file");
  const find = (path: string): ModelFile | null => {
    const e = files.find((f) => f.path === path);
    return e
      ? { path: e.path, bytes: e.lfs?.size ?? e.size ?? 0, sha256: e.lfs?.oid ?? null }
      : null;
  };
  const ggufs: GgufEntry[] = files.filter((e) => /\.gguf$/i.test(e.path)).map((e) => ({
    ...find(e.path)!,
    optstateBytes: find(`${e.path}.optstate`)?.bytes ?? null,
  }));
  if (ggufs.length === 0) {
    return {
      ggufs,
      error: `${id} has no .gguf file. Convert its checkpoint with llama.cpp's ` +
        `convert_hf_to_gguf.py first, then pass the GGUF to inspect (agents.md, ` +
        `"Fine-tune a downloaded checkpoint").`,
    };
  }
  const list = ggufLines(ggufs).join("\n");
  let model: ModelFile | undefined;
  if (file) {
    model = ggufs.find((g) => g.path === file);
    if (!model) {
      return { ggufs, error: `${id} has no .gguf named ${file}. Its .gguf files:\n${list}` };
    }
  } else if (ggufs.length === 1) {
    model = ggufs[0];
  } else {
    return {
      ggufs,
      error: `${id} has ${ggufs.length} .gguf files: pass one with --file.\n${list}`,
    };
  }
  const dir = model.path.slice(0, model.path.lastIndexOf("/") + 1);
  return {
    ggufs,
    model: { path: model.path, bytes: model.bytes, sha256: model.sha256 },
    optstate: find(`${model.path}.optstate`),
    tokenizer: find(`${dir}tokenizer.json`) ?? find("tokenizer.json"),
  };
}

/** Where a repo file's bytes are served. */
export function modelFileUrl(id: string, path: string, hub = HUB): string {
  return `${hub}/${id}/resolve/main/${path.split("/").map(encodeURIComponent).join("/")}`;
}

/**
 * Download one repo file to `dest` through `<dest>.part`, renamed only once
 * every byte is in and checked against the tree: its size, and its sha256 when
 * the file is in LFS. A failure removes the part file; a kill leaves it, and
 * the next fetch writes it again. Either way nothing appears at `dest` that a
 * command would read as the model.
 */
export async function downloadModelFile(
  url: string,
  dest: string,
  f: ModelFile,
  progress: (done: number) => void = () => {},
): Promise<void> {
  const part = `${dest}.part`;
  const fd = openSync(part, "w");
  let open = true;
  try {
    const r = await fetch(url);
    if (!r.ok || !r.body) throw new Error(`download failed ${r.status} ${r.statusText} for ${url}`);
    const hash = createHash("sha256");
    let done = 0;
    for await (const chunk of r.body) {
      writeSync(fd, chunk);
      hash.update(chunk);
      done += chunk.length;
      progress(done);
    }
    closeSync(fd);
    open = false;
    if (done !== f.bytes) {
      throw new Error(`${f.path}: got ${done} bytes, the repo lists ${f.bytes}`);
    }
    const sha = hash.digest("hex");
    if (f.sha256 && sha !== f.sha256) {
      throw new Error(`${f.path}: sha256 ${sha} does not match the repo's ${f.sha256}`);
    }
    renameSync(part, dest);
  } catch (e) {
    if (open) closeSync(fd);
    rmSync(part, { force: true });
    throw e;
  }
}
