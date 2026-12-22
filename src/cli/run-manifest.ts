// Run a parsed command with its run manifest written first (src/train/manifest.ts).
//
// Every command that writes an --out or --out-dir gets `<out>.run.json`, except
// a --dry-run; a resume of that same output appends to it. It is written before
// the run when its folder exists, so a run that dies still leaves its
// configuration, and otherwise after the run succeeds: no folder is made for it
// first, or a command's own check for a missing --out folder (pretrain's, before
// its run lock) would never see one. A run refused with a usage error (exit 1)
// never ran, so the previous manifest goes back as it was.

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { release } from "node:os";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type Command, parse, UsageError } from "./args.ts";
import {
  MANIFEST_FORMAT,
  manifestPath,
  outputOf,
  parseManifest,
  relativizeArgv,
  type RunEntry,
  type RunManifest,
  setActiveManifest,
  stampsOf,
} from "../train/manifest.ts";
import { TRAIN_SEEDS } from "../commands/pretrain.ts";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..", "..");

/** The checkout's `git describe`, or "unknown" outside one (the packaged app). */
function cliVersion(): string {
  const git = (args: string[]) => spawnSync("git", ["-C", ROOT, ...args], { encoding: "utf8" });
  const top = git(["rev-parse", "--show-toplevel"]);
  if (top.status !== 0 || resolve(top.stdout.trim()) !== ROOT) return "unknown";
  const d = git(["describe", "--always", "--dirty"]);
  return d.status === 0 ? d.stdout.trim() : "unknown";
}

function webgpuVersion(): string {
  try {
    return String(createRequire(import.meta.url)("webgpu/package.json").version);
  } catch {
    return "unknown";
  }
}

/** The manifest entry for this invocation; paths relative to `base`. */
export function buildEntry(cmd: Command, argv: string[], cwd: string, base: string): RunEntry {
  const v = parse(cmd, argv);
  const rel = relativizeArgv(cmd, argv, cwd, base);
  return {
    command: cmd.name,
    argv: rel.argv,
    pathFlags: rel.pathFlags,
    rootUp: rel.rootUp,
    external: rel.external,
    date: new Date().toISOString(),
    versions: { cli: cliVersion(), bun: Bun.version, webgpu: webgpuVersion() },
    stamps: stampsOf(rel.files),
    seed: cmd.flags.some((f) => f.name === "seed")
      ? v.num("seed")
      : cmd.name === "pretrain" || cmd.name === "finetune"
      ? { ...TRAIN_SEEDS }
      : null,
    machine: { platform: process.platform, arch: process.arch, release: release(), adapter: null },
  };
}

export async function runWithManifest(
  cmd: Command,
  argv: string[],
  cwd = process.cwd(),
): Promise<void> {
  const v = parse(cmd, argv);
  const out = outputOf(cmd, (name) => v.opt(name));
  // A dry run checks the run and starts nothing, so there is nothing to record.
  const dry = cmd.flags.some((f) => f.name === "dry-run") && v.bool("dry-run");
  if (out === null || dry) return await cmd.run(v);

  const path = resolve(cwd, manifestPath(out));
  const previous = existsSync(path) ? readFileSync(path, "utf8") : null;
  const entry = buildEntry(cmd, argv, cwd, dirname(path));
  // Only a run continuing its own output appends. A --resume from another file
  // (a published base, which grpo always takes) starts a new run on this one.
  const resuming = cmd.flags.some((f) => f.name === "resume") && v.given("resume") &&
    resolve(cwd, v.str("resume")) === resolve(cwd, out);
  const manifest: RunManifest = resuming && previous !== null
    ? { ...parseManifest(previous, path), runs: [...parseManifest(previous, path).runs, entry] }
    : { format: MANIFEST_FORMAT, runs: [entry] };
  const early = existsSync(dirname(path));
  if (early) writeFileSync(path, JSON.stringify(manifest, null, 2) + "\n");
  setActiveManifest({ path, manifest });
  try {
    await cmd.run(v);
  } catch (e) {
    if (early && e instanceof UsageError) {
      if (previous === null) rmSync(path, { force: true });
      else writeFileSync(path, previous);
    }
    throw e;
  } finally {
    setActiveManifest(null);
  }
  if (!early) {
    // The command usually made the folder; one that wrote nothing there still
    // gets its record.
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, JSON.stringify(manifest, null, 2) + "\n");
  }
}
