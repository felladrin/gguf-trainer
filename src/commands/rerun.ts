// `rerun`: run a job again from its run manifest (`<out>.run.json`), on this
// machine or another, or export the manifest for someone else to run.
//
// The manifest stores paths relative to its own folder, so the same data laid
// out the same way under --root re-runs the same configuration. Bit-exactness is
// not claimed: the seeds are the same, but kernels and data order may differ.

import { dirname, resolve } from "node:path";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { parseManifest, rebaseEntry, resolveArgv, stampMismatch } from "../train/manifest.ts";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";

function fail(msg: string): never {
  throw new UsageError(msg);
}

async function run(v: Values) {
  const manifestFile = resolve(v.str("manifest"));
  if (!existsSync(manifestFile)) fail(`no run manifest at ${manifestFile}`);
  const manifest = parseManifest(readFileSync(manifestFile, "utf8"), manifestFile);
  const n = v.num("entry");
  if (!Number.isInteger(n) || n < 1 || n > manifest.runs.length) {
    fail(`--entry must be 1 to ${manifest.runs.length}, got ${n}`);
  }
  const root = resolve(v.opt("root") ?? dirname(manifestFile));
  // A dynamic import: the registry lists this command, so a static one would be a cycle.
  const { COMMANDS } = await import("../cli/registry.ts");
  const find = (name: string) => {
    const cmd = COMMANDS.find((c) => c.name === name && c.name !== "rerun");
    if (!cmd) fail(`${manifestFile} records a "${name}" run, which this CLI has no command for`);
    return cmd;
  };

  const exportTo = v.opt("export");
  if (exportTo !== undefined) {
    const base = dirname(resolve(exportTo));
    const runs = manifest.runs.map((e) => rebaseEntry(find(e.command), e, root, base));
    writeFileSync(resolve(exportTo), JSON.stringify({ ...manifest, runs }, null, 2) + "\n");
    console.log(
      `Exported ${runs.length} run(s) to ${exportTo}, paths relative to ${base}. ` +
        `Re-run it with: rerun --manifest ${exportTo} [--root DIR]`,
    );
    return;
  }

  const entry = manifest.runs[n - 1];
  const cmd = find(entry.command);
  const mismatch = stampMismatch(entry, root);
  if (mismatch !== null) fail(mismatch);
  const argv = resolveArgv(cmd, entry, root);
  console.log(
    `Re-running entry ${n} of ${manifest.runs.length}: ${entry.command} ${argv.join(" ")}`,
  );
  const { runWithManifest } = await import("../cli/run-manifest.ts");
  await runWithManifest(cmd, argv);
}

export const rerunCommand: Command = {
  name: "rerun",
  group: "train",
  gpu: false,
  summary: "Run a job again from its run manifest, or export the manifest to share.",
  details: `Every command that writes --out or --out-dir also writes <out>.run.json when it starts:
the argv with paths relative to that file, the CLI, Bun and webgpu versions, each .tokens
input's .id stamp, the seed, and the machine (platform, OS release, and the GPU adapter once
one opens). It holds no absolute path, environment, token or user name. A resume appends an
entry, so the original argv and each resume's are kept; the GGUF run record stays the only
record of the schedule.

rerun rebuilds entry --entry (1, the original run, by default) with its paths resolved under
--root (the manifest's folder by default), refuses when a recorded .tokens file's stamp does
not match the file found there, and runs it. It needs a GPU when the recorded command does.
The same configuration runs again; bit-exact results are not claimed.

--export writes a copy with paths relative to the export's own folder, for example under
docs/measurements/, and runs nothing.`,
  examples: [
    "rerun --manifest out/base.gguf.run.json",
    "rerun --manifest out/base.gguf.run.json --export docs/measurements/base.run.json",
    "rerun --manifest docs/measurements/base.run.json --root ~/gguf-trainer",
  ],
  flags: [
    {
      name: "manifest",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the <out>.run.json a run wrote, or an exported copy",
    },
    {
      name: "entry",
      type: "number",
      default: 1,
      describe: "which run in the manifest: 1 is the original, later ones are its resumes",
    },
    {
      name: "root",
      type: "string",
      placeholder: "DIR",
      path: "dir-in",
      describe:
        "the folder the manifest's relative paths start from; default: the manifest's folder",
    },
    {
      name: "export",
      type: "string",
      placeholder: "PATH",
      path: "file-out",
      describe: "write a copy with paths relative to this file's folder instead of running",
    },
  ],
  run: run,
};
