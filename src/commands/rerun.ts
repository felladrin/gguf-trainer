// `rerun`: run a job again from its run manifest (`<out>.run.json`), on this
// machine or another, or export the manifest for someone else to run.
//
// The manifest stores paths relative to the run's tree root, so the same data
// laid out the same way under --root re-runs the same configuration. A manifest
// may come from someone else, so nothing runs that reads or writes outside the
// root: see checkContained. A pretrain or finetune re-run on the same machine and
// adapter is bit-exact, also when the original was stopped and resumed
// (tests/eval-every.ts, tests/resume-bit-exact.ts). Elsewhere, and for the other
// commands, only the configuration is the same: adapters can round differently.

import { dirname, resolve } from "node:path";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import {
  checkContained,
  parseManifest,
  rebaseEntry,
  resolveArgv,
  type RunEntry,
  stampMismatch,
  treeRoot,
} from "../train/manifest.ts";
import type { Command, Values } from "../cli/args.ts";
import { UsageError } from "../cli/args.ts";

function fail(msg: string): never {
  throw new UsageError(msg);
}

/**
 * The manifest's own folder, when every file of the entry is under it. Anything
 * else needs --root: a manifest can come from anyone, so the folder a run reads
 * and writes is one the person running it names.
 */
function defaultRoot(entry: RunEntry, manifestFile: string): string {
  if (entry.external.length > 0) {
    fail(
      `the run read ${entry.external.join(", ")} from outside its folder, so the manifest holds ` +
        `only the file name; put them in one folder with the run's other files and pass --root`,
    );
  }
  const root = treeRoot(entry, manifestFile);
  if (root === null) {
    fail("the manifest does not say where its files are; pass --root, the folder holding them");
  }
  if (root !== dirname(manifestFile)) {
    fail(
      `the run's files start ${entry.rootUp} folder(s) above the manifest; pass --root ${root} to use them there`,
    );
  }
  return root;
}

async function run(v: Values) {
  const manifestFile = resolve(v.str("manifest"));
  if (!existsSync(manifestFile)) fail(`no run manifest at ${manifestFile}`);
  const manifest = parseManifest(readFileSync(manifestFile, "utf8"), manifestFile);
  const n = v.num("entry");
  if (!Number.isInteger(n) || n < 1 || n > manifest.runs.length) {
    fail(`--entry must be 1 to ${manifest.runs.length}, got ${n}`);
  }
  const given = v.opt("root");
  // A dynamic import: the registry lists this command, so a static one would be a cycle.
  const { COMMANDS } = await import("../cli/registry.ts");
  const find = (name: string) => {
    const cmd = COMMANDS.find((c) => c.name === name && c.name !== "rerun");
    if (!cmd) fail(`${manifestFile} records a "${name}" run, which this CLI has no command for`);
    return cmd;
  };

  const exportTo = v.opt("export");
  if (exportTo !== undefined) {
    const file = resolve(exportTo);
    const runs = manifest.runs.map((e, i) => {
      const root = given !== undefined ? resolve(given) : treeRoot(e, manifestFile);
      if (root === null) {
        fail(
          `entry ${i + 1} does not say where its files are; pass --root, the folder holding them`,
        );
      }
      return rebaseEntry(find(e.command), e, root, file);
    });
    writeFileSync(file, JSON.stringify({ ...manifest, runs }, null, 2) + "\n");
    console.log(
      `Exported ${runs.length} run(s) to ${exportTo}. Re-run it with: rerun --manifest ${exportTo}` +
        (runs.some((e) => e.rootUp !== 0 || e.external.length > 0) ? " --root DIR" : ""),
    );
    return;
  }

  const entry = manifest.runs[n - 1];
  const cmd = find(entry.command);
  const root = given !== undefined ? resolve(given) : defaultRoot(entry, manifestFile);
  checkContained(cmd, entry, root, process.cwd());
  const mismatch = stampMismatch(entry, root);
  if (mismatch !== null) fail(mismatch);
  const argv = resolveArgv(cmd, entry, root);
  // stderr: a --json entry's stdout carries only its own JSON.
  console.error(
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
  details: `Every command that writes --out or --out-dir also writes <out>.run.json when it starts
(when it succeeds, if the folder of --out does not exist yet):
the argv with paths relative to that file, the CLI, Bun and webgpu versions, each .tokens
input's .id stamp, the seed, and the machine (platform, OS release, and the GPU adapter once
one opens). It holds no absolute path, home path, environment, token or user name: paths are
relative to the nearest folder holding the run's files, and a file whose folder would name the
home folder (data under it, output under the OS temp folder) is stored as its name alone. A
run with --resume naming its own --out appends an entry, so the original argv and each
resume's are kept; a --resume from another file starts a new manifest. A --dry-run writes
none. The GGUF run record stays the only record of the schedule.

rerun rebuilds entry --entry (1, the original run, by default) with its paths resolved under
--root, refuses when a recorded .tokens file's stamp does not match the file found there, and
runs it. --root may be left out only when every file is under the manifest's folder. A manifest
can come from anyone, so rerun checks every comma-separated part of every path flag's value.
It refuses a part that is absolute or climbs out of --root with .., a part the manifest does
not list as a path unless it is a Hugging Face dataset id naming nothing on disk, an output
the manifest does not list as a path, a value of a code-loading flag other than its
built-in names (grpo --reward: rerun never loads code a manifest names), and a command
this CLI lacks. It
needs a GPU when the recorded command does. The same configuration runs again. For pretrain
and finetune on the same machine and adapter, the result is bit-exact: the same GGUF and
.optstate bytes, also when the original was stopped and resumed. On another machine or
adapter, and for the other commands, that is not claimed: adapters can round differently.

--export writes a copy placed at the export, for example under docs/measurements/, and runs
nothing. Its tree root moves up to hold the export as well, unless that would name the home
folder; then the copy says nothing of where the files are, and running it needs --root.`,
  examples: [
    "rerun --manifest out/base.gguf.run.json --root .",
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
        "the folder the run's files are under, as the manifest lists them; default: the manifest's folder, when every file is under it",
    },
    {
      name: "export",
      type: "string",
      placeholder: "PATH",
      path: "file-out",
      describe: "write a copy to share at this path instead of running",
    },
  ],
  run: run,
};
