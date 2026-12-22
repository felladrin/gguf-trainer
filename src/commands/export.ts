// Re-export a trained checkpoint under its release name, plus deployment quants.
//
// A checkpoint carries whatever `general.name` the training run was launched
// with ("gemma3-96m-base"), which is a run label, not a model name. Publishing
// wants the release name in the metadata, and quantized copies next to the f32
// master. This reads the checkpoint back through the normal loader and writes
// each requested quant, so the weights make the same round trip llama.cpp does.
//
// Defaults: the output directory is the input's, quants are f32,q8_0,q4_0. The f32 copy
// is byte-compared against the source tensor data, so a silent corruption in the
// round trip fails the run instead of shipping.
//
// Any chat template in the source is carried over (a base model has none; an
// instruct checkpoint does). The optimizer sidecar is copied only on request
// (--copy-optstate), beside the f32 export, since only that one can continue
// training.

import { readGGUFFile, writeGGUFFile } from "../gguf/gguf.ts";
import { copyFileSync, existsSync, realpathSync, renameSync, rmSync, statSync } from "node:fs";
import { basename, dirname, resolve } from "node:path";
import { withTrailingSep } from "../io.ts";
import { modelFromGGUF } from "../export/load-gguf.ts";
import { parseQuantList } from "../gguf/quantize.ts";
import { readRunRecord } from "../train/run-record.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";

function die(msg: string): never {
  throw new UsageError(msg);
}

async function run(v: Values) {
  const inPath = v.str("model");
  const name = v.str("name");
  const outDir = withTrailingSep(v.opt("out-dir") ?? dirname(inPath));
  // Only a folder the user named: the default is the model's own folder, and a
  // missing one there is a wrong --model, which the read below reports as such.
  if (v.has("out-dir") && !existsSync(outDir)) {
    throw new UsageError(`the folder of --out-dir does not exist: ${resolve(outDir)}`);
  }
  const quants = parseQuantList(v.str("quants"));
  // Checked before any export work, so a release that cannot be made resumable
  // stops here rather than after minutes of quantizing.
  const sidecar = `${inPath}.optstate`;
  if (v.bool("copy-optstate")) {
    if (!quants.includes("f32")) {
      die("--copy-optstate needs f32 in --quants: only the f32 export can continue training");
    }
    if (!existsSync(sidecar)) {
      die(
        `--copy-optstate: there is no optimizer state at ${sidecar}, so there is nothing to copy. ` +
          `Drop the flag, or export a checkpoint that has its .optstate beside it`,
      );
    }
  }

  const source = await readGGUFFile(inPath).catch(unreadable(`cannot read ${inPath}`));
  const { model, cfg, tokenizer, arch } = modelFromGGUF(source);
  const chatTemplate = source.metadata.get("tokenizer.chat_template") as string | undefined;
  const record = readRunRecord(source);
  if (record.kind === "invalid") die(record.message);
  const run = record.kind === "record" ? record.record : undefined;
  console.log(
    `${inPath}: ${source.tensors.length} tensors, name "${source.metadata.get("general.name")}" ` +
      `-> "${name}"${chatTemplate ? ", chat template carried over" : ", no chat template (base)"}`,
  );

  for (const quant of quants) {
    const path = `${outDir}${name}.${quant.toUpperCase()}.gguf`;
    const written = await writeGGUFFile(
      path,
      arch.exportGGUF(model, tokenizer.export(), cfg, { quant, name, chatTemplate, run }),
    );

    // The file on disk, not the bytes that were meant to reach it.
    const check = await readGGUFFile(path);
    if (check.metadata.get("general.name") !== name) die(`${path}: name did not round-trip`);
    if (check.tensors.length !== source.tensors.length) {
      die(`${path}: ${check.tensors.length} tensors, source has ${source.tensors.length}`);
    }
    // f32 is the resumable master: its weights must be bit-identical to the source,
    // not merely close. The quants are lossy by definition, so only shape is checked.
    if (quant === "f32") {
      for (const t of check.tensors) {
        const src = source.tensors.find((s) => s.name === t.name);
        if (!src) die(`${path}: tensor ${t.name} missing from the source`);
        if (src.data.length !== t.data.length) die(`${path}: ${t.name} size changed`);
        for (let i = 0; i < t.data.length; i++) {
          if (t.data[i] !== src.data[i]) die(`${path}: ${t.name} differs at byte ${i}`);
        }
      }
      console.log(
        `  ${path} (${(written / 1e6).toFixed(0)} MB, ${quant}) tensor bytes identical`,
      );
      settleSidecar(`${path}.optstate`);
    } else {
      console.log(`  ${path} (${(written / 1e6).toFixed(0)} MB, ${quant})`);
    }
  }

  /**
   * Make the sidecar beside the new F32 file match it, right after that file is
   * written: the moment the F32 changes is the moment any older sidecar there
   * stops describing it (agents.md, invariant 2b). Done here rather than after
   * the other quants, so an export that dies in between leaves no mismatch.
   */
  function settleSidecar(target: string) {
    // The F32 output can be the input itself: a downloaded release re-exported
    // in place for its quants (the default --quants include f32, and --out-dir
    // defaults to the input's folder). Its tensor bytes were just checked equal
    // to the source's, so the sidecar beside it still belongs to it.
    if (
      existsSync(target) && existsSync(sidecar) &&
      realpathSync.native(target) === realpathSync.native(sidecar)
    ) {
      console.log(`  ${basename(target)} kept: it is the source model's own optimizer state`);
      return;
    }
    if (v.bool("copy-optstate")) {
      // Temp then rename, like every checkpoint write: an interrupted copy must
      // not leave a truncated sidecar that a resume would accept.
      copyFileSync(sidecar, `${target}.tmp`);
      renameSync(`${target}.tmp`, target);
      console.log(
        `  ${target} (${(statSync(target).size / 1e6).toFixed(0)} MB, optimizer state copied ` +
          `from ${sidecar}, so others can continue training)`,
      );
    } else if (existsSync(target)) {
      // An earlier export with --copy-optstate left it: a resume from the new
      // F32 would load another checkpoint's optimizer state without a word.
      rmSync(target);
      console.log(`  Removed ${basename(target)} (stale: it belonged to an earlier export)`);
    }
  }
}

export const exportCommand: Command = {
  name: "export",
  group: "ship a model",
  gpu: false,
  summary: "Re-export a checkpoint under a release name, with deployment quants.",
  details: `A checkpoint carries whatever name the training run was launched with, which is a run
label, not a model name. This reads the checkpoint back through the normal loader and
writes one file per requested quant under the release name, carrying over any chat
template. The source's run record (gguf_trainer.run.*) is carried over too, so a release
can still be continued.

The f32 copy is byte-compared against the source tensor data before it is accepted: it is
the resumable master, so a silent corruption in the round trip fails the command instead of
shipping.

The optimizer sidecar is copied only with --copy-optstate, to <release>.F32.gguf.optstate
beside the f32 file. Only the f32 export can continue training, so the flag needs f32 in
--quants. Without the flag, a sidecar an earlier export left beside the f32 file is removed,
since it no longer belongs to the weights there. The one exception is an export in place,
where the f32 file IS the --model file (the default --quants and --out-dir do that for a
release named as it already is): its sidecar is the source's own, and it is kept.`,
  examples: [
    "export --model out/run.gguf --name My-Model-95M",
    "export --model run.gguf --name My-Model --quants f32,q8_0 --out-dir release/",
  ],
  flags: [
    {
      name: "model",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the checkpoint to re-export",
    },
    {
      name: "name",
      type: "string",
      placeholder: "NAME",
      required: true,
      describe: "release name; becomes general.name in the GGUF and the filename stem",
    },
    {
      name: "quants",
      type: "string",
      default: "f32,q8_0,q4_0",
      describe: "comma-separated quants to write",
    },
    {
      name: "out-dir",
      type: "string",
      placeholder: "DIR",
      path: "dir-out",
      describe: "output directory (default: alongside the input)",
    },
    {
      name: "copy-optstate",
      type: "boolean",
      default: false,
      describe:
        "also copy <model>.optstate to <release>.F32.gguf.optstate, so others can continue " +
        "training from the release; needs f32 in --quants",
    },
  ],
  run: run,
};
