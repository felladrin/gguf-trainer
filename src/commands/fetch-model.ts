// `fetch-model`: download a GGUF from a Hugging Face model repo, with its
// optimizer state and tokenizer, as the first step of continuing or
// fine-tuning a published model.
//
// Only repos that already hold a .gguf: a safetensors checkpoint needs
// llama.cpp's convert_hf_to_gguf.py, which is Python and stays out of this
// tool. Public repos only, as for the dataset commands: no token is sent.

import { existsSync, mkdirSync, statSync } from "node:fs";
import { basename, join } from "node:path";
import { type Command, UsageError, type Values } from "../cli/args.ts";
import { fileSha256 } from "../data/card.ts";
import {
  downloadModelFile,
  fetchModelTree,
  ggufLines,
  ggufListDoc,
  type ModelFile,
  modelFileUrl,
  resolveModelRepo,
  selectModelFiles,
} from "../data/hf.ts";

type Status = "downloaded" | "kept";

/**
 * A file already at `dest` is kept when it is the repo's file (same size, and
 * same sha256 when the repo lists one), and refused otherwise: it is not this
 * command's to overwrite.
 */
async function alreadyThere(dest: string, f: ModelFile): Promise<boolean> {
  if (!existsSync(dest)) return false;
  const size = statSync(dest).size;
  const same = size === f.bytes && (f.sha256 === null || await fileSha256(dest) === f.sha256);
  if (!same) {
    const why = size === f.bytes
      ? "its sha256 is not the repo's"
      : `${size} bytes, the repo's has ${f.bytes}`;
    throw new UsageError(
      `${dest} already exists and is not the repo's ${f.path} (${why}): move it, or choose ` +
        `another --out-dir`,
    );
  }
  return true;
}

/**
 * Download what `selectModelFiles` chose into `outDir`, keeping files already
 * there (see alreadyThere). `hub` is for a test that serves a repo locally.
 */
export async function fetchModelFiles(
  id: string,
  sel: { model: ModelFile; optstate: ModelFile | null; tokenizer: ModelFile | null },
  outDir: string,
  say: (line: string) => void,
  hub?: string,
) {
  mkdirSync(outDir, { recursive: true });
  // The sidecar and the tokenizer first: once the model is renamed into place,
  // its optimizer state is already complete beside it.
  const wanted = [sel.tokenizer, sel.optstate, sel.model].filter((f): f is ModelFile => f !== null);
  // Every file is checked before the first byte: a refusal writes nothing, so
  // no sidecar lands beside a model it does not belong to.
  const kept: boolean[] = [];
  for (const f of wanted) kept.push(await alreadyThere(join(outDir, basename(f.path)), f));
  const files: { path: string; bytes: number; status: Status }[] = [];
  for (const [i, f] of wanted.entries()) {
    const dest = join(outDir, basename(f.path));
    if (kept[i]) {
      say(`${dest}: already there, kept`);
      files.push({ path: dest, bytes: f.bytes, status: "kept" });
      continue;
    }
    say(`Downloading ${f.path} (${(f.bytes / 1e6).toFixed(1)} MB) to ${dest}`);
    let next = 0.1;
    await downloadModelFile(modelFileUrl(id, f.path, hub), dest, f, (bytes) => {
      if (f.bytes < 10e6 || bytes < next * f.bytes) return;
      say(`  ${Math.floor((bytes / f.bytes) * 100)}%`);
      next = Math.floor((bytes / f.bytes) * 10) / 10 + 0.1;
    });
    files.push({ path: dest, bytes: f.bytes, status: "downloaded" });
  }
  const pathOf = (f: ModelFile | null) => f ? join(outDir, basename(f.path)) : null;
  return {
    repo: id,
    model: pathOf(sel.model)!,
    optstate: pathOf(sel.optstate),
    tokenizer: pathOf(sel.tokenizer),
    files,
  };
}

/** The command. `hub` is for a test that serves a repo locally. */
export async function fetchModel(v: Values, hub?: string) {
  const json = v.bool("json");
  // With --json, stdout holds only the document.
  const say = json ? console.error : console.log;
  let id: string;
  try {
    id = resolveModelRepo(v.str("repo"));
  } catch (e) {
    throw new UsageError((e as Error).message);
  }
  const tree = await fetchModelTree(id, hub);
  if (!tree) {
    throw new UsageError(
      `no public model repo ${id} on Hugging Face: it does not exist, or it is private or gated ` +
        `(fetch-model sends no token)`,
    );
  }
  const file = v.opt("file")?.trim() || undefined;
  const sel = selectModelFiles(id, tree, v.bool("list") ? undefined : file);

  if (v.bool("list")) {
    if (sel.ggufs.length === 0 && "error" in sel) throw new UsageError(sel.error);
    if (json) {
      console.log(JSON.stringify(ggufListDoc(id, sel.ggufs), null, 2));
    } else {
      console.log([`${id}: ${sel.ggufs.length} .gguf files`, ...ggufLines(sel.ggufs)].join("\n"));
    }
    return;
  }
  if ("error" in sel) throw new UsageError(sel.error);
  // No default: a --list writes nothing, and without --out-dir it also gets no
  // run manifest (src/cli/run-manifest.ts records every command that has one).
  const outDir = v.opt("out-dir");
  if (!outDir) throw new UsageError("--out-dir is required to download");

  const result = await fetchModelFiles(id, sel, outDir, say, hub);
  if (json) {
    console.log(JSON.stringify(result, null, 2));
    return;
  }
  console.log(`model: ${result.model}`);
  console.log(
    `optstate: ${result.optstate ?? "(none in the repo: a resume starts a cold optimizer)"}`,
  );
  console.log(
    `tokenizer: ${result.tokenizer ?? "(none in the repo: inspect --dump-tokenizer writes one)"}`,
  );
}

export const fetchModelCommand: Command = {
  name: "fetch-model",
  group: "prepare data",
  gpu: false,
  summary: "Download a GGUF from a Hugging Face model repo, with its .optstate and tokenizer.",
  details: `Downloads one .gguf from a public model repo, plus its \`.optstate\` sidecar and the
repo's \`tokenizer.json\` when the repo has them, into --out-dir. Each file is written to
\`<name>.part\` and renamed only when every byte is in and its size (and sha256, for a file
in LFS) matches the repo, so an interrupted fetch leaves no file that reads as a model. A
file already in --out-dir is kept when it is the repo's file, and refused otherwise.

Without --file, a repo with one .gguf downloads it, and a repo with several lists them with
their sizes and exits 1. --list prints that list and exits 0. A repo with no .gguf (a
safetensors checkpoint) exits 1: convert it with llama.cpp's convert_hf_to_gguf.py first.`,
  examples: [
    "fetch-model --repo Felladrin/Minueza-3-95M-Base --list",
    "fetch-model --repo Felladrin/Minueza-3-95M-Base --file Minueza-3-95M-Base.F32.gguf --out-dir base",
  ],
  flags: [
    {
      name: "repo",
      type: "string",
      required: true,
      placeholder: "OWNER/NAME",
      describe: "the model repo: owner/name, or its huggingface.co URL (public repos only)",
    },
    {
      name: "file",
      type: "string",
      placeholder: "FILE",
      describe: "the .gguf to download, as the repo lists it (optional when the repo has only one)",
    },
    {
      name: "out-dir",
      type: "string",
      placeholder: "DIR",
      path: "dir-out",
      describe: "the folder to download into, created when missing (required to download)",
    },
    {
      name: "list",
      type: "boolean",
      default: false,
      describe: "list the repo's .gguf files with their sizes, and download nothing",
    },
    {
      name: "json",
      type: "boolean",
      default: false,
      describe: "print one JSON document on stdout (the progress goes to stderr)",
    },
  ],
  run: (v) => fetchModel(v),
};
