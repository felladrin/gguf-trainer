// fetch-model without the network: which files it picks from a recorded repo
// listing, and what a download leaves on disk, against a repo this file serves
// on localhost.
//
// The two listings in tests/fixtures/ are the Hub's answers to
// /api/models/<id>/tree/main?recursive=true, recorded on 2026-12-22:
// Felladrin/Minueza-3-95M-Base (three .gguf files, one with its .optstate) and
// HuggingFaceTB/SmolLM2-135M (safetensors only).
//
// Run:  bun --no-install tests/fetch-model.ts
import { createHash } from "node:crypto";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { parse, UsageError } from "../src/cli/args.ts";
import { fetchModel, fetchModelCommand, fetchModelFiles } from "../src/commands/fetch-model.ts";
import { outputOf } from "../src/train/manifest.ts";
import {
  downloadModelFile,
  fetchModelTree,
  ggufListDoc,
  modelFileUrl,
  resolveModelRepo,
  selectModelFiles,
  type TreeEntry,
} from "../src/data/hf.ts";
import { schema as cliSchema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import {
  completeStep,
  fetchedModel,
  ggufChoices,
  type JobStep,
  newRecipeState,
  recipes,
  stepArgv,
} from "../app/src/shared/recipes.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const fixture = (name: string): TreeEntry[] =>
  JSON.parse(fs.readFileSync(path.join(repo, "tests/fixtures", name), "utf8"));
const minueza = fixture("hf-minueza-3-95m-base-tree.json");
const smollm2 = fixture("hf-smollm2-135m-tree.json");
const MINUEZA = "Felladrin/Minueza-3-95M-Base";

console.log("=== the repo id ===");
check(
  "owner/name and model URLs give owner/name",
  resolveModelRepo(MINUEZA) === MINUEZA &&
    resolveModelRepo(`https://huggingface.co/${MINUEZA}/tree/main`) === MINUEZA &&
    resolveModelRepo(` https://huggingface.co/${MINUEZA} `) === MINUEZA,
);
const refuses = (input: string, pattern: RegExp) => {
  try {
    resolveModelRepo(input);
    return false;
  } catch (e) {
    return pattern.test((e as Error).message);
  }
};
check(
  "a dataset URL and a bare name are refused, saying why",
  refuses("https://huggingface.co/datasets/a/b", /dataset, not a model/) &&
    refuses("Minueza", /expected owner\/name/),
);
check(
  "an id from a URL meets the same owner/name rule: an encoded slash or a .. never reaches a request",
  refuses("https://huggingface.co/a%2Fb/c", /expected owner\/name/) &&
    refuses("https://huggingface.co/../models", /expected owner\/name/) &&
    refuses("https://huggingface.co/owner/..", /expected owner\/name/) &&
    refuses("../x", /expected owner\/name/) &&
    resolveModelRepo("https://huggingface.co/Felladrin/Minueza-3-95M-Base.v2") ===
      "Felladrin/Minueza-3-95M-Base.v2",
);

console.log("\n=== the run manifest ===");
{
  const out = (argv: string[]) => {
    const v = parse(fetchModelCommand, argv);
    return outputOf(fetchModelCommand, (n) => v.opt(n));
  };
  check(
    "a --list has no output, so it leaves no run manifest; a download records one beside its folder",
    out(["--repo", MINUEZA, "--list", "--json"]) === null &&
      out(["--repo", MINUEZA, "--file", "m.gguf", "--out-dir", "base"]) === "base",
  );
}

console.log("\n=== which files, from a recorded listing ===");
{
  const sel = selectModelFiles(MINUEZA, minueza);
  check(
    "three .gguf files and none named: an error that lists each with its size, asking for --file",
    "error" in sel && /has 3 \.gguf files: pass one with --file/.test(sel.error) &&
      sel.error.includes("Minueza-3-95M-Base.F32.gguf  380.1 MB (its .optstate: 462.9 MB)") &&
      sel.error.includes("Minueza-3-95M-Base.Q8_0.gguf  101.9 MB") &&
      sel.error.includes("Minueza-3-95M-Base.Q4_0.gguf  54.6 MB"),
    "error" in sel ? sel.error : "no error",
  );
  check(
    "the same list, as data, for the guide's choice",
    JSON.stringify(sel.ggufs.map((g) => [g.path, g.bytes, g.optstateBytes])) ===
      JSON.stringify([
        ["Minueza-3-95M-Base.F32.gguf", 380098688, 462948276],
        ["Minueza-3-95M-Base.Q4_0.gguf", 54569088, null],
        ["Minueza-3-95M-Base.Q8_0.gguf", 101918848, null],
      ]),
  );
}
{
  const sel = selectModelFiles(MINUEZA, minueza, "Minueza-3-95M-Base.F32.gguf");
  check(
    "the F32 named: it, its .optstate and tokenizer.json, with the sizes and LFS sha256 listed",
    !("error" in sel) &&
      JSON.stringify([sel.model, sel.optstate, sel.tokenizer]) === JSON.stringify([
          {
            path: "Minueza-3-95M-Base.F32.gguf",
            bytes: 380098688,
            sha256: "9526e8bfa745136130af5b484c1e1cee9b27feccc59f87d2c8a7f902bb07bb58",
          },
          {
            path: "Minueza-3-95M-Base.F32.gguf.optstate",
            bytes: 462948276,
            sha256: "9d6f2cfa740794c31ba6f844207c3dca26041c1d66185ffccfa3ec09c70fa3ef",
          },
          { path: "tokenizer.json", bytes: 701783, sha256: null },
        ]),
    JSON.stringify(sel),
  );
  const q4 = selectModelFiles(MINUEZA, minueza, "Minueza-3-95M-Base.Q4_0.gguf");
  check(
    "a .gguf with no sidecar in the repo gets none",
    !("error" in q4) && q4.optstate === null && q4.tokenizer?.path === "tokenizer.json",
  );
  const nope = selectModelFiles(MINUEZA, minueza, "Minueza.gguf");
  check(
    "a name the repo does not have: an error with the list",
    "error" in nope && /no \.gguf named Minueza\.gguf/.test(nope.error) &&
      nope.error.includes("Minueza-3-95M-Base.Q4_0.gguf"),
  );
  const one = selectModelFiles(MINUEZA, minueza.filter((e) => !/Q\d_0/.test(e.path)));
  check(
    "a repo with one .gguf needs no --file",
    !("error" in one) && one.model.path === "Minueza-3-95M-Base.F32.gguf" && one.optstate !== null,
  );
}
{
  const sel = selectModelFiles("HuggingFaceTB/SmolLM2-135M", smollm2);
  const manual = fs.readFileSync(path.join(repo, "agents.md"), "utf8");
  check(
    "a safetensors repo: an error naming the conversion step and the agents.md section",
    "error" in sel && /no \.gguf file/.test(sel.error) &&
      sel.error.includes("convert_hf_to_gguf.py") &&
      sel.error.includes('"Fine-tune a downloaded checkpoint"') &&
      manual.includes("\n### Fine-tune a downloaded checkpoint\n"),
    "error" in sel ? sel.error : "no error",
  );
}
{
  const file = (p: string, size = 10): TreeEntry => ({ type: "file", path: p, size });
  const tree = [
    file("tokenizer.json"),
    file("gguf/m.gguf"),
    file("gguf/tokenizer.json"),
    file("other/n.gguf"),
  ];
  const a = selectModelFiles("o/n", tree, "gguf/m.gguf");
  const b = selectModelFiles("o/n", tree, "other/n.gguf");
  check(
    "tokenizer.json from the .gguf's own folder, else the repo's root",
    !("error" in a) && a.tokenizer?.path === "gguf/tokenizer.json" &&
      !("error" in b) && b.tokenizer?.path === "tokenizer.json",
  );
}

console.log("\n=== the continue and chat guides' first step ===");
{
  const schema = parseSchema(JSON.parse(JSON.stringify(cliSchema(COMMANDS, "bun cli.ts"))));
  for (const id of ["continue", "chat"]) {
    const r = recipes().find((x) => x.id === id)!;
    const step = r.steps[0] as JobStep;
    const s = newRecipeState("t", r, "p", 0);
    check(
      `${id}: the step opens on an own .gguf, and offers fetch-model with the repo and file to change`,
      step.kind === "job" && step.command === "fetch-model" && step.alternative?.first === true &&
        step.alternative.output === "base" &&
        step.main({ project: "p", outputs: {}, schema }).join() ===
          "repo,file",
    );
    const { argv } = stepArgv(step, s, schema);
    check(
      `${id}: the download it runs, into the project's base folder, with --json`,
      argv.join(" ") ===
        "--repo Felladrin/Minueza-3-95M-Base --file Minueza-3-95M-Base.F32.gguf --out-dir p/base --json",
      argv.join(" "),
    );
    check(
      `${id}: its list is a fetch-model --list query, which downloads nothing`,
      step.choose?.flag === "file" &&
        step.choose.argv({ repo: "a/b" }).join(" ") === "fetch-model --repo a/b --list --json",
    );
    const doc = {
      repo: "r",
      model: "/w/p/base/m.gguf",
      optstate: null,
      tokenizer: null,
      files: [],
    };
    const fetched = completeStep(r, s, 0, {
      values: {},
      stdout: JSON.stringify(doc, null, 2).split("\n"),
    }, 1);
    const own = completeStep(r, s, 0, { file: "/mine/x.gguf" }, 1);
    check(
      `${id}: the model path for the next steps comes from the download, or from the own file`,
      fetched.outputs.base === "/w/p/base/m.gguf" && own.outputs.base === "/mine/x.gguf" &&
        fetched.current === 1 && own.current === 1,
    );
  }
  check(
    "the evaluate and publish guides still only pick a file",
    ["evaluate", "publish"].every((id) =>
      recipes().find((x) => x.id === id)?.steps[0].kind === "pick"
    ),
    recipes().map((x) => `${x.id}:${x.steps[0].kind}`).join(" "),
  );
  const sel = selectModelFiles(MINUEZA, minueza);
  const choices = ggufChoices(JSON.stringify(ggufListDoc(MINUEZA, sel.ggufs), null, 2));
  check(
    "the guide's choices are the list fetch-model --list --json prints, with the sizes",
    JSON.stringify(choices) === JSON.stringify([
      {
        value: "Minueza-3-95M-Base.F32.gguf",
        label: "Minueza-3-95M-Base.F32.gguf, 380.1 MB, with its optimizer state (462.9 MB)",
      },
      { value: "Minueza-3-95M-Base.Q4_0.gguf", label: "Minueza-3-95M-Base.Q4_0.gguf, 54.6 MB" },
      { value: "Minueza-3-95M-Base.Q8_0.gguf", label: "Minueza-3-95M-Base.Q8_0.gguf, 101.9 MB" },
    ]),
    JSON.stringify(choices),
  );
  let threw = "";
  try {
    fetchedModel(["Downloading m.gguf"]);
  } catch (e) {
    threw = (e as Error).message;
  }
  check(
    "a run without --json gives the guide no model path, and says so",
    threw === "fetch-model printed no JSON",
  );
}

console.log("\n=== downloads, from a repo served on localhost ===");
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-fetch-model-"));
const bytes = (n: number, seed: number) =>
  Uint8Array.from({ length: n }, (_, i) => (i * seed) & 255);
const files: Record<string, Uint8Array<ArrayBuffer>> = {
  "m.gguf": bytes(300_000, 7),
  "m.gguf.optstate": bytes(200_000, 13),
  "tokenizer.json": new TextEncoder().encode('{"model":{}}'),
};
const sha = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");
const lfs = (p: string, oid = sha(files[p])): TreeEntry => ({
  type: "file",
  path: p,
  size: files[p].length,
  lfs: { oid, size: files[p].length },
});
const tree: TreeEntry[] = [
  lfs("m.gguf"),
  lfs("m.gguf.optstate"),
  { type: "file", path: "tokenizer.json", size: files["tokenizer.json"].length },
];
/** What the server does with a file: serve it, cut it off halfway, or answer 500. */
const mode: Record<string, "whole" | "cut" | "500"> = {};
const server = Bun.serve({
  port: 0,
  fetch(req) {
    const url = new URL(req.url);
    if (url.pathname === "/api/models/o/n/tree/main") return Response.json(tree);
    // The Hub answers 401 for a repo that does not exist, or that is private or gated.
    if (url.pathname === "/api/models/p/q/tree/main") return new Response("no", { status: 401 });
    if (url.pathname === "/api/models/f/m/tree/main") return Response.json(minueza);
    if (url.pathname === "/api/models/e/e/tree/main") return new Response("down", { status: 500 });
    const m = url.pathname.match(/^\/o\/n\/resolve\/main\/(.+)$/);
    const name = m ? decodeURIComponent(m[1]) : "";
    if (!(name in files)) return new Response("no", { status: 404 });
    if (mode[name] === "500") return new Response("down", { status: 500 });
    if (mode[name] !== "cut") return new Response(files[name]);
    // Half the bytes, then the body ends: a transfer cut short without an
    // error. Outside LFS (no sha256 listed) only the size check sees it. (A
    // stream that fails instead makes Bun print the server's stack trace into
    // this test's output.)
    const half = files[name].subarray(0, files[name].length >> 1);
    return new Response(
      new ReadableStream({
        start(c) {
          c.enqueue(half);
          c.close();
        },
      }),
    );
  },
});
const hub = `http://127.0.0.1:${server.port}`;
const quiet = () => {};
const leftovers = (dir: string) => fs.existsSync(dir) ? fs.readdirSync(dir).sort().join(",") : "";

try {
  const listed = await fetchModelTree("o/n", hub);
  check("the tree is read from the model API", JSON.stringify(listed) === JSON.stringify(tree));
  check(
    "a repo the Hub hides (401, or 404) reads as none",
    await fetchModelTree("p/q", hub) === null && await fetchModelTree("x/y", hub) === null,
  );
  let down = "";
  try {
    await fetchModelTree("e/e", hub);
  } catch (e) {
    down = (e as Error).message;
  }
  check("any other failed answer is an error, not a missing repo", /500/.test(down), down);

  const refusal = async (argv: string[]) => {
    try {
      await fetchModel(parse(fetchModelCommand, argv), hub);
      return "no error";
    } catch (e) {
      return e instanceof UsageError ? e.message : `not a usage error: ${String(e)}`;
    }
  };
  const noFile = await refusal(["--repo", "f/m"]);
  check(
    "without --file or --out-dir, the command answers with the repo's list first",
    /^f\/m has 3 \.gguf files: pass one with --file\./.test(noFile),
    noFile.split("\n")[0],
  );
  const noDir = await refusal(["--repo", "f/m", "--file", "Minueza-3-95M-Base.Q4_0.gguf"]);
  check(
    "a named file with no --out-dir asks for it, before any download",
    noDir === "--out-dir is required to download",
    noDir,
  );

  const sel = selectModelFiles("o/n", tree);
  if ("error" in sel) throw new Error(sel.error);
  const out = path.join(tmp, "base");
  const said: string[] = [];
  const r = await fetchModelFiles("o/n", sel, out, (l) => said.push(l), hub);
  check(
    "a whole fetch writes the three files byte for byte, and no part file",
    leftovers(out) === "m.gguf,m.gguf.optstate,tokenizer.json" &&
      Object.entries(files).every(([n, b]) =>
        Buffer.compare(fs.readFileSync(path.join(out, n)), b) === 0
      ),
    leftovers(out),
  );
  check(
    "the sidecar and tokenizer come before the model",
    r.files.map((f) => path.basename(f.path)).join() === "tokenizer.json,m.gguf.optstate,m.gguf" &&
      r.files.every((f) => f.status === "downloaded"),
  );
  check(
    "the result names each path, and the guide reads the model from it",
    r.model === path.join(out, "m.gguf") && r.optstate === path.join(out, "m.gguf.optstate") &&
      r.tokenizer === path.join(out, "tokenizer.json") &&
      fetchedModel(JSON.stringify(r, null, 2).split("\n")) === r.model,
  );
  const again = await fetchModelFiles("o/n", sel, out, quiet, hub);
  check(
    "a second fetch keeps what is already there",
    again.files.every((f) => f.status === "kept"),
  );

  fs.writeFileSync(path.join(out, "m.gguf"), bytes(300_000, 9));
  let refused: unknown = null;
  try {
    await fetchModelFiles("o/n", sel, out, quiet, hub);
  } catch (e) {
    refused = e;
  }
  check(
    "a different file of the same size at the destination is refused (exit 1), and left as it was",
    refused instanceof UsageError &&
      /already exists and is not the repo's m\.gguf/.test(refused.message) &&
      Buffer.compare(fs.readFileSync(path.join(out, "m.gguf")), bytes(300_000, 9)) === 0,
    String(refused),
  );
  check(
    "with the same size, the refusal names the sha256 that differs, not two equal sizes",
    refused instanceof Error && /its sha256 is not the repo's/.test(refused.message) &&
      !/300000 bytes, the repo's has 300000/.test(refused.message),
    String(refused),
  );

  // An older model under the same name, fetched without its sidecar: the
  // refusal comes before the first byte, so no .optstate lands beside a model
  // it does not belong to.
  const stale = path.join(tmp, "stale");
  fs.mkdirSync(stale);
  fs.writeFileSync(path.join(stale, "m.gguf"), bytes(54_000, 3));
  let staleErr: unknown = null;
  try {
    await fetchModelFiles("o/n", sel, stale, quiet, hub);
  } catch (e) {
    staleErr = e;
  }
  check(
    "an older m.gguf with no sidecar is refused (exit 1) with the folder left as it was",
    staleErr instanceof UsageError && leftovers(stale) === "m.gguf" &&
      Buffer.compare(fs.readFileSync(path.join(stale, "m.gguf")), bytes(54_000, 3)) === 0 &&
      /54000 bytes, the repo's has 300000/.test(staleErr.message),
    `${String(staleErr)}; left: ${leftovers(stale)}`,
  );

  // Interrupted fetches, into fresh folders.
  for (const [what, set] of [["cut off halfway", "cut"], ["answered 500", "500"]] as const) {
    mode["m.gguf"] = set;
    const dir = path.join(tmp, `int-${set}`);
    let err: unknown = null;
    try {
      await fetchModelFiles("o/n", sel, dir, quiet, hub);
    } catch (e) {
      err = e;
    }
    check(
      `a model download ${what} fails and leaves no .gguf and no part file`,
      err instanceof Error && !(err instanceof UsageError) &&
        leftovers(dir) === "m.gguf.optstate,tokenizer.json",
      `${String(err)}; left: ${leftovers(dir)}`,
    );
  }
  mode["m.gguf"] = "whole";

  mode["tokenizer.json"] = "cut";
  const cutTok = path.join(tmp, "int-tokenizer");
  let tokErr: unknown = null;
  try {
    await fetchModelFiles("o/n", sel, cutTok, quiet, hub);
  } catch (e) {
    tokErr = e;
  }
  check(
    "a tokenizer.json (outside LFS, no sha256) cut off halfway fails on its size, and leaves nothing",
    /tokenizer\.json: got 6 bytes, the repo lists 12/.test(String(tokErr)) &&
      leftovers(cutTok) === "",
    `${String(tokErr)}; left: ${leftovers(cutTok)}`,
  );
  mode["tokenizer.json"] = "whole";

  const bad = path.join(tmp, "bad");
  fs.mkdirSync(bad);
  let err: unknown = null;
  try {
    await downloadModelFile(modelFileUrl("o/n", "m.gguf", hub), path.join(bad, "m.gguf"), {
      path: "m.gguf",
      bytes: files["m.gguf"].length,
      sha256: "0".repeat(64),
    });
  } catch (e) {
    err = e;
  }
  check(
    "bytes whose sha256 is not the repo's are not renamed into place",
    /sha256 .* does not match/.test(String(err)) && leftovers(bad) === "",
    `${String(err)}; left: ${leftovers(bad)}`,
  );
} finally {
  server.stop(true);
  fs.rmSync(tmp, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== fetch-model checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} fetch-model failures`);
