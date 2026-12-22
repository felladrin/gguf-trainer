// The run manifest: <out>.run.json, written when a job with an --out starts,
// re-run by `rerun`, and read by the app's Run again. Checks that re-running
// reproduces the original flags exactly, that the file holds no absolute path,
// that stamps are copied and checked, and that a resume appends while a usage
// error leaves the previous file as it was. All on CPU except the last section.
//
// Run: bun --no-install tests/run-manifest.ts

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { type Command, parse, UsageError } from "../src/cli/args.ts";
import { runWithManifest } from "../src/cli/run-manifest.ts";
import { chatCorpusCommand } from "../src/commands/chat-corpus.ts";
import { pretrainCommand, TRAIN_SEEDS } from "../src/commands/pretrain.ts";
import {
  manifestPath,
  noteAdapter,
  relativizeArgv,
  resolveArgv,
  type RunEntry,
  type RunManifest,
  stampMismatch,
  stampsOf,
} from "../src/train/manifest.ts";
import { runAgainPlan } from "../app/src/bun/run-again.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { stampTokenFile, tokenBytes, writeTokenFile } from "../src/data/tokens.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const readJSON = <T>(path: string) => JSON.parse(readFileSync(path, "utf8")) as T;
const values = (cmd: Command, argv: string[]) => {
  const v = parse(cmd, argv);
  return cmd.flags.map((
    f,
  ) => [f.name, v.has(f.name) ? String(v.opt(f.name) ?? v.bool(f.name)) : ""]);
};

async function cli(
  args: string[],
  cwd: string,
): Promise<{ code: number; out: string; err: string }> {
  const proc = Bun.spawn(
    ["bun", "--no-install", resolve(import.meta.dir, "..", "cli.ts"), ...args],
    {
      cwd,
      stdout: "pipe",
      stderr: "pipe",
    },
  );
  const [code, out, err] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { code, out, err };
}

const dir = await mkdtemp(join(tmpdir(), "gguf-run-manifest-"));
const noAbsolute = (m: unknown) => !JSON.stringify(m).includes(dir);
try {
  const work = join(dir, "work"), outDir = join(dir, "out"), corpus = join(dir, "corpus");
  for (const d of [work, outDir, corpus]) mkdirSync(d);

  // A stamped token file and its tokenizer, as tokenize leaves them.
  const tok = new BPETokenizer();
  tok.train("the cat sat on the mat and the dog ran", 280);
  const tokens = join(corpus, "a.tokens");
  const bpt = tokenBytes(tok.vocabSize);
  await writeTokenFile(tokens, tok.encode("the cat sat on the mat. ".repeat(20)), bpt);
  await stampTokenFile(tokens, tok.export(), tok.vocabSize, bpt);
  writeFileSync(join(corpus, "a.tokenizer.json"), JSON.stringify(tok.export()));

  // 1. Paths relative to the manifest's folder, back again exactly.
  const argv = [
    "--data",
    "../corpus/a.tokens",
    "--out",
    join(outDir, "m.gguf"),
    "--steps",
    "5",
    "--resume=missing.gguf",
    "--lr",
    "0.01",
  ];
  const rel = relativizeArgv(pretrainCommand, argv, work, outDir);
  ok(
    same(rel.argv, [
      "--data",
      "../corpus/a.tokens",
      "--out",
      "m.gguf",
      "--steps",
      "5",
      "--resume=missing.gguf",
      "--lr",
      "0.01",
    ]) && same(rel.pathFlags.sort(), ["data", "out"]),
    `relative argv: ${JSON.stringify(rel)}`,
  );
  const entry = {
    argv: rel.argv,
    pathFlags: rel.pathFlags,
    stamps: stampsOf(rel.files, outDir),
  } as RunEntry;
  const back = resolveArgv(pretrainCommand, entry, outDir);
  const absolute = argv.map((t, i) => argv[i - 1] === "--data" ? resolve(work, t) : t);
  ok(same(back, absolute), `resolved argv:\n${back.join(" ")}\nwant\n${absolute.join(" ")}`);
  ok(
    same(values(pretrainCommand, back), values(pretrainCommand, absolute)),
    "re-parsing the resolved argv must give the original flags",
  );
  ok(noAbsolute(entry), `the entry must hold no absolute path: ${JSON.stringify(entry)}`);

  // A Hugging Face dataset id is not a path, and stays as given.
  const hf = relativizeArgv(
    chatCorpusCommand,
    ["--data", "HuggingFaceTB/smol-smoltalk", "--out", "data/chat"],
    work,
    outDir,
  );
  ok(
    hf.argv[1] === "HuggingFaceTB/smol-smoltalk" && !hf.pathFlags.includes("data") &&
      hf.argv[3] === "../work/data/chat",
    `an HF id must stay raw: ${JSON.stringify(hf)}`,
  );

  // 2. Stamps are copied, and checked against the file found later.
  ok(
    same(entry.stamps["../corpus/a.tokens"], readJSON(`${tokens}.id`)),
    `the .id stamp must be copied: ${JSON.stringify(entry.stamps)}`,
  );
  ok(stampMismatch(entry, outDir) === null, "a matching file is no mismatch");
  const changed = readJSON<{ bytes: number }>(`${tokens}.id`);
  writeFileSync(`${tokens}.id`, JSON.stringify({ ...changed, bytes: changed.bytes + 2 }));
  ok(
    (stampMismatch(entry, outDir) ?? "").includes(tokens),
    "a changed stamp must be named as a mismatch",
  );
  await stampTokenFile(tokens, tok.export(), tok.vocabSize, bpt);

  // 3. runWithManifest: a fresh run writes one entry, a resume appends, a
  //    usage error puts the previous file back.
  let failNext = false, adapterNext = false;
  const fake: Command = {
    name: "fake",
    summary: "",
    group: "train",
    gpu: false,
    flags: [
      { name: "out", type: "string", describe: "", path: "file-out" },
      { name: "data", type: "string", describe: "", path: "file-in" },
      { name: "resume", type: "string", describe: "", path: "file-in" },
      { name: "seed", type: "number", describe: "", default: 3 },
    ],
    run: () => {
      if (adapterNext) noteAdapter("Test GPU", "vendor", "arch");
      if (failNext) throw new UsageError("refused");
    },
  };
  const fakeOut = join(outDir, "f.gguf");
  const fakeManifest = manifestPath(fakeOut);
  await runWithManifest(fake, ["--out", "../out/f.gguf", "--data", "../corpus/a.tokens"], work);
  let m = readJSON<RunManifest>(fakeManifest);
  ok(
    m.runs.length === 1 && m.runs[0].seed === 3,
    `a fresh run writes one entry: ${JSON.stringify(m)}`,
  );
  ok(
    m.runs[0].versions.bun === Bun.version && m.runs[0].machine.platform === process.platform,
    "versions and machine",
  );
  ok(noAbsolute(m), "the manifest file holds no absolute path");
  adapterNext = true;
  await runWithManifest(fake, ["--out", "f.gguf", "--resume", "f.gguf", "--seed", "9"], outDir);
  adapterNext = false;
  m = readJSON<RunManifest>(fakeManifest);
  ok(
    m.runs.length === 2 &&
      same(m.runs[0].argv, ["--out", "f.gguf", "--data", "../corpus/a.tokens"]) &&
      same(m.runs[1].argv, ["--out", "f.gguf", "--resume", "f.gguf", "--seed", "9"]) &&
      m.runs[1].seed === 9 && m.runs[0].machine.adapter === null &&
      same(m.runs[1].machine.adapter, {
        description: "Test GPU",
        vendor: "vendor",
        architecture: "arch",
      }),
    `a resume appends its own entry, with the adapter it opened: ${JSON.stringify(m.runs)}`,
  );
  const before = readFileSync(fakeManifest, "utf8");
  failNext = true;
  const refused = await runWithManifest(fake, ["--out", fakeOut], work).then(
    () => false,
    () => true,
  );
  ok(
    refused && readFileSync(fakeManifest, "utf8") === before,
    "a usage error restores the previous manifest",
  );
  const fresh = join(dir, "new", "deeper", "x.gguf");
  await runWithManifest(fake, ["--out", fresh], work).catch(() => {});
  ok(
    !existsSync(manifestPath(fresh)) && !existsSync(join(dir, "new")),
    "a usage error with no previous manifest leaves neither it nor the folders made for it",
  );
  failNext = false;
  await runWithManifest(fake, ["--out", fakeOut], work);
  ok(readJSON<RunManifest>(fakeManifest).runs.length === 1, "a fresh run replaces the file");

  // 4. The CLI: tokenize writes its manifest, rerun reproduces it from elsewhere.
  writeFileSync(join(corpus, "t.txt"), "the cat sat<|endoftext|>on the mat");
  writeFileSync(join(corpus, "base.tokenizer.json"), JSON.stringify(tok.export()));
  const t = await cli([
    "tokenize",
    "--text",
    "../corpus/t.txt",
    "--out",
    "../out/t",
    "--tokenizer",
    "../corpus/base.tokenizer.json",
  ], work);
  ok(t.code === 0, `tokenize failed: ${t.err || t.out}`);
  const tm = manifestPath(join(outDir, "t"));
  const first = readJSON<RunManifest>(tm);
  ok(
    same(first.runs[0].argv, [
      "--text",
      "../corpus/t.txt",
      "--out",
      "t",
      "--tokenizer",
      "../corpus/base.tokenizer.json",
    ]) && first.runs[0].seed === null && noAbsolute(first),
    `tokenize's manifest: ${JSON.stringify(first.runs[0])}`,
  );
  const firstTokens = readFileSync(join(outDir, "t.tokens"));
  const again = await cli(["rerun", "--manifest", tm], tmpdir());
  ok(again.code === 0, `rerun failed: ${again.err || again.out}`);
  const second = readJSON<RunManifest>(tm);
  ok(
    same(second.runs[0].argv, first.runs[0].argv),
    "the re-run records exactly the original flags",
  );
  ok(
    readFileSync(join(outDir, "t.tokens")).equals(firstTokens),
    "the re-run writes the same tokens",
  );

  // Export: paths relative to the export's folder, and it re-runs from there.
  const docs = join(dir, "docs", "measurements");
  mkdirSync(docs, { recursive: true });
  const exported = join(docs, "t.run.json");
  const ex = await cli(["rerun", "--manifest", tm, "--export", exported], work);
  ok(ex.code === 0, `export failed: ${ex.err || ex.out}`);
  const em = readJSON<RunManifest>(exported);
  ok(
    em.runs[0].argv[1] === "../../corpus/t.txt" && em.runs[0].argv[3] === "../../out/t" &&
      noAbsolute(em),
    `exported paths must be relative to the export: ${JSON.stringify(em.runs[0].argv)}`,
  );
  const fromExport = await cli(["rerun", "--manifest", exported], tmpdir());
  ok(fromExport.code === 0, `rerun from the export failed: ${fromExport.err || fromExport.out}`);
  ok(
    same(readJSON<RunManifest>(tm).runs[0].argv, first.runs[0].argv),
    "the export re-runs the same flags",
  );

  // A recorded .tokens input that is gone is refused before anything runs.
  const stamped: RunManifest = {
    ...first,
    runs: [{ ...first.runs[0], stamps: { "../corpus/gone.tokens": readJSON(`${tokens}.id`) } }],
  };
  writeFileSync(join(outDir, "stamped.run.json"), JSON.stringify(stamped));
  const gone = await cli(["rerun", "--manifest", join(outDir, "stamped.run.json")], work);
  ok(
    gone.code === 1 && gone.err.includes("gone.tokens"),
    `a missing stamped input must exit 1: ${gone.err}`,
  );

  // 5. The app's Run again: the job's own entry, checked; otherwise the saved argv.
  const jobArgv = resolveArgv(
    (await import("../src/commands/tokenize.ts")).tokenizeCommand,
    readJSON<RunManifest>(tm).runs[0],
    outDir,
  );
  const tokenizeSpec = (await import("../src/commands/tokenize.ts")).tokenizeCommand;
  const plan = runAgainPlan({ command: "tokenize", argv: jobArgv }, tokenizeSpec);
  ok(
    plan.ok && plan.from === "manifest" && same(plan.argv, jobArgv),
    `Run again from the manifest: ${JSON.stringify(plan)}`,
  );
  const other = runAgainPlan(
    { command: "tokenize", argv: [...jobArgv, "--vocab", "300"] },
    tokenizeSpec,
  );
  ok(
    other.ok && other.from === "argv.json" && (other.note ?? "").includes("later run"),
    `a job the manifest no longer records: ${JSON.stringify(other)}`,
  );
  const noOut = runAgainPlan({ command: "archs", argv: [] }, { flags: [] });
  ok(noOut.ok && noOut.from === "argv.json", "a command with no --out re-queues the saved argv");
  await runWithManifest(fake, ["--out", fakeOut, "--data", tokens], work);
  writeFileSync(`${tokens}.id`, JSON.stringify({ ...changed, tokenizer: "f".repeat(64) }));
  const bad = runAgainPlan({ command: "fake", argv: ["--out", fakeOut, "--data", tokens] }, fake);
  ok(
    !bad.ok && bad.reason.includes(tokens),
    `Run again must refuse a changed input: ${JSON.stringify(bad)}`,
  );
  await stampTokenFile(tokens, tok.export(), tok.vocabSize, bpt);

  // 6. GPU, when there is one: a tiny pretrain records its seeds and adapter, and re-runs.
  const tiny = [
    "pretrain",
    "--data",
    tokens,
    "--out",
    join(outDir, "p.gguf"),
    "--steps",
    "1",
    "--hidden",
    "64",
    "--layers",
    "1",
    "--head-dim",
    "16",
    "--seq-len",
    "8",
    "--batch",
    "1",
  ];
  const p = await cli(tiny, work);
  if (/no GPU adapter found/.test(p.err)) {
    console.log("  SKIP the pretrain rerun: no GPU adapter found");
  } else {
    ok(p.code === 0, `tiny pretrain failed: ${p.err || p.out}`);
    const pm = readJSON<RunManifest>(manifestPath(join(outDir, "p.gguf")));
    ok(
      same(pm.runs[0].seed, TRAIN_SEEDS) && pm.runs[0].machine.adapter !== null &&
        pm.runs[0].stamps["../corpus/a.tokens"] !== undefined,
      `pretrain's manifest: ${JSON.stringify(pm.runs[0])}`,
    );
    const pr = await cli(["rerun", "--manifest", manifestPath(join(outDir, "p.gguf"))], tmpdir());
    ok(pr.code === 0, `pretrain rerun failed: ${pr.err || pr.out}`);
  }

  console.log("run-manifest: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
}
