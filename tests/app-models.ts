// The desktop app's Models page (app/src/bun/models.ts, app/src/shared/models.ts): which
// files the workspace scan counts, kept step files folded under their run's file, the
// command a run manifest names, the run the app still knows, and the facts read from a
// real `inspect --json`, spawned as the app spawns it. No GPU: inspect reads headers only.
//
// Run:  bun --no-install tests/app-models.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { readManifest, scanModels } from "../app/src/bun/models.ts";
import { resolveArgvPaths } from "../app/src/shared/argv.ts";
import { groupModels, modelFacts, runForModel } from "../app/src/shared/models.ts";
import { gemma3 } from "../src/arch/gemma3.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import type { RunRecord } from "../src/train/run-record.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function inspect(file: string) {
  const r = Bun.spawnSync([
    process.execPath,
    "--no-install",
    path.join(root, "cli.ts"),
    "inspect",
    "--model",
    file,
    "--json",
  ]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
}

const ws = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-models-"));
try {
  const tok = new BPETokenizer();
  tok.train("the quick brown fox jumps over the lazy dog. ".repeat(200), 300);
  const cfg = gemma3.tinyConfig(tok.vocabSize);
  const RUN: RunRecord = {
    mode: "pretrain",
    step: 20,
    steps: 30,
    lr: Math.fround(0.01),
    auxLr: Math.fround(0.003),
    batch: 2,
    seqLen: 128,
    loraRank: 0,
    data: "corpus.txt",
    dataBytes: 1000,
    tokenizer: "d".repeat(64),
    holdout: 1,
  };
  /** A real GGUF at `rel`, modified `age` minutes ago; `step` writes a run record. */
  const gguf = (rel: string, age: number, step?: number) => {
    const p = path.join(ws, rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    const run = step === undefined ? undefined : { ...RUN, step };
    fs.writeFileSync(
      p,
      gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32", run })
        .build(),
    );
    const t = new Date(Date.now() - age * 60_000);
    fs.utimesSync(p, t, t);
    return p;
  };
  const file = (rel: string, text: string) => {
    const p = path.join(ws, rel);
    fs.mkdirSync(path.dirname(p), { recursive: true });
    fs.writeFileSync(p, text);
    return p;
  };

  const m = gguf("proj/models/m.gguf", 5, 20);
  const step10 = gguf("proj/models/m-step10.gguf", 9, 10);
  const step20 = gguf("proj/models/m-step20.gguf", 5, 20);
  const manifest = {
    format: 1,
    runs: [
      { command: "pretrain", date: "2026-12-20T10:00:00.000Z", argv: [] },
      { command: "pretrain", date: "2026-12-21T10:00:00.000Z", argv: [] },
    ],
  };
  file("proj/models/m.gguf.run.json", JSON.stringify(manifest));
  file("proj/models/m.gguf.optstate", "x");
  file("proj/models/m.gguf.tmp", "x");
  file("proj/notes.txt", "x");
  const orphan = gguf("orphan/x-step5.gguf", 1, 5);
  const base = gguf("base/downloaded.gguf", 60);
  const broken = file("broken.gguf", "not a gguf at all");
  fs.utimesSync(broken, new Date(Date.now() - 30 * 60_000), new Date(Date.now() - 30 * 60_000));
  const badManifest = gguf("bad/b.gguf", 50);
  file("bad/b.gguf.run.json", "{ truncated");
  fs.symlinkSync(path.join(ws, "proj"), path.join(ws, "proj/models/loop"));
  const link = path.join(ws, "linked.gguf");
  fs.symlinkSync(base, link);

  console.log("=== the scan ===");
  const scan = await scanModels(ws);
  // The scan gives the OS's separators (Windows: bad\\b.gguf); the checks spell paths with "/".
  const rel = (p: string) => path.relative(ws, p).split(path.sep).join("/");
  const found = scan.files.map((f) => rel(f.path)).sort();
  check(
    "every .gguf under the workspace counts, a symlinked file too; sidecars, temp files and other files do not",
    JSON.stringify(found) === JSON.stringify(
      [
        "bad/b.gguf",
        "base/downloaded.gguf",
        "broken.gguf",
        "linked.gguf",
        "orphan/x-step5.gguf",
        "proj/models/m-step10.gguf",
        "proj/models/m-step20.gguf",
        "proj/models/m.gguf",
      ],
    ),
    found.join(", "),
  );
  check("a symlinked folder is not entered (a link back up would loop)", scan.skipped.length === 0);
  const sizeOf = (p: string) => scan.files.find((f) => f.path === p)!;
  check(
    "each file carries its size and modification time",
    sizeOf(m).bytes === fs.statSync(m).size && sizeOf(m).modifiedAt === fs.statSync(m).mtimeMs,
  );
  check(
    "the manifest beside a model names the command that wrote it last, and how many runs it lists",
    JSON.stringify(sizeOf(m).manifest) ===
      '{"command":"pretrain","date":"2026-12-21T10:00:00.000Z","entries":2}',
    JSON.stringify(sizeOf(m).manifest),
  );
  const bad = sizeOf(badManifest).manifest;
  check(
    "a manifest that cannot be read is reported, not dropped",
    bad !== null && "error" in bad && bad.error.length > 0,
    JSON.stringify(bad),
  );
  check("a model with no manifest has none", sizeOf(base).manifest === null);
  check(
    "a manifest with no run in it is an error",
    "error" in ((await readManifest(file("empty.run.json", '{"format":1,"runs":[]}'))) ?? {}),
  );
  check(
    "a workspace folder that does not exist yet is empty, not an error",
    JSON.stringify(await scanModels(path.join(ws, "nope"))) === '{"files":[],"skipped":[]}',
  );
  // Root lists any folder, and Windows ignores chmod's read bits, so a folder made
  // unlistable this way exists only for a non-root user on Linux or macOS.
  if (process.platform !== "win32" && process.getuid?.() !== 0) {
    const locked = path.join(ws, "locked");
    fs.mkdirSync(locked);
    fs.chmodSync(locked, 0o000);
    const s = await scanModels(ws);
    fs.chmodSync(locked, 0o755);
    check(
      "a folder that cannot be listed is reported as not searched",
      s.skipped.length === 1 && s.skipped[0].path === locked && /EACCES/.test(s.skipped[0].error),
      JSON.stringify(s.skipped),
    );
  }

  console.log("=== the list ===");
  const groups = groupModels(scan.files);
  const rows = groups.map((g) =>
    `${rel(g.file.path)}${g.steps.length ? ` [${g.steps.map((s) => s.step).join(",")}]` : ""}`
  );
  check(
    "newest first, with step files under their run's file, highest step first",
    JSON.stringify(rows) === JSON.stringify([
      "orphan/x-step5.gguf",
      "proj/models/m.gguf [20,10]",
      "broken.gguf",
      "bad/b.gguf",
      "base/downloaded.gguf",
      "linked.gguf",
    ]),
    rows.join(" | "),
  );
  check(
    "a group is as new as its newest file",
    groups[1].modifiedAt === Math.max(sizeOf(m).modifiedAt, sizeOf(step20).modifiedAt),
  );
  check(
    "a step file whose run's file is gone keeps its own row",
    groups[0].file.path === orphan && groups[0].steps.length === 0,
  );
  check(
    "only an exact -step<N> name folds: m-stepX.gguf or m-step10.gguf.bak do not",
    groupModels([
      { ...sizeOf(m) },
      { ...sizeOf(step10), path: m.replace(/\.gguf$/, "-stepX.gguf") },
      { ...sizeOf(step10), path: `${step10}.bak.gguf` },
    ]).length === 3,
  );

  console.log("=== the facts, from a real inspect --json ===");
  const facts = modelFacts(inspect(m).out);
  check(
    "a run's file: its architecture, parameter count, and the run record's step of its steps",
    facts.architecture === "gemma3" && facts.parameters > 0 && facts.step === 20 &&
      facts.steps === 30,
    JSON.stringify(facts),
  );
  check("a kept step file has its own step", modelFacts(inspect(step10).out).step === 10);
  const plain = modelFacts(inspect(base).out);
  check(
    "a file with no run record has no step",
    plain.step === null && plain.steps === null && plain.architecture === "gemma3",
    JSON.stringify(plain),
  );
  const unreadable = inspect(broken);
  check(
    "a file inspect cannot read exits non-zero with its error on stderr, which the row shows",
    unreadable.code !== 0 && /Not a GGUF file/.test(unreadable.err),
    `${unreadable.code} ${unreadable.err.trim()}`,
  );

  console.log("=== the run that wrote it ===");
  const runs = [
    { id: "old", command: "pretrain", argv: ["--out", m], queuedAt: 1 },
    { id: "new", command: "pretrain", argv: ["--out", m, "--resume", m], queuedAt: 2 },
    { id: "export", command: "export", argv: ["--out", base], queuedAt: 3 },
    {
      id: "other",
      command: "pretrain",
      argv: ["--out", path.join(ws, "elsewhere.gguf")],
      queuedAt: 4,
    },
  ];
  check(
    "the newest run of the manifest's command that wrote the file",
    runForModel(m, "pretrain", runs) === "new",
  );
  check(
    "no link to a run of another command than the manifest names",
    runForModel(base, "pretrain", runs) === null,
  );
  check(
    "with no manifest, the newest run that wrote the file",
    runForModel(base, null, runs) === "export",
  );
  check(
    "a run the app no longer knows gives no link",
    runForModel(step10, "pretrain", runs) === null,
  );
  // On Windows, both sides build the path with node:path's join, so both carry "\\". Shown
  // here with path.win32 on any OS: a job's resolved --out, and the path the scan builds.
  const winWs = "C:\\Users\\me\\Documents\\GGUF Trainer";
  const pretrain = {
    name: "pretrain",
    flags: [{ name: "out", type: "string", path: "file-out", default: null }],
  } as unknown as Parameters<typeof resolveArgvPaths>[0];
  const winArgv = resolveArgvPaths(
    pretrain,
    ["--out", "proj/models/m.gguf"],
    { workspace: winWs, cwd: "C:\\runs\\j" },
    { isAbsolute: path.win32.isAbsolute, join: path.win32.join, exists: () => false },
  ).argv;
  const winScanned = path.win32.join(
    path.win32.join(path.win32.join(winWs, "proj"), "models"),
    "m.gguf",
  );
  check(
    "with Windows paths, the file the scan finds links to the run that wrote it",
    runForModel(winScanned, "pretrain", [
      { id: "win", command: "pretrain", argv: winArgv, queuedAt: 1 },
    ]) === "win",
    `${winScanned} / ${winArgv.join(" ")}`,
  );
} finally {
  fs.rmSync(ws, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} app models checks failed`);
console.log("app-models: all checks passed");
