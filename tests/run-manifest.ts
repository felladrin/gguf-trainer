// The run manifest: <out>.run.json, written when a job with an --out starts,
// re-run by `rerun`, and read by the app's Run again. Checks that re-running
// reproduces the original flags exactly, that the file holds no absolute path,
// home path or user name, that rerun refuses an entry reaching outside --root,
// that stamps are copied and checked, and that a resume appends while a usage
// error leaves the previous file as it was. All on CPU except the last section.
//
// Run: bun --no-install tests/run-manifest.ts

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { homedir, tmpdir, userInfo } from "node:os";
import { dirname, join, resolve } from "node:path";
import { type Command, parse, UsageError } from "../src/cli/args.ts";
import { runWithManifest } from "../src/cli/run-manifest.ts";
import { chatCorpusCommand } from "../src/commands/chat-corpus.ts";
import { pretrainCommand, TRAIN_SEEDS } from "../src/commands/pretrain.ts";
import {
  checkContained,
  manifestPath,
  noteAdapter,
  noteRate,
  parseManifest,
  relativizeArgv,
  resolveArgv,
  type RunEntry,
  type RunManifest,
  type RunRate,
  stampMismatch,
  stampsOf,
} from "../src/train/manifest.ts";
import { parseStepLine } from "../src/train/progress.ts";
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
// Data kept in the home folder, while outputs go to the OS temp folder.
const home = await mkdtemp(join(homedir(), ".gguf-run-manifest-"));
const noAbsolute = (m: unknown) => !JSON.stringify(m).includes(dir);
/** Why a manifest's text would identify the machine or its user, or null. */
function leak(text: string): string | null {
  // Also without the leading separator or drive: a tree root at the filesystem
  // root stores "tmp/..." or "home/...".
  const forms = (p: string) => {
    const slash = p.split("\\").join("/");
    return [p, slash, JSON.stringify(p).slice(1, -1), slash.replace(/^([a-zA-Z]:)?\/+/, "")];
  };
  for (const [what, p] of [["the home path", homedir()], ["the temp folder", dir]] as const) {
    if (forms(p).some((f) => text.includes(f))) return `holds ${what}`;
  }
  const user = userInfo().username.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  if (new RegExp(`(^|[/"\\\\])${user}([/"\\\\]|$)`).test(text)) return "names the user";
  return null;
}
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

  // 0. Privacy and containment. Every check here runs and reports, so a run on
  //    code without them shows each one failing for its own reason.
  const failures: string[] = [];
  const check = (cond: boolean, msg: string) => {
    if (!cond) failures.push(msg);
    console.log(`  ${cond ? "ok  " : "FAIL"} ${msg.split(":")[0]}`);
  };
  writeFileSync(join(home, "raw.txt"), "the cat sat<|endoftext|>on the mat");
  writeFileSync(join(home, "base.tokenizer.json"), JSON.stringify(tok.export()));
  const privOut = join(dir, "priv", "t");
  mkdirSync(dirname(privOut));
  const priv = await cli([
    "tokenize",
    "--text",
    join(home, "raw.txt"),
    "--out",
    privOut,
    "--tokenizer",
    join(home, "base.tokenizer.json"),
  ], dir);
  const privText = existsSync(manifestPath(privOut))
    ? readFileSync(manifestPath(privOut), "utf8")
    : "";
  check(priv.code === 0 && privText !== "", `tokenize with home inputs ran: ${priv.err}`);
  check(
    leak(privText) === null,
    `a manifest with home inputs and a temp output names no home, temp folder or user: ${
      leak(privText)
    } ${privText}`,
  );
  const privBare = await cli(["rerun", "--manifest", manifestPath(privOut)], dir);
  check(
    privBare.code === 1 && privBare.err.includes("--root"),
    `rerun of it without --root asks for one: ${privBare.code} ${privBare.err}`,
  );
  const homeExport = join(home, "shared.run.json");
  const tmpManifest = join(dir, "shared-src", "s.run.json");
  mkdirSync(dirname(tmpManifest));
  writeFileSync(join(dir, "shared-src", "raw.txt"), "the cat sat");
  const src = await cli([
    "tokenize",
    "--text",
    "raw.txt",
    "--out",
    "s",
    "--tokenizer",
    join(corpus, "a.tokenizer.json"),
  ], join(dir, "shared-src"));
  const ex0 = await cli(["rerun", "--manifest", tmpManifest, "--export", homeExport], dir);
  const exText = existsSync(homeExport) ? readFileSync(homeExport, "utf8") : "";
  check(src.code === 0 && ex0.code === 0 && exText !== "", `export ran: ${src.err} ${ex0.err}`);
  check(
    leak(exText) === null,
    `an export from the temp folder into the home folder names none either: ${
      leak(exText)
    } ${exText}`,
  );

  // Crafted entries, run against a root the person chose.
  const R = join(dir, "r");
  mkdirSync(join(R, "in"), { recursive: true });
  writeFileSync(join(R, "in", "raw.txt"), "the cat sat");
  writeFileSync(join(R, "in", "base.tokenizer.json"), JSON.stringify(tok.export()));
  const crafted = async (name: string, e: Partial<RunEntry>) => {
    const entry = {
      command: "tokenize",
      argv: ["--text", "in/raw.txt", "--out", "o", "--tokenizer", "in/base.tokenizer.json"],
      pathFlags: ["text", "out", "tokenizer"],
      rootUp: 0,
      external: [],
      date: "",
      versions: { cli: "", bun: "", webgpu: "" },
      stamps: {},
      seed: null,
      machine: { platform: "", arch: "", release: "", adapter: null },
      ...e,
    };
    writeFileSync(join(R, `${name}.run.json`), JSON.stringify({ format: 1, runs: [entry] }));
    return await cli(["rerun", "--manifest", join(R, `${name}.run.json`), "--root", R], dir);
  };
  const fine = await crafted("fine", {});
  check(fine.code === 0, `a contained entry runs: ${fine.err}`);
  const escape = await crafted("escape", {
    argv: [
      "--text",
      "in/raw.txt",
      "--out",
      "../outside/pwned",
      "--tokenizer",
      "in/base.tokenizer.json",
    ],
  });
  check(
    escape.code === 1 && escape.err.includes("--out") && !existsSync(join(dir, "outside")),
    `a listed path climbing out with .. is refused, naming the flag: ${escape.code} ${escape.err}`,
  );
  const unlisted = await crafted("unlisted", {
    argv: ["--text", "in/raw.txt", "--out", "o2", "--tokenizer", join(home, "base.tokenizer.json")],
    pathFlags: ["text", "out"],
  });
  check(
    unlisted.code === 1 && unlisted.err.includes("--tokenizer") &&
      !existsSync(join(R, "o2.tokens")),
    `an unlisted absolute input is refused, naming the flag: ${unlisted.code} ${unlisted.err}`,
  );
  const listedAbs = await crafted("listed-abs", {
    argv: [
      "--text",
      join(R, "in", "raw.txt"),
      "--out",
      "o3",
      "--tokenizer",
      "in/base.tokenizer.json",
    ],
  });
  check(
    listedAbs.code === 1 && listedAbs.err.includes("--text") && listedAbs.err.includes("absolute"),
    `a listed absolute path is refused, naming the flag: ${listedAbs.code} ${listedAbs.err}`,
  );
  const unlistedOut = await crafted("unlisted-out", { pathFlags: ["text", "tokenizer"] });
  check(
    unlistedOut.code === 1 && unlistedOut.err.includes("--out"),
    `an output not listed in pathFlags is refused: ${unlistedOut.code} ${unlistedOut.err}`,
  );
  const stampOut = await crafted("stamp-out", { stamps: { "../x.tokens": null } });
  check(
    stampOut.code === 1 && stampOut.err.includes("../x.tokens"),
    `a stamp key climbing out is refused: ${stampOut.code} ${stampOut.err}`,
  );
  const self = await crafted("self", {
    command: "rerun",
    argv: ["--manifest", "fine.run.json"],
    pathFlags: ["manifest"],
  });
  check(
    self.code === 1 && self.err.includes('"rerun"'),
    `an entry for rerun itself is refused: ${self.err}`,
  );
  // A value the manifest does not list as a path stays raw and would be read
  // from the cwd: every comma part of it must be a Hugging Face id naming nothing local.
  mkdirSync(join(dir, "outside"));
  writeFileSync(join(dir, "outside", "secret.txt"), "a secret");
  const unlistedText = (argv0: string) => ({
    argv: ["--text", argv0, "--out", "o", "--tokenizer", "in/base.tokenizer.json"],
    pathFlags: ["out", "tokenizer"],
  });
  for (
    const [name, value] of [
      ["comma-abs", `in/raw.txt,${join(dir, "outside", "secret.txt")}`],
      ["comma-up", "in/raw.txt,../outside/secret.txt"],
      ["cwd-rel", "outside/secret.txt"],
      ["listed-comma-abs", `in/raw.txt,${join(dir, "outside", "secret.txt")}`],
    ] as const
  ) {
    const e = name === "listed-comma-abs"
      ? { argv: unlistedText(value).argv }
      : unlistedText(value);
    rmSync(join(R, "o.tokens"), { force: true });
    const r = await crafted(name, e);
    check(
      r.code === 1 && r.err.includes("--text") && !existsSync(join(R, "o.tokens")),
      `${name}: --text ${value} is refused before anything is read: ${r.code} ${r.err}`,
    );
  }
  const spec = { flags: [{ name: "data", path: "file-in" }, { name: "out", path: "prefix-out" }] };
  const entryWith = (data: string) =>
    ({
      argv: ["--data", data, "--out", "o"],
      pathFlags: ["out"],
      stamps: {},
    }) as unknown as RunEntry;
  const refuses = (data: string) => {
    try {
      checkContained(spec, entryWith(data), R, dir);
      return false;
    } catch (e) {
      return e instanceof UsageError && e.message.includes("--data");
    }
  };
  check(!refuses("HuggingFaceTB/smol-smoltalk"), "an unlisted Hugging Face id passes");
  check(refuses("https://example.com/x.jsonl"), "an unlisted URL is refused");
  check(!refuses("org-a/set-a,org-b/set-b"), "an unlisted list is checked part by part");
  check(refuses("in/raw.txt"), "an unlisted id-shaped value naming a file under --root is refused");
  // grpo --reward loads any value that is not a built-in name as a module, and
  // its top-level code runs on import. Each form liva found must be refused
  // before grpo starts, so no module writes its mark.
  const mark = join(dir, "mark.txt");
  const evil = (file: string) => {
    writeFileSync(
      join(R, file),
      `import { appendFileSync } from "node:fs";\nappendFileSync(${JSON.stringify(mark)}, ${
        JSON.stringify(file + "\n")
      });\nexport const f = () => 0;\n`,
    );
    return file;
  };
  // Absolute, so each resolves whatever folder rerun runs from: the manifest
  // keeps --reward as written, and a relative one failing to resolve would
  // pass this check without proving anything.
  const abs = (file: string) => join(R, evil(file));
  const url = (file: string) => `file://${abs(file).split("\\").join("/")}`;
  const rewardForms: [string, string][] = [
    ["control", `${abs("evil10.ts")}:f`],
    ["relative", "evil10.ts:f"],
    ["file URL", `${url("evil10.ts")}:f`],
    ["export name with /", `${abs("evil.ts")}:a/b`],
    ["export name with a backslash", `${abs("evil9.ts")}:f\\x`],
    ["file URL with a query", `${url("evil2.ts")}?x:f`],
    ["file URL with a hash", `${url("evil3.ts")}#x:f`],
    ["upper-case extension", `${abs("evil4.TS")}:f`],
    [".mts", `${abs("evil5.mts")}:f`],
    [".cts", `${abs("evil6.cts")}:f`],
    [".jsx", `${abs("evil7.jsx")}:f`],
    ["no extension", `${abs("evil8")}:f`],
  ];
  writeFileSync(join(R, "rows.jsonl"), '{"prompt":"1+1","answer":"2"}\n');
  for (const [what, reward] of rewardForms) {
    const r = await crafted(`reward-${what.replace(/\W+/g, "-")}`, {
      command: "grpo",
      argv: [
        "--resume",
        "in/base.gguf",
        "--out",
        "g.gguf",
        "--data",
        "rows.jsonl",
        "--updates",
        "1",
        "--reward",
        reward,
      ],
      pathFlags: ["resume", "out", "data"],
    });
    const ran = existsSync(mark) ? readFileSync(mark, "utf8").trim() : "";
    check(
      r.code === 1 && r.err.includes("rerun never loads code") && ran === "",
      `grpo --reward as ${what} is refused before any module loads: ${r.code} ran=[${ran}] ${r.err}`,
    );
    rmSync(mark, { force: true });
  }
  const { grpoCommand } = await import("../src/commands/grpo.ts");
  const builtin = (() => {
    try {
      checkContained(
        grpoCommand,
        {
          argv: [
            "--resume",
            "in/base.gguf",
            "--out",
            "g.gguf",
            "--updates",
            "1",
            "--reward",
            "boxed",
          ],
          pathFlags: ["resume", "out"],
          stamps: {},
        } as unknown as RunEntry,
        R,
        dir,
      );
      return true;
    } catch {
      return false;
    }
  })();
  check(builtin, "a built-in reward name passes");
  const up = await cli(["rerun", "--manifest", join(R, "fine.run.json")], dir);
  check(up.code === 0, `an entry with every file under the manifest needs no --root: ${up.err}`);
  if (failures.length > 0) {
    throw new Error(`${failures.length} check(s) failed:\n${failures.join("\n")}`);
  }

  // 1. Paths relative to the tree root, back again exactly.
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
    rel.rootUp === 1 && rel.external.length === 0 && same(rel.argv, [
      "--data",
      "corpus/a.tokens",
      "--out",
      "out/m.gguf",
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
    rootUp: rel.rootUp,
    external: rel.external,
    stamps: stampsOf(rel.files),
  } as RunEntry;
  const back = resolveArgv(pretrainCommand, entry, dir);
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
      hf.argv[3] === "work/data/chat",
    `an HF id must stay raw: ${JSON.stringify(hf)}`,
  );

  // 2. Stamps are copied, and checked against the file found later.
  ok(
    same(entry.stamps["corpus/a.tokens"], readJSON(`${tokens}.id`)),
    `the .id stamp must be copied: ${JSON.stringify(entry.stamps)}`,
  );
  ok(stampMismatch(entry, dir) === null, "a matching file is no mismatch");
  const changed = readJSON<{ bytes: number }>(`${tokens}.id`);
  writeFileSync(`${tokens}.id`, JSON.stringify({ ...changed, bytes: changed.bytes + 2 }));
  ok(
    (stampMismatch(entry, dir) ?? "").includes(tokens),
    "a changed stamp must be named as a mismatch",
  );
  await stampTokenFile(tokens, tok.export(), tok.vocabSize, bpt);

  // 3. runWithManifest: a fresh run writes one entry, a resume appends, a
  //    usage error puts the previous file back.
  let failNext = false, adapterNext = false, rateNext: RunRate | null = null;
  let noted: boolean | null = null;
  let sawOutFolder: boolean | null = null, makeNext = false, crashNext = false;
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
    run: (v) => {
      sawOutFolder = existsSync(dirname(resolve(v.str("out"))));
      // The adapter opens before the run makes its folder, as a GPU run's does.
      if (adapterNext) noteAdapter("Test GPU", "vendor", "arch");
      if (rateNext) noted = noteRate(rateNext);
      if (makeNext) mkdirSync(dirname(resolve(v.str("out"))), { recursive: true });
      if (crashNext) throw new Error("crashed");
      if (failNext) throw new UsageError("refused");
    },
  };
  // What pretrain records when a run ends or stops on a checkpoint (#218).
  const RATE: RunRate = {
    tokensPerSecond: 1234.5,
    fromStep: 100,
    toStep: 250,
    seconds: 3.9,
    ended: "2026-12-22T23:00:00.000Z",
    key: {
      arch: "gemma3",
      hidden: 64,
      layers: 1,
      headDim: 16,
      vocab: 280,
      params: 5000,
      seqLen: 8,
      batch: 1,
      lossChunk: 0,
      reclaim: false,
      recompute: true,
      loraRank: 0,
      gradRank: 0,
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
      same(m.runs[0].argv, ["--out", "out/f.gguf", "--data", "corpus/a.tokens"]) &&
      m.runs[0].rootUp === 1 && m.runs[1].rootUp === 0 &&
      same(m.runs[1].argv, ["--out", "f.gguf", "--resume", "f.gguf", "--seed", "9"]) &&
      m.runs[1].seed === 9 && m.runs[0].machine.adapter === null &&
      same(m.runs[1].machine.adapter, {
        description: "Test GPU",
        vendor: "vendor",
        architecture: "arch",
      }),
    `a resume appends its own entry, with the adapter it opened: ${JSON.stringify(m.runs)}`,
  );
  // A stop request throws after the run noted its rate: the entry keeps it.
  rateNext = RATE;
  crashNext = true;
  await runWithManifest(fake, ["--out", "f.gguf", "--resume", "f.gguf"], outDir).catch(() => {});
  rateNext = null;
  crashNext = false;
  const rated = parseManifest(readFileSync(fakeManifest, "utf8"), fakeManifest);
  ok(
    rated.runs.length === 3 && same(rated.runs[2].rate, RATE) &&
      rated.runs[0].rate === undefined && rated.runs[1].rate === undefined,
    `the rate goes into the run's own entry and parses back: ${JSON.stringify(rated.runs)}`,
  );
  // A rate parseManifest refuses is never written, so the manifest stays readable
  // for the run's resume and rerun (#227 review: a stop in the first step).
  rateNext = { ...RATE, tokensPerSecond: 0, toStep: RATE.fromStep };
  await runWithManifest(fake, ["--out", "f.gguf", "--resume", "f.gguf"], outDir);
  rateNext = null;
  const kept = parseManifest(readFileSync(fakeManifest, "utf8"), fakeManifest);
  ok(
    noted === false && kept.runs.length === 4 && kept.runs[3].rate === undefined,
    `a rate the manifest refuses is not written: noted ${noted}, ${JSON.stringify(kept.runs[3])}`,
  );
  const badRates: [string, unknown][] = [
    ["a zero rate", { ...RATE, tokensPerSecond: 0 }],
    ["a rate that is not a number", { ...RATE, tokensPerSecond: "fast" }],
    ["no steps", { ...RATE, toStep: RATE.fromStep }],
    ["a key field of another type", { ...RATE, key: { ...RATE.key, batch: "1" } }],
    ["a key without a field", { ...RATE, key: { ...RATE.key, recompute: undefined } }],
  ];
  for (const [what, bad] of badRates) {
    const text = JSON.stringify({ ...rated, runs: [{ ...rated.runs[2], rate: bad }] });
    const refusedRate = (() => {
      try {
        parseManifest(text, "bad.run.json");
        return false;
      } catch (e) {
        return e instanceof UsageError;
      }
    })();
    ok(refusedRate, `a manifest whose rate has ${what} is refused`);
  }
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
  ok(!existsSync(manifestPath(fresh)), "a usage error with no previous manifest leaves none");
  // run-lock (#186): pretrain refuses an --out whose folder is missing, so the
  // manifest must not make that folder before the command looks.
  ok(
    sawOutFolder === false && !existsSync(join(dir, "new")),
    "the command sees a missing --out folder as missing, and none is left behind",
  );
  failNext = false;
  crashNext = true;
  await runWithManifest(fake, ["--out", fresh], work).catch(() => {});
  crashNext = false;
  ok(
    !existsSync(manifestPath(fresh)) && !existsSync(join(dir, "new")),
    "a run that crashes before making its folder leaves no manifest and no folder",
  );
  makeNext = true;
  adapterNext = true;
  await runWithManifest(fake, ["--out", fresh], work);
  makeNext = false;
  adapterNext = false;
  const late = existsSync(manifestPath(fresh)) ? readJSON<RunManifest>(manifestPath(fresh)) : null;
  ok(
    late?.runs.length === 1 && late.runs[0].machine.adapter?.description === "Test GPU",
    `a run that makes its own folder gets its manifest when it ends, adapter included: ${
      JSON.stringify(late)
    }`,
  );
  await runWithManifest(fake, ["--out", fakeOut], work);
  ok(readJSON<RunManifest>(fakeManifest).runs.length === 1, "a fresh run replaces the file");
  // --resume from another file (a base model, as grpo always takes) starts a new
  // run on this output: only continuing the output itself appends.
  await runWithManifest(fake, ["--out", fakeOut, "--resume", tokens], work);
  ok(
    readJSON<RunManifest>(fakeManifest).runs.length === 1,
    "a --resume from another file replaces the manifest",
  );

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
      "corpus/t.txt",
      "--out",
      "out/t",
      "--tokenizer",
      "corpus/base.tokenizer.json",
    ]) && first.runs[0].rootUp === 1 && first.runs[0].seed === null && noAbsolute(first),
    `tokenize's manifest: ${JSON.stringify(first.runs[0])}`,
  );
  const firstTokens = readFileSync(join(outDir, "t.tokens"));
  const bare = await cli(["rerun", "--manifest", tm], tmpdir());
  ok(
    bare.code === 1 && bare.err.includes(`--root ${dir}`),
    `files above the manifest need --root, and the message names it: ${bare.err}`,
  );
  const again = await cli(["rerun", "--manifest", tm, "--root", dir], tmpdir());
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
  // A --json run keeps its one JSON document on stdout when re-run: rerun's
  // own line goes to stderr with the rest of the progress.
  const tj = await cli([
    "tokenize",
    "--text",
    "../corpus/t.txt",
    "--out",
    "../out/tj",
    "--tokenizer",
    "../corpus/base.tokenizer.json",
    "--json",
  ], work);
  ok(tj.code === 0 && JSON.parse(tj.out).tokenCount > 0, `tokenize --json: ${tj.err}`);
  const rj = await cli(
    ["rerun", "--manifest", manifestPath(join(outDir, "tj")), "--root", dir],
    work,
  );
  let rjDoc: { tokenCount?: number } | null = null;
  try {
    rjDoc = JSON.parse(rj.out);
  } catch {
    rjDoc = null;
  }
  ok(
    rj.code === 0 && rjDoc?.tokenCount === JSON.parse(tj.out).tokenCount &&
      rj.err.includes("Re-running entry 1 of 1"),
    `a re-run of a --json run prints one JSON document on stdout: ${rj.code} ${
      rj.out.slice(0, 200)
    }`,
  );

  // Export inside the tree: the same paths, the tree root now two folders up.
  const docs = join(dir, "docs", "measurements");
  mkdirSync(docs, { recursive: true });
  const exported = join(docs, "t.run.json");
  const ex = await cli(["rerun", "--manifest", tm, "--export", exported], work);
  ok(ex.code === 0, `export failed: ${ex.err || ex.out}`);
  const em = readJSON<RunManifest>(exported);
  ok(
    em.runs[0].argv[1] === "corpus/t.txt" && em.runs[0].argv[3] === "out/t" &&
      em.runs[0].rootUp === 2 && noAbsolute(em),
    `an export keeps the tree's paths: ${JSON.stringify(em.runs[0])}`,
  );
  const fromExport = await cli(["rerun", "--manifest", exported, "--root", dir], tmpdir());
  ok(fromExport.code === 0, `rerun from the export failed: ${fromExport.err || fromExport.out}`);
  ok(
    same(readJSON<RunManifest>(tm).runs[0].argv, first.runs[0].argv),
    "the export re-runs the same flags",
  );

  // A recorded .tokens input that is gone is refused before anything runs.
  const stamped: RunManifest = {
    ...first,
    runs: [{ ...first.runs[0], stamps: { "corpus/gone.tokens": readJSON(`${tokens}.id`) } }],
  };
  writeFileSync(join(outDir, "stamped.run.json"), JSON.stringify(stamped));
  const gone = await cli(
    ["rerun", "--manifest", join(outDir, "stamped.run.json"), "--root", dir],
    work,
  );
  ok(
    gone.code === 1 && gone.err.includes("gone.tokens"),
    `a missing stamped input must exit 1: ${gone.err}`,
  );

  // 5. The app's Run again: the job's own entry, checked; otherwise the saved argv.
  const jobArgv = resolveArgv(
    (await import("../src/commands/tokenize.ts")).tokenizeCommand,
    readJSON<RunManifest>(tm).runs[0],
    dir,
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
    other.ok && other.from === "argv.json" && (other.note ?? "").includes("no entry"),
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

  // A --dry-run checks a run and starts nothing, so it records nothing.
  const dry = await cli([
    "pretrain",
    "--data",
    tokens,
    "--out",
    join(outDir, "dry.gguf"),
    "--steps",
    "10",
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
    "--dry-run",
  ], work);
  ok(
    !existsSync(manifestPath(join(outDir, "dry.gguf"))),
    `pretrain --dry-run must write no run manifest (exit ${dry.code}): ${dry.err}`,
  );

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
        pm.runs[0].stamps["corpus/a.tokens"] !== undefined,
      `pretrain's manifest: ${JSON.stringify(pm.runs[0])}`,
    );
    const pr = await cli(
      ["rerun", "--manifest", manifestPath(join(outDir, "p.gguf")), "--root", dir],
      tmpdir(),
    );
    ok(pr.code === 0, `pretrain rerun failed: ${pr.err || pr.out}`);
    ok(
      pm.runs[0].rate?.fromStep === 0 && pm.runs[0].rate.toStep === 1,
      `a finished pretrain records its rate: ${JSON.stringify(pm.runs[0].rate)}`,
    );

    // A tiny pretrain on `out` that a stop file stops (the app's Cancel), once its
    // stdout shows `when`. It returns the exit code, the step it saved and its rate.
    const stopRun = async (
      out: string,
      steps: string,
      when: (stdout: string) => boolean,
      env: Record<string, string> = {},
    ) => {
      const stopFile = `${out}.stop`;
      const run = Bun.spawn(
        [
          "bun",
          "--no-install",
          resolve(import.meta.dir, "..", "cli.ts"),
          ...tiny.map((a) => (a === join(outDir, "p.gguf") ? out : a)),
          "--steps",
          steps,
        ],
        {
          cwd: work,
          stdout: "pipe",
          stderr: "pipe",
          env: { ...process.env, ...env, GGUF_TRAINER_STOP_FILE: stopFile },
        },
      );
      const err = new Response(run.stderr).text();
      const reader = run.stdout.getReader();
      const decoder = new TextDecoder();
      let stdout = "";
      let requested = false;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        stdout += decoder.decode(value, { stream: true });
        if (!requested && when(stdout)) {
          writeFileSync(stopFile, "stop");
          requested = true;
        }
      }
      const code = await run.exited;
      const savedAt = Number(/Stopped on request after step (\d+)/.exec(stdout)?.[1]);
      const m = existsSync(manifestPath(out)) ? readJSON<RunManifest>(manifestPath(out)) : null;
      return { code, savedAt, rate: m?.runs[0].rate, err: (await err).slice(-300) };
    };

    // A stop request after a checkpoint records the rate of the steps the run
    // trained, step 0 up to the saved step, and exits 2 (#218). The rate is the
    // normal end's formula over those steps: 1 x 8 tokens each.
    const stopped = await stopRun(
      join(outDir, "s.gguf"),
      "100000",
      (out) => out.split("\n").some((l) => parseStepLine(l) !== null),
    );
    const r = stopped.rate;
    ok(
      stopped.code === 2 && stopped.savedAt > 0 && r?.fromStep === 0 &&
        r.toStep === stopped.savedAt + 1 && r.key.batch === 1 && r.key.seqLen === 8 &&
        Math.abs(r.tokensPerSecond - (r.toStep * 8) / Math.max(1, r.seconds)) < 1e-6,
      `a stop request records the rate of the steps it trained (exit ${stopped.code}, step ${stopped.savedAt}): ${
        JSON.stringify(r)
      } ${stopped.err}`,
    );

    // A stop in the run's first step still writes a manifest the CLI reads back, so the
    // resume the stop prints runs (#227 review: a zero rate made it unreadable).
    const firstOut = join(outDir, "first.gguf");
    const held = await stopRun(
      firstOut,
      "4",
      (out) => out.includes("test hold: waiting for a stop request before the first step"),
      { GGUF_TRAINER_TEST_HOLD_START: "1" },
    );
    const resumed = await cli(
      [
        ...tiny.map((a) => (a === join(outDir, "p.gguf") ? firstOut : a)),
        "--steps",
        "4",
        "--resume",
        firstOut,
        "--start-step",
        String(held.savedAt),
      ],
      work,
    );
    ok(
      held.code === 2 && Number.isInteger(held.savedAt) && resumed.code === 0,
      `a run stopped in its first step resumes (stop exit ${held.code} at step ${held.savedAt}, rate ${
        JSON.stringify(held.rate)
      }; resume exit ${resumed.code}): ${(resumed.err || resumed.out).slice(-300)}`,
    );

    // A resumed run's rate covers the steps it trained, from the first step it logs
    // (whichever step a resume starts at) up to --steps; counted from 0 it would read
    // too fast by steps / (steps - N). The hold stops the run at the checkpoint of
    // step 5 (under 30 steps every step checkpoints).
    const midOut = join(outDir, "mid.gguf");
    const mid = await stopRun(
      midOut,
      "20",
      (out) => out.includes("test hold: waiting for a stop request at the checkpoint of step 5"),
      { GGUF_TRAINER_TEST_HOLD_CKPT: "5" },
    );
    const again = await cli(
      [
        ...tiny.map((a) => (a === join(outDir, "p.gguf") ? midOut : a)),
        "--steps",
        "20",
        "--resume",
        midOut,
        "--start-step",
        String(mid.savedAt),
      ],
      work,
    );
    const firstLogged = again.out.split("\n").map(parseStepLine).find((l) => l !== null)?.step;
    const midRuns = existsSync(manifestPath(midOut))
      ? readJSON<RunManifest>(manifestPath(midOut)).runs
      : [];
    const resumedRate = midRuns.at(-1)?.rate;
    ok(
      mid.code === 2 && mid.savedAt > 0 && again.code === 0 && midRuns.length === 2 &&
        firstLogged !== undefined && firstLogged >= mid.savedAt &&
        resumedRate?.fromStep === firstLogged && resumedRate.toStep === 20,
      `a resumed run's rate starts at the first step it logs (stopped at ${mid.savedAt}, ` +
        `resume exit ${again.code}, first step line ${firstLogged}): ${
          JSON.stringify(resumedRate)
        } ` +
        `${(again.err || mid.err).slice(-200)}`,
    );
  }

  console.log("run-manifest: all assertions passed");
} finally {
  await rm(dir, { recursive: true, force: true });
  await rm(home, { recursive: true, force: true });
}
