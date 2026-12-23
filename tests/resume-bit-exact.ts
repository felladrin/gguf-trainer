// A run stopped on request and resumed as its stop message says (`--resume <out> --start-step N`,
// the same --steps) ends byte for byte where the uninterrupted run ends, GGUF and .optstate, on
// the same machine and adapter (issue #219). Before this, a resume from `[ckpt @ N]` trained step
// N a second time: that checkpoint is written after step N.
//
// It also pins the edges of that rule:
// - a stop asked for before the first step is acted on after step 1, since a checkpoint after
//   step 0 could not be continued (`--start-step 0` starts a new schedule);
// - a checkpoint written after the last step holds the whole schedule, so it reads as finished;
// - an --inject run resumes the same way, with injection from the same global step;
// - a finetune resumes the same way.
//
// The comparison is of whole files, so it skips no key: there is no timestamp in either file.
// Trains tiny models on the GPU and SKIPs without an adapter unless GGUF_TRAINER_REQUIRE_GPU=1.
// Run: bun --no-install tests/resume-bit-exact.ts

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import { initWebGPU } from "../src/backend/webgpu.ts";
import { readOptStateFile } from "../src/backend/muon-gpu.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { readGGUF } from "../src/gguf/gguf.ts";
import { parseEvalLine, parseStepLine } from "../src/train/progress.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-resume-bit-exact-"));

interface Done {
  code: number | null;
  out: string;
  err: string;
}

/**
 * Run the CLI in `dir`. With `stopOn`, write the run's stop file once a stdout line
 * starts with it: the test-only holds print such a line and wait for the request.
 */
function cli(args: string[], env: Record<string, string> = {}, stopOn?: string): Promise<Done> {
  const stopFile = path.join(dir, `stop-${Math.random().toString(36).slice(2)}`);
  const child = spawn(process.execPath, ["--no-install", path.join(root, "cli.ts"), ...args], {
    cwd: dir,
    env: { ...process.env, GGUF_TRAINER_STOP_FILE: stopFile, ...env },
  });
  let out = "";
  let err = "";
  let asked = false;
  const watchdog = setTimeout(() => child.kill("SIGKILL"), 120_000);
  child.stdout.on("data", (c) => {
    out += c;
    if (stopOn && !asked && out.split("\n").some((l) => l.startsWith(stopOn))) {
      asked = true;
      fs.writeFileSync(stopFile, "stop");
    }
  });
  child.stderr.on("data", (c) => (err += c));
  return new Promise((resolve) =>
    child.on("close", (code) => {
      clearTimeout(watchdog);
      resolve({ code, out, err });
    })
  );
}

const tail = (r: Done) => `exit ${r.code}: ${r.err.trim().split("\n").slice(-2).join(" | ")}`;
const stepLines = (r: Done) => r.out.split("\n").flatMap((l) => parseStepLine(l) ?? []);

/** Null when the two files are byte-identical, else the first GGUF part that differs. */
function ggufDifference(a: string, b: string): string | null {
  const ba = fs.readFileSync(a);
  const bb = fs.readFileSync(b);
  if (Buffer.compare(ba, bb) === 0) return null;
  const ga = readGGUF(ba);
  const gb = readGGUF(bb);
  for (const [k, v] of ga.metadata) {
    const js = (x: unknown) => JSON.stringify(x, (_, y) => typeof y === "bigint" ? `${y}` : y);
    if (js(v) !== js(gb.metadata.get(k))) return `metadata ${k}`;
  }
  for (let i = 0; i < ga.tensors.length; i++) {
    const ta = ga.tensors[i];
    const tb = gb.tensors[i];
    if (!tb || ta.name !== tb.name || Buffer.compare(ta.data, tb.data) !== 0) {
      return `tensor ${ta.name}`;
    }
  }
  return "the file layout";
}

/** Null when the two sidecars are byte-identical, else the first field that differs. */
async function optDifference(a: string, b: string): Promise<string | null> {
  if (Buffer.compare(fs.readFileSync(a), fs.readFileSync(b)) === 0) return null;
  const oa = await readOptStateFile(a);
  const ob = await readOptStateFile(b);
  if (oa.adamT !== ob.adamT) return `adamT ${oa.adamT} vs ${ob.adamT}`;
  if (oa.step !== ob.step) return `step ${oa.step} vs ${ob.step}`;
  for (const key of ["muonMomentum", "adamM", "adamV"] as const) {
    for (let i = 0; i < oa[key].length; i++) {
      const x = oa[key][i];
      const y = ob[key][i];
      const bytes = (f: Float32Array) => new Uint8Array(f.buffer, f.byteOffset, f.byteLength);
      if (!y || Buffer.compare(bytes(x), bytes(y)) !== 0) {
        return `${key}[${i}]`;
      }
    }
  }
  return "the file layout";
}

/** Compare a finished pair with the uninterrupted run's, GGUF and sidecar. */
async function sameAsUninterrupted(label: string, out: string, base: string) {
  const missing = [out, `${out}.optstate`].filter((f) => !fs.existsSync(path.join(dir, f)));
  if (missing.length > 0) return check(`${label}: the pair exists`, false, missing.join(", "));
  const g = ggufDifference(path.join(dir, base), path.join(dir, out));
  check(`${label}: the GGUF is byte-identical to the uninterrupted run's`, g === null, g ?? "");
  const o = await optDifference(
    path.join(dir, `${base}.optstate`),
    path.join(dir, `${out}.optstate`),
  );
  check(`${label}: and so is the .optstate`, o === null, o ?? "");
}

try {
  const loadError = gpuRuntimeLoadError();
  const gpu = loadError ? null : await initWebGPU();
  if (!gpu) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      check("a GPU adapter exists", false, String(loadError ?? "no adapter"));
    } else {
      console.log("  SKIP: no GPU adapter found");
    }
  } else {
    const words = "the a fox dog runs sleeps over under near big small red blue cat sees bird tree"
      .split(" ");
    const rng = mulberry32(3);
    const text = Array.from(
      { length: 4000 },
      (_, i) =>
        words[Math.floor(rng() * words.length)] + (i % 40 === 39 ? ".\n<|endoftext|>\n" : " "),
    ).join("");
    fs.writeFileSync(path.join(dir, "corpus.txt"), text);
    const tok = new BPETokenizer();
    tok.train(text, 300);
    fs.writeFileSync(path.join(dir, "base.tokenizer.json"), JSON.stringify(tok.export()));
    const t = await cli([
      "tokenize",
      "--text",
      "corpus.txt",
      "--tokenizer",
      "base.tokenizer.json",
      "--out",
      "data",
    ]);
    if (t.code !== 0) throw new Error(`tokenize ${tail(t)}`);
    // Every arm reads the same token file: the run record names --data, so the two
    // files of a pair differ in it when one arm reads the text and the other the tokens.
    const shape = ["--arch", "qwen3", "--hidden", "64", "--layers", "1", "--seq-len", "32"];
    const run = [
      "--data",
      "data.tokens",
      ...shape,
      "--batch",
      "1",
      "--steps",
      "8",
      "--checkpoint-every",
      "1",
      "--keep-checkpoints",
    ];

    console.log("=== the uninterrupted run ===");
    const u = await cli(["pretrain", ...run, "--out", "u.gguf"]);
    check("pretrain, 8 steps: exit 0", u.code === 0, tail(u));
    const uLoss = new Map(stepLines(u).map((s) => [s.step, s.loss]));

    console.log("=== stopped at a scheduled checkpoint, then resumed ===");
    // The test-only hold keeps the checkpoint of step 3 open until the request
    // arrives, so the run stops at the next step's check, after step 4.
    const s = await cli(
      ["pretrain", ...run, "--out", "s.gguf"],
      { GGUF_TRAINER_TEST_HOLD_CKPT: "3" },
      "test hold: waiting for a stop request",
    );
    check(
      "the stop saves step 4 and exits 2",
      s.code === 2 && s.out.includes("Stopped on request after step 4. Resume with") &&
        s.out.includes("--start-step 4 and the same --steps"),
      tail(s),
    );
    const r = await cli([
      "pretrain",
      ...run,
      "--out",
      "s.gguf",
      "--resume",
      "s.gguf",
      "--start-step",
      "4",
    ]);
    const rSteps = stepLines(r);
    check(
      "the resume trains steps 5 to 7, each once",
      r.code === 0 && JSON.stringify(rSteps.map((x) => x.step)) === "[5,6,7]",
      `${JSON.stringify(rSteps.map((x) => x.step))}; ${tail(r)}`,
    );
    check(
      "with the losses the uninterrupted run printed at those steps",
      rSteps.length > 0 && rSteps.every((x) => uLoss.get(x.step) === x.loss),
      JSON.stringify(rSteps.map((x) => [x.step, x.loss, uLoss.get(x.step)])),
    );
    // Every checkpoint either side wrote, so a failure names the first step that differs.
    let firstDiff = "";
    for (let k = 1; k < 8 && !firstDiff; k++) {
      const a = path.join(dir, `u-step${k}.gguf`);
      const b = path.join(dir, `s-step${k}.gguf`);
      const d = fs.existsSync(b) ? ggufDifference(a, b) : "no s-step file";
      if (d) firstDiff = `step ${k}: ${d}`;
    }
    check("every kept checkpoint, steps 1 to 7, is byte-identical", firstDiff === "", firstDiff);
    await sameAsUninterrupted("the final pair", "s.gguf", "u.gguf");

    console.log("=== with --inject, stopped before its start, then resumed ===");
    // The inject window starts at a global step, which the resume counts from its own first
    // step: here injection starts at step 6, one step after the resume's first.
    const injText = Array.from(
      { length: 800 },
      (_, i) => words[(i * 7) % words.length] + (i % 40 === 39 ? ".\n<|endoftext|>\n" : " "),
    ).join("");
    fs.writeFileSync(path.join(dir, "inj.txt"), injText);
    const ti = await cli([
      "tokenize",
      "--text",
      "inj.txt",
      "--tokenizer",
      "base.tokenizer.json",
      "--out",
      "inj",
    ]);
    if (ti.code !== 0) throw new Error(`tokenize inj ${tail(ti)}`);
    const inj = [
      ...run,
      "--inject",
      "inj.tokens",
      "--inject-fraction",
      "0.5",
      "--inject-from-step",
      "6",
    ];
    const iu = await cli(["pretrain", ...inj, "--out", "iu.gguf"]);
    check("pretrain --inject, 8 steps: exit 0", iu.code === 0, tail(iu));
    const is = await cli(
      ["pretrain", ...inj, "--out", "is.gguf"],
      { GGUF_TRAINER_TEST_HOLD_CKPT: "3" },
      "test hold: waiting for a stop request",
    );
    const ir = await cli([
      "pretrain",
      ...inj,
      "--out",
      "is.gguf",
      "--resume",
      "is.gguf",
      "--start-step",
      "4",
    ]);
    check(
      "stopped after step 4, the resume trains steps 5 to 7",
      is.code === 2 && ir.code === 0 &&
        JSON.stringify(stepLines(ir).map((x) => x.step)) === "[5,6,7]",
      `${tail(is)}; ${tail(ir)}`,
    );
    await sameAsUninterrupted("--inject", "is.gguf", "iu.gguf");

    console.log("=== a stop asked for before the first step ===");
    // A checkpoint after step 0 could not be continued: --start-step 0 starts a new
    // schedule. So the request waits one step, and the run stops after step 1.
    const e = await cli(
      ["pretrain", ...run, "--out", "e.gguf"],
      { GGUF_TRAINER_TEST_HOLD_START: "1" },
      "test hold: waiting for a stop request before the first step",
    );
    check(
      "it stops after step 1 and exits 2",
      e.code === 2 && e.out.includes("Stopped on request after step 1. Resume with"),
      `${e.out.split("\n").find((l) => l.startsWith("Stopped")) ?? ""}; ${tail(e)}`,
    );
    const er = await cli([
      "pretrain",
      ...run,
      "--out",
      "e.gguf",
      "--resume",
      "e.gguf",
      "--start-step",
      "1",
    ]);
    check("the resume from step 1: exit 0", er.code === 0, tail(er));
    await sameAsUninterrupted("resumed from step 1", "e.gguf", "u.gguf");

    console.log("=== a checkpoint after the last step holds the whole schedule ===");
    // inspect's "Resume with:" line, and the Step row of the card it writes.
    const resumeLine = (r: Done) =>
      r.out.split("\n").find((_, i, a) => a[i - 1] === "Resume with:");
    const ins6 = await cli(["inspect", "--model", "u-step6.gguf"]);
    const ins7 = await cli(["inspect", "--model", "u-step7.gguf", "--card", "card7.md"]);
    const card = fs.existsSync(path.join(dir, "card7.md"))
      ? fs.readFileSync(path.join(dir, "card7.md"), "utf8")
      : "";
    check(
      "inspect gives u-step6.gguf the flags that continue it",
      ins6.code === 0 && (resumeLine(ins6) ?? "").includes("--steps 8 --start-step 6"),
      resumeLine(ins6) ?? tail(ins6),
    );
    check(
      "and none to u-step7.gguf, whose card reads the run as finished",
      ins7.code === 0 && resumeLine(ins7) !== undefined &&
        !resumeLine(ins7)!.includes("--start-step") &&
        card.includes("| Step | 7 of 8 (finished) |"),
      `${resumeLine(ins7)}; ${card.split("\n").find((l) => l.startsWith("| Step |"))}`,
    );
    // The same weights as the final export, so the same tokens: 8 steps x 1 x 32.
    await cli(["inspect", "--model", "u.gguf", "--card", "card8.md"]);
    const tokensRow = (f: string) =>
      fs.existsSync(path.join(dir, f))
        ? fs.readFileSync(path.join(dir, f), "utf8").split("\n").find((l) =>
          l.startsWith("| Tokens seen |")
        )
        : undefined;
    check(
      "its card counts the tokens of all 8 steps, as the final export's does",
      tokensRow("card7.md") === "| Tokens seen | 256 (steps trained x batch x sequence length) |" &&
        tokensRow("card8.md") === tokensRow("card7.md"),
      `${tokensRow("card7.md")} | ${tokensRow("card8.md")}`,
    );
    const last = await cli([
      "pretrain",
      ...run,
      "--out",
      "last.gguf",
      "--resume",
      "u-step7.gguf",
      "--start-step",
      "7",
    ]);
    check(
      "a resume from it with --start-step 7 exits 1, pointing at --start-step 0, and trains nothing",
      last.code === 1 && last.err.includes("holds all 8 steps of its schedule") &&
        last.err.includes("--start-step 0") && stepLines(last).length === 0,
      tail(last),
    );

    console.log(
      "=== a resumed run logs, scores and checkpoints at the uninterrupted run's steps ===",
    );
    // 250 steps log every 3rd step; checkpoints and scores every 16th. Held at the
    // checkpoint of step 96, the run stops after step 97 and resumes from 98, so
    // cadences counted from the resume's own first step would land on 101, 114, ...
    // where the uninterrupted run printed and saved nothing.
    const long = [
      "pretrain",
      "--data",
      "data.tokens",
      ...shape,
      "--batch",
      "1",
      "--steps",
      "250",
      "--checkpoint-every",
      "16",
      "--keep-checkpoints",
      "--eval-every",
      "16",
    ];
    const lu = await cli([...long, "--out", "lu.gguf"]);
    check("pretrain, 250 steps: exit 0", lu.code === 0, tail(lu));
    const ls = await cli(
      [...long, "--out", "ls.gguf"],
      { GGUF_TRAINER_TEST_HOLD_CKPT: "96" },
      "test hold: waiting for a stop request",
    );
    check(
      "the same run stops after step 97",
      ls.code === 2 && ls.out.includes("Stopped on request after step 97."),
      tail(ls),
    );
    const lr = await cli([
      ...long,
      "--out",
      "ls.gguf",
      "--resume",
      "ls.gguf",
      "--start-step",
      "97",
    ]);
    check("its resume: exit 0", lr.code === 0, tail(lr));
    const luSteps = new Map(stepLines(lu).map((x) => [x.step, x.loss]));
    const lrSteps = stepLines(lr);
    check(
      "it logs its first step, 98, then the uninterrupted run's steps, with the same losses",
      lrSteps[0]?.step === 98 && lrSteps.length > 2 &&
        lrSteps.slice(1).every((x) => luSteps.get(x.step) === x.loss),
      JSON.stringify(lrSteps.slice(0, 4).map((x) => [x.step, x.loss, luSteps.get(x.step)])),
    );
    const scores = (r: Done) =>
      r.out.split("\n").flatMap((l) => {
        const e = parseEvalLine(l);
        return e && !e.baseline ? [`${e.step}:${e.loss}`] : [];
      });
    const luAfter = scores(lu).filter((x) => Number(x.split(":")[0]) > 97);
    check(
      "it scores at the same steps, with the same values",
      luAfter.length > 2 && JSON.stringify(scores(lr)) === JSON.stringify(luAfter),
      `${JSON.stringify(scores(lr))} vs ${JSON.stringify(luAfter)}`,
    );
    const kept = (stem: string) =>
      fs.readdirSync(dir).filter((f) => f.startsWith(`${stem}-step`)).map((f) =>
        Number(/step(\d+)\.gguf$/.exec(f)?.[1])
      ).sort((a, b) => a - b);
    const keptDiff = kept("lu").map((k) => {
      const b = path.join(dir, `ls-step${k}.gguf`);
      return fs.existsSync(b) ? ggufDifference(path.join(dir, `lu-step${k}.gguf`), b) : "missing";
    }).find((d) => d !== null);
    check(
      "and keeps checkpoints at the same steps, byte-identical",
      // ls-step97.gguf is the stop's own checkpoint, which the uninterrupted run has no reason to write.
      kept("lu").length > 8 &&
        JSON.stringify(kept("ls").filter((k) => k !== 97)) === JSON.stringify(kept("lu")) &&
        keptDiff === undefined,
      `${JSON.stringify(kept("ls"))} vs ${JSON.stringify(kept("lu"))}; ${keptDiff ?? ""}`,
    );
    await sameAsUninterrupted("the 250-step run", "ls.gguf", "lu.gguf");

    console.log("=== a finetune stopped and resumed ===");
    // Supervise every token: the mask's content is not the behavior under test.
    const mask = Buffer.alloc(fs.statSync(path.join(dir, "data.tokens")).size);
    for (let i = 0; i < mask.length; i += 2) mask[i] = 1;
    fs.writeFileSync(path.join(dir, "data.mask"), mask);
    fs.writeFileSync(path.join(dir, "data.template.txt"), "assistant\\n");
    const ft = [
      "finetune",
      "--data",
      "data.tokens",
      "--mask",
      "data.mask",
      "--template",
      "data.template.txt",
      ...shape,
      "--batch",
      "1",
      "--steps",
      "6",
      "--checkpoint-every",
      "1",
    ];
    const fu = await cli([...ft, "--resume", "u.gguf", "--start-step", "0", "--out", "fu.gguf"]);
    check("finetune, 6 steps from u.gguf: exit 0", fu.code === 0, tail(fu));
    const fs1 = await cli(
      [...ft, "--resume", "u.gguf", "--start-step", "0", "--out", "fs.gguf"],
      { GGUF_TRAINER_TEST_HOLD_CKPT: "2" },
      "test hold: waiting for a stop request",
    );
    check(
      "the same finetune stops after step 3",
      fs1.code === 2 && fs1.out.includes("Stopped on request after step 3."),
      tail(fs1),
    );
    const fr = await cli([...ft, "--resume", "fs.gguf", "--start-step", "3", "--out", "fs.gguf"]);
    check(
      "its resume reads its own sidecar and trains steps 4 and 5",
      fr.code === 0 && fr.out.includes("Resumed optimizer state from fs.gguf.optstate") &&
        JSON.stringify(stepLines(fr).map((x) => x.step)) === "[4,5]",
      `${JSON.stringify(stepLines(fr).map((x) => x.step))}; ${tail(fr)}`,
    );
    await sameAsUninterrupted("the finetune", "fs.gguf", "fu.gguf");
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0
    ? "\nresume-bit-exact: all checks passed"
    : `\nresume-bit-exact: ${failures} FAILURES`,
);
if (failures > 0) throw new Error(`${failures} resume-bit-exact failures`);
