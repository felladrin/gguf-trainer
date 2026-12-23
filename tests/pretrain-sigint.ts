// A stop request during training saves a checkpoint and exits 2 (agents.md,
// "Contract"), through either channel: SIGINT, or the stop file named by
// GGUF_TRAINER_STOP_FILE, which is how the desktop app's Cancel asks.
//
// Before this was handled, SIGINT killed the run at once, and a kill between
// the GGUF rename and the sidecar rename left step-N weights beside an older
// step's optimizer state, with no `[ckpt @ N]` line to say so. Then Windows CI
// showed that SIGINT cannot be sent there at all: a kill with SIGINT terminates
// the child (code null, signal SIGINT), so the stop file exists.
//
// Each channel trains a tiny model in a child process and checks: one request
// finishes the step, prints the checkpoint line and exits 2; the GGUF and the
// sidecar it leaves both load, and the sidecar holds the optimizer state of
// step N, as a scheduled checkpoint's does; `--resume` from that pair reads
// the sidecar and stops the same way; a LoRA run stops the same way without a
// sidecar; a second request exits at once; and a stop that lands on the last
// step finishes the run as usual and exits 0, since there is nothing left to
// resume. The SIGINT channel is skipped on Windows; the stop file runs on every
// OS. A stop file that already exists when a run starts is refused.
//
// The run's `<out>.lock` (issue #134) rides along: a second run on the same
// --out is refused while the first trains, the lock is gone after exit 2, the
// immediate exit and exit 0, and a lock left by a dead pid is taken over.
//
// Without an adapter it prints SKIP; GGUF_TRAINER_REQUIRE_GPU=1 makes that a FAIL.
//
// Run:  bun tests/pretrain-sigint.ts
import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { readGGUFFileHeader } from "../src/gguf/gguf.ts";
import { readOptStateFile } from "../src/backend/muon-gpu.ts";
import { readRunRecord } from "../src/train/run-record.ts";
import { isStopLine, parseCkptLine, parseEvalLine, parseStepLine } from "../src/train/progress.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-sigint-"));

interface Run {
  lines: string[];
  stderr: string;
  /** Resolves on the first stdout line that `pred` accepts. */
  waitFor(pred: (line: string) => boolean, what: string): Promise<string>;
  signal(sig: NodeJS.Signals): void;
  /** Write `text` to this run's stop file (GGUF_TRAINER_STOP_FILE). */
  request(text: string): void;
  /** `timedOut`: the watchdog killed it after CHILD_TIMEOUT_MS. */
  done: Promise<{ code: number | null; signal: string | null; timedOut: boolean }>;
}

/**
 * Every child is killed after this. Longer than pretrain's 60 s test hold, so a
 * run stuck in the hold ends with the hold's own error, not this kill; either
 * way the test fails in minutes instead of hanging CI.
 */
const CHILD_TIMEOUT_MS = 90_000;

let runs = 0;

/** Every run gets a stop file path of its own, as every app job does. */
function cli(args: string[], env: Record<string, string> = {}): Run {
  const stopFile = path.join(dir, `stop-${++runs}`);
  const child = spawn(process.execPath, ["--no-install", path.join(root, "cli.ts"), ...args], {
    cwd: dir,
    env: { ...process.env, GGUF_TRAINER_STOP_FILE: stopFile, ...env },
  });
  const lines: string[] = [];
  let partial = "";
  const waiters: { pred: (l: string) => boolean; resolve: (l: string) => void }[] = [];
  let timedOut = false;
  const watchdog = setTimeout(() => {
    timedOut = true;
    child.kill("SIGKILL");
  }, CHILD_TIMEOUT_MS);
  child.stdout.on("data", (c) => {
    const parts = (partial + c).split("\n");
    partial = parts.pop()!;
    for (const l of parts) {
      lines.push(l);
      for (const w of waiters.filter((x) => x.pred(l))) {
        waiters.splice(waiters.indexOf(w), 1);
        w.resolve(l);
      }
    }
  });
  const run: Run = {
    lines,
    stderr: "",
    waitFor: (pred, what) => {
      const hit = lines.find(pred);
      if (hit !== undefined) return Promise.resolve(hit);
      return new Promise((resolve, reject) => {
        waiters.push({ pred, resolve });
        run.done.then(() =>
          reject(
            new Error(
              `exited before ${what}. stdout: ${lines.slice(-4).join(" | ")}` +
                ` stderr: ${run.stderr.trim().split("\n").slice(-3).join(" | ")}`,
            ),
          )
        );
      });
    },
    signal: (sig) => child.kill(sig),
    request: (text) => fs.writeFileSync(stopFile, text),
    done: new Promise((resolve) =>
      child.on("close", (code, signal) => {
        clearTimeout(watchdog);
        if (partial) lines.push(partial);
        resolve({ code, signal, timedOut });
      })
    ),
  };
  child.stderr.on("data", (c) => (run.stderr += c));
  return run;
}

function check(ok: boolean, what: string, detail = ""): void {
  if (!ok) throw new Error(`${what}${detail ? `: ${detail}` : ""}`);
  console.log(`  ok  ${what}${detail ? `  ${detail}` : ""}`);
}

const isStep = (l: string) => parseStepLine(l) !== null;
// Small enough to start in seconds, long enough that it is still training when
// the signal lands: 3000 steps at ~50 steps/s is a minute.
const SHAPE = ["--hidden", "64", "--layers", "2", "--head-dim", "16", "--seq-len", "64"];
const RUN = [...SHAPE, "--batch", "2", "--steps", "3000"];

interface Channel {
  name: string;
  /** Prefixes this channel's output files, so the channels never share one. */
  tag: string;
  first(r: Run): void;
  second(r: Run): void;
  /** What the exit-at-once path prints for this channel. */
  again: RegExp;
}

const SIGNAL: Channel = {
  name: "SIGINT",
  tag: "sig-",
  first: (r) => r.signal("SIGINT"),
  second: (r) => r.signal("SIGINT"),
  again: /interrupted again/,
};
const STOP_FILE: Channel = {
  name: "the stop file",
  tag: "file-",
  first: (r) => r.request("stop"),
  second: (r) => r.request("now"),
  again: /says now/,
};

/** Wait for a run's first step line; with no GPU adapter, SKIP the whole file (or FAIL). */
async function firstStep(r: Run) {
  try {
    await r.waitFor(isStep, "the first step line");
  } catch (e) {
    if (/no GPU adapter found/.test(r.stderr)) {
      if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
        throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
      }
      console.log("  SKIP pretrain stop checks: no GPU adapter found");
      process.exit(0);
    }
    throw e;
  }
}

async function stopCases(ch: Channel) {
  console.log(`${ch.name}, once: finish the step, write the checkpoint, exit 2`);
  const a = cli(["pretrain", "--data", "data.tokens", "--out", `${ch.tag}a.gguf`, ...RUN]);
  await firstStep(a);
  const lockA = path.join(dir, `${ch.tag}a.gguf.lock`);
  check(fs.existsSync(lockA), "the run holds <out>.lock");
  // A second run on the same --out while the first trains: refused, and the
  // first goes on training.
  const twin = cli(["pretrain", "--data", "data.tokens", "--out", `${ch.tag}a.gguf`, ...RUN]);
  const rt = await twin.done;
  check(
    rt.code === 1 &&
      /another run \(pid \d+, started [\d-]+ [\d:]+\) is writing/.test(twin.stderr) &&
      !twin.lines.some(isStep),
    "a second run on the same --out exits 1 without training",
    `code ${rt.code}; ${twin.stderr.trim()}`,
  );
  const stepsBefore = a.lines.filter(isStep).length;
  await a.waitFor(
    (l) => isStep(l) && a.lines.filter(isStep).length > stepsBefore,
    "a step after the refused run",
  );
  check(
    a.lines.filter(isStep).length > stepsBefore,
    "the first run keeps training",
    `${a.lines.filter(isStep).length} step lines`,
  );
  ch.first(a);
  const ra = await a.done;
  check(ra.code === 2, "exits 2 after one request", `code ${ra.code}, signal ${ra.signal}`);
  check(!fs.existsSync(lockA), "the lock is gone after exit 2");
  check(/stopped on request/.test(a.stderr), "stderr says it stopped on request", a.stderr.trim());
  const ckpts = a.lines.map(parseCkptLine).filter((c) => c !== null);
  const last = ckpts.at(-1);
  check(last !== undefined, "prints a [ckpt @ N] line", `${ckpts.length} checkpoint line(s)`);
  const n = last!.step;
  check(n < 2999, "it stopped early", `checkpoint at step ${n} of 3000`);
  const g = await readGGUFFileHeader(path.join(dir, `${ch.tag}a.gguf`));
  const rec = readRunRecord(g);
  check(g.tensors.length > 0, "the GGUF loads", `${g.tensors.length} tensors`);
  check(
    rec.kind === "record" && rec.record.mode === "pretrain" && rec.record.step === n &&
      rec.record.steps === 3000 && rec.record.batch === 2 && rec.record.seqLen === 64 &&
      rec.record.loraRank === 0 && rec.record.data === "data.tokens" &&
      rec.record.dataBytes > 0 && rec.record.tokenizer.length === 64 &&
      Math.fround(rec.record.lr) === Math.fround(0.01) &&
      Math.fround(rec.record.auxLr) === Math.fround(3e-3),
    "the checkpoint records this run and its step",
    rec.kind === "record" ? `step ${rec.record.step}/${rec.record.steps}` : rec.kind,
  );
  const opt = await readOptStateFile(path.join(dir, `${ch.tag}a.gguf.optstate`));
  check(opt.muonMomentum.length + opt.adamM.length > 0, "the sidecar loads", `adam t ${opt.adamT}`);
  // The pair's step, read from the sidecar. AdamW's t grows by one per loop
  // step (recordStep), and onCheckpoint(step) runs after that step with its
  // 0-based index, so in a fresh run every [ckpt @ n], scheduled or not, holds
  // t = n + 1. Momentum from any other step would carry another t.
  check(
    opt.adamT === n + 1,
    "the sidecar is the optimizer state of step N",
    `t ${opt.adamT}, N ${n}`,
  );
  check(opt.step === n, "and records step N, as the GGUF does", `step ${opt.step}, N ${n}`);
  check(!fs.existsSync(path.join(dir, `${ch.tag}a.gguf.tmp`)), "no temp file is left behind");
  check(
    !a.lines.some((l) => parseEvalLine(l) !== null),
    "a run without --resume scores no baseline",
  );

  // What eval-loss says about the file b resumes from, before b overwrites it.
  const ev = cli([
    "eval-loss",
    "--model",
    `${ch.tag}a.gguf`,
    "--data",
    "data.tokens",
    "--seq-len",
    "64",
  ]);
  const rev = await ev.done;
  const evLine = ev.lines.find((l) => l.startsWith("val loss "));
  check(
    rev.code === 0 && evLine !== undefined,
    "eval-loss scores the checkpoint",
    evLine ?? ev.stderr,
  );

  console.log("--resume from that pair reads the sidecar and stops the same way");
  const b = cli([
    "pretrain",
    "--data",
    "data.tokens",
    "--out",
    `${ch.tag}a.gguf`,
    ...RUN,
    "--resume",
    `${ch.tag}a.gguf`,
    "--start-step",
    String(n),
  ]);
  await b.waitFor(isStep, "the first resumed step line");
  ch.first(b);
  const rb = await b.done;
  // Issue #146: a resumed run scores the file it resumes from before step 1,
  // through eval-loss's windows, so the number is eval-loss's own.
  const baseAt = b.lines.findIndex((l) => parseEvalLine(l) !== null);
  const base = baseAt >= 0 ? parseEvalLine(b.lines[baseAt]) : null;
  check(
    base !== null && base.baseline && base.step === n && base.windows === 64 &&
      base.seqLen === 64 && base.seed === 1234 && base.holdout === 0.01 &&
      base.file === `${ch.tag}a.gguf` && base.data.endsWith("data.tokens"),
    "the resumed run prints its baseline at the resume step",
    baseAt >= 0 ? b.lines[baseAt] : "no [eval @ N] line",
  );
  check(baseAt >= 0 && baseAt < b.lines.findIndex(isStep), "before the first training step");
  check(
    base !== null && evLine !== undefined &&
      evLine.startsWith(`val loss ${base.loss.toFixed(4)} `),
    "and it is the score eval-loss gives the same file",
    `${base?.loss} vs ${evLine}`,
  );
  // The region eval-loss reports for these windows: the tail of data.tokens
  // (2-byte ids) from floor(length * 0.99).
  const len = fs.statSync(path.join(dir, "data.tokens")).size / 2;
  check(
    base !== null && base.regionTokens === len - Math.floor(len * 0.99),
    "with the region eval-loss scores",
    `${base?.regionTokens} vs ${len - Math.floor(len * 0.99)}`,
  );
  check(b.lines.some((l) => l.startsWith("Resumed optimizer state")), "the sidecar was read");
  check(rb.code === 2, "the resumed run stops the same way", `code ${rb.code}`);
  const afterB = readRunRecord(await readGGUFFileHeader(path.join(dir, `${ch.tag}a.gguf`)));
  const resumeStep = afterB.kind === "record" ? afterB.record.step : n;

  console.log("a LoRA run stops the same way, without a sidecar");
  const c = cli([
    "pretrain",
    "--data",
    "data.tokens",
    "--out",
    `${ch.tag}lora.gguf`,
    ...RUN,
    "--resume",
    `${ch.tag}a.gguf`,
    "--start-step",
    String(resumeStep),
    "--lora-rank",
    "4",
  ]);
  const firstLora = parseStepLine(await c.waitFor(isStep, "the first LoRA step line"));
  ch.first(c);
  const rc = await c.done;
  // No sidecar, so a cold optimizer, but the windows and the schedule still go on
  // from the step after the one the checkpoint holds, as the step line shows.
  check(
    firstLora?.step === resumeStep + 1,
    "its first step is the one after the checkpoint's",
    `step ${firstLora?.step}, checkpoint ${resumeStep}`,
  );
  const lc = c.lines.map(parseCkptLine).filter((x) => x !== null).at(-1);
  check(rc.code === 2, "exits 2", `code ${rc.code}`);
  check(lc !== undefined && lc.optstateMB === null, "prints a checkpoint line with no sidecar");
  check(fs.existsSync(path.join(dir, `${ch.tag}lora.gguf`)), "the GGUF is written");
  check(!fs.existsSync(path.join(dir, `${ch.tag}lora.gguf.optstate`)), "no sidecar is written");

  console.log(`${ch.name}, twice: the second request exits at once`);
  // Deterministic, not timed: the second request goes only after the child has
  // printed that it handled the first (two signals sent back to back can merge
  // into one), and the test-only hold keeps the stop from reaching its
  // checkpoint, so the graceful path cannot finish before the second lands.
  const d = cli(["pretrain", "--data", "data.tokens", "--out", `${ch.tag}d.gguf`, ...RUN], {
    GGUF_TRAINER_TEST_HOLD_STOP: "1",
  });
  await d.waitFor(isStep, "the first step line");
  ch.first(d);
  await d.waitFor(isStopLine, "the first request's acknowledgement");
  ch.second(d);
  const rd = await d.done;
  check(!rd.timedOut, "the child ended before the test's timeout");
  check(!/test hold expired/.test(d.stderr), "the test hold did not expire", d.stderr.trim());
  check(rd.code === 2, "exits 2", `code ${rd.code}, signal ${rd.signal}`);
  check(
    ch.again.test(d.stderr),
    "stderr says it exits at once",
    d.stderr.trim().split("\n").at(-1),
  );
  check(!fs.existsSync(path.join(dir, `${ch.tag}d.gguf.lock`)), "the lock is gone after it");

  console.log(`${ch.name} on the last step: the run finishes, sample, final export, exit 0`);
  // Deterministic: the test-only start hold waits for the request before the
  // first step, so the request is in place when the only step, the last one, ends.
  const e = cli(
    [
      "pretrain",
      "--data",
      "data.tokens",
      "--out",
      `${ch.tag}e.gguf`,
      ...SHAPE,
      "--batch",
      "2",
      "--steps",
      "1",
    ],
    { GGUF_TRAINER_TEST_HOLD_START: "1" },
  );
  await e.waitFor((l) => l.startsWith("test hold: waiting for a stop request"), "the start hold");
  ch.first(e);
  const re = await e.done;
  const tail = `stdout: ${e.lines.slice(-3).join(" | ")}; stderr: ${e.stderr.trim()}`;
  check(!re.timedOut, "the child ended before the test's timeout");
  check(!/test hold expired/.test(e.stderr), "the test hold did not expire", e.stderr.trim());
  check(e.lines.some(isStopLine), "the stop was acknowledged");
  check(re.code === 0, "exits 0", `code ${re.code}, signal ${re.signal}; ${tail}`);
  check(
    e.lines.some((l) => /already reached its last step/.test(l)),
    "says the run had already reached its last step",
    e.lines.find((l) => /last step/.test(l)),
  );
  check(e.lines.includes("Sample:"), "prints the sample");
  check(
    e.lines.some((l) => l.startsWith(`Wrote ${ch.tag}e.gguf `)),
    "writes the final export",
    e.lines.find((l) => l.startsWith("Wrote ")),
  );
  check(fs.existsSync(path.join(dir, `${ch.tag}e.gguf`)), "the GGUF is on disk");
  check(!fs.existsSync(path.join(dir, `${ch.tag}e.gguf.lock`)), "the lock is gone after exit 0");
  const endRec = readRunRecord(await readGGUFFileHeader(path.join(dir, `${ch.tag}e.gguf`)));
  check(
    endRec.kind === "record" && endRec.record.step === 1 && endRec.record.steps === 1,
    "the final export records the finished run at steps",
    endRec.kind === "record" ? `${endRec.record.step}/${endRec.record.steps}` : endRec.kind,
  );

  // A request that arrives during a scheduled checkpoint, after that step's own
  // stop check, is acted on at the next step's check. When no step is left, or
  // only the last one, the run finishes as usual. Under 30 steps every step
  // checkpoints (ckptEvery = round(steps / 20), at least 1), so a Cancel on the
  // last step of a short app run lands exactly here.
  for (
    const [what, extra, holdAt] of [
      ["at the last step's checkpoint (--steps 2, every step checkpoints)", ["--steps", "2"], 1],
      [
        "at the last step's checkpoint, due by --checkpoint-every",
        ["--steps", "11", "--checkpoint-every", "5"],
        10,
      ],
      ["at the checkpoint just before the last step (--steps 3)", ["--steps", "3"], 1],
    ] as [string, string[], number][]
  ) {
    console.log(`${ch.name} ${what}: the run finishes, exit 0`);
    const out = `${ch.tag}h${holdAt}-${extra[1]}.gguf`;
    const h = cli(
      ["pretrain", "--data", "data.tokens", "--out", out, ...SHAPE, "--batch", "2", ...extra],
      { GGUF_TRAINER_TEST_HOLD_CKPT: String(holdAt) },
    );
    await h.waitFor((l) => l.startsWith("test hold: waiting for a stop request"), "the hold");
    ch.first(h);
    const rh = await h.done;
    const hTail = `stdout: ${h.lines.slice(-2).join(" | ")}; stderr: ${h.stderr.trim()}`;
    check(!/test hold expired/.test(h.stderr), "the test hold did not expire", h.stderr.trim());
    check(rh.code === 0, "exits 0", `code ${rh.code}, signal ${rh.signal}; ${hTail}`);
    check(
      h.lines.some((l) => /already reached its last step/.test(l)) &&
        h.lines.some((l) => l.startsWith(`Wrote ${out} `)),
      "says so, and writes the final export",
    );
  }
}

try {
  const words = "the cat sat on the mat and the dog ran to the red ball in the park ".repeat(4000);
  fs.writeFileSync(path.join(dir, "corpus.txt"), words);
  // Tokenize through the current contract: a tokenizer must be supplied.
  // (This is a stop-path test, not a tokenizer test; the tokenizer itself is covered elsewhere.)
  const baseTok = new BPETokenizer();
  baseTok.train(words, 300);
  fs.writeFileSync(path.join(dir, "base.tokenizer.json"), JSON.stringify(baseTok.export()));
  const tok = cli([
    "tokenize",
    "--text",
    "corpus.txt",
    "--out",
    "data",
    "--tokenizer",
    "base.tokenizer.json",
  ]);
  const t = await tok.done;
  if (t.code !== 0) throw new Error(`tokenize exited ${t.code}: ${tok.stderr}`);

  if (process.platform === "win32") {
    console.log(
      "  SKIP the SIGINT channel: Windows has no signals between processes, and a kill with " +
        "SIGINT terminates the child, so there is no SIGINT to handle. The stop file below is " +
        "the channel there, as it is for the desktop app everywhere.",
    );
  } else await stopCases(SIGNAL);
  await stopCases(STOP_FILE);

  console.log("an interrupted finetune resumes with its own optimizer sidecar");
  {
    // finetune reads the mask as the same token width as the corpus. Supervise
    // every token for this stop/resume check; the mask's content is not the
    // behavior under test.
    const mask = Buffer.alloc(fs.statSync(path.join(dir, "data.tokens")).size);
    for (let i = 0; i < mask.length; i += 2) mask[i] = 1;
    fs.writeFileSync(path.join(dir, "data.mask"), mask);
    fs.writeFileSync(path.join(dir, "data.template.txt"), "assistant\\n");
    const base = `${STOP_FILE.tag}e.gguf`;
    const out = `${STOP_FILE.tag}ft.gguf`;
    const common = [
      "finetune",
      "--data",
      "data.tokens",
      "--mask",
      "data.mask",
      "--template",
      "data.template.txt",
      "--out",
      out,
      ...RUN,
    ];
    const first = cli([...common, "--resume", base, "--start-step", "0"]);
    await firstStep(first);
    STOP_FILE.first(first);
    const rfirst = await first.done;
    check(
      rfirst.code === 2,
      "the first finetune stops after its checkpoint",
      `code ${rfirst.code}`,
    );
    const ckpt = first.lines.map(parseCkptLine).filter((c) => c !== null).at(-1);
    check(ckpt !== undefined, "the finetune writes a checkpoint");
    const n = ckpt!.step;
    const rec = readRunRecord(await readGGUFFileHeader(path.join(dir, out)));
    check(
      rec.kind === "record" && rec.record.mode === "finetune" && rec.record.step === n &&
        rec.record.steps === 3000,
      "the finetune checkpoint records a finetune run at its global step",
      rec.kind === "record"
        ? `${rec.record.mode} ${rec.record.step}/${rec.record.steps}`
        : rec.kind,
    );
    const again = cli([...common, "--resume", out, "--start-step", String(n)]);
    await firstStep(again);
    check(
      again.lines.some((l) => l.startsWith("Resumed optimizer state")),
      "the continuation reads the finetune's own sidecar by default",
      again.lines.find((l) => l.includes("optimizer state")) ?? again.stderr.trim(),
    );
    STOP_FILE.first(again);
    const rag = await again.done;
    check(rag.code === 2, "the resumed finetune stops the same way", `code ${rag.code}`);
  }

  console.log("a base whose held-out tail is too short is not scored, and the run trains");
  {
    // 3000 tokens: the last 1% is 30 tokens, short of one 65-token window.
    const bytes = fs.readFileSync(path.join(dir, "data.tokens"));
    fs.writeFileSync(path.join(dir, "small.tokens"), bytes.subarray(0, 6000));
    fs.copyFileSync(path.join(dir, "data.tokenizer.json"), path.join(dir, "small.tokenizer.json"));
    const r = cli([
      "pretrain",
      "--data",
      "small.tokens",
      "--out",
      "small.gguf",
      ...SHAPE,
      "--batch",
      "2",
      "--steps",
      "1",
      "--resume",
      `${STOP_FILE.tag}e.gguf`,
    ]);
    const rr = await r.done;
    check(
      r.lines.some((l) => l.startsWith("Baseline: cannot score") && l.includes("too small")),
      "says the base could not be scored",
      r.lines.find((l) => l.startsWith("Baseline")) ?? r.stderr.trim(),
    );
    check(
      rr.code === 0 && r.lines.some(isStep),
      "and trains anyway",
      `code ${rr.code}; ${r.stderr.trim()}`,
    );
  }

  console.log("a lock left by a dead pid is taken over, and the run trains");
  {
    const gone = Bun.spawnSync([process.execPath, "-e", ""]).pid;
    const lock = path.join(dir, "stale.gguf.lock");
    fs.writeFileSync(
      lock,
      JSON.stringify({ pid: gone, host: os.hostname(), startedAt: Date.now(), command: "x" }),
    );
    const r = cli([
      "pretrain",
      "--data",
      "data.tokens",
      "--out",
      "stale.gguf",
      ...SHAPE,
      "--batch",
      "2",
      "--steps",
      "2",
    ]);
    const rr = await r.done;
    check(
      r.lines.filter((l) => l.startsWith("Run lock: took over")).length === 1 &&
        r.lines.some((l) => l.includes(`pid ${gone}, which is not running`)),
      "one line says the stale lock was taken over",
      r.lines.find((l) => l.startsWith("Run lock")) ?? r.stderr.trim(),
    );
    check(
      rr.code === 0 && r.lines.some(isStep),
      "and the run trains to the end",
      `code ${rr.code}`,
    );
    check(!fs.existsSync(lock), "and its own lock is gone after");
  }

  console.log("a pair from different steps is refused; --cold-optimizer trains on it");
  {
    const src = `${STOP_FILE.tag}a.gguf`;
    const rec = readRunRecord(await readGGUFFileHeader(path.join(dir, src)));
    check(rec.kind === "record", "the stopped run's checkpoint has a record");
    const step = rec.kind === "record" ? rec.record.step : -1;
    const pair = "mismatched.gguf";
    fs.copyFileSync(path.join(dir, src), path.join(dir, pair));
    // OPT2 keeps the step after magic and adamT. Another step there is what a
    // hard kill between the two renames, or a hand-moved sidecar, leaves.
    const sidecar = fs.readFileSync(path.join(dir, `${src}.optstate`));
    sidecar.writeUInt32LE(step + 10, 8);
    fs.writeFileSync(path.join(dir, `${pair}.optstate`), sidecar);
    const args = [
      "pretrain",
      "--data",
      "data.tokens",
      "--out",
      "mismatched-out.gguf",
      ...RUN,
      "--resume",
      pair,
      "--start-step",
      String(step),
    ];
    const warm = cli(args);
    const rw = await warm.done;
    check(
      rw.code === 1 &&
        warm.stderr.includes(`is from step ${step + 10} and ${pair} is from step ${step}`) &&
        !warm.lines.some((l) => l.startsWith("Device:")),
      "a warm resume from that pair exits 1 before the adapter",
      `code ${rw.code}; ${warm.stderr.trim()}`,
    );
    const cold = cli([...args, "--cold-optimizer"]);
    await firstStep(cold);
    check(
      cold.lines.some((l) => l.startsWith("--cold-optimizer: ignoring any optimizer state")),
      "--cold-optimizer trains from it, with the line it always printed",
    );
    STOP_FILE.first(cold);
    const rcold = await cold.done;
    check(rcold.code === 2, "and stops the same way", `code ${rcold.code}`);
  }

  // A stop file already there at start: a leftover when it is older than the
  // run, and a stop that came early (a Cancel right after the app started the
  // job) when it is newer. Its time is set rather than raced, so both are
  // deterministic: a minute before the run, and a minute after it started.
  const minute = 60;
  for (
    const [what, offset, code, said] of [
      ["older than the run is a leftover, refused", -minute, 1, /older than this run/],
      ["newer than the run is an early stop", minute, 2, /before training started/],
    ] as [string, number, number, RegExp][]
  ) {
    console.log(`a stop file at start that is ${what}`);
    const at = path.join(dir, `stop-at-start${offset}`);
    fs.writeFileSync(at, "stop");
    const t = Date.now() / 1000 + offset;
    fs.utimesSync(at, t, t);
    const out = `f${offset}.gguf`;
    const f = cli(["pretrain", "--data", "data.tokens", "--out", out, ...RUN], {
      GGUF_TRAINER_STOP_FILE: at,
    });
    const rf = await f.done;
    check(rf.code === code, `exits ${code}`, `code ${rf.code}; ${f.stderr.trim()}`);
    check(said.test(f.stderr), "and says why", f.stderr.trim().split("\n").at(-1));
    check(!f.lines.some(isStep) && !fs.existsSync(path.join(dir, out)), "no step ran, no file");
  }
  console.log("=== pretrain stop checks passed ===");
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}
