// SIGINT during training saves a checkpoint and exits 2 (agents.md, "Contract").
//
// The desktop app's Cancel sends SIGINT. Before this was handled, SIGINT killed
// the run at once, and a kill between the GGUF rename and the sidecar rename
// left step-N weights beside an older step's optimizer state, with no
// `[ckpt @ N]` line to say so. This trains a tiny model in a child process and
// checks: one SIGINT finishes the step, prints the checkpoint line and exits 2;
// the GGUF and the sidecar it leaves both load, and the sidecar holds the
// optimizer state of step N, as a scheduled checkpoint's does; `--resume` from
// that pair reads the sidecar and stops the same way; a LoRA run stops the
// same way without a sidecar; a second SIGINT exits at once; and a stop that
// lands on the last step finishes the run as usual and exits 0, since there is
// nothing left to resume.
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
import { isStopLine, parseCkptLine, parseStepLine } from "../src/train/progress.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-sigint-"));

interface Run {
  lines: string[];
  stderr: string;
  /** Resolves on the first stdout line that `pred` accepts. */
  waitFor(pred: (line: string) => boolean, what: string): Promise<string>;
  signal(sig: NodeJS.Signals): void;
  /** `timedOut`: the watchdog killed it after CHILD_TIMEOUT_MS. */
  done: Promise<{ code: number | null; signal: string | null; timedOut: boolean }>;
}

/**
 * Every child is killed after this. Longer than pretrain's 60 s test hold, so a
 * run stuck in the hold ends with the hold's own error, not this kill; either
 * way the test fails in minutes instead of hanging CI.
 */
const CHILD_TIMEOUT_MS = 90_000;

function cli(args: string[], env: Record<string, string> = {}): Run {
  const child = spawn(process.execPath, ["--no-install", path.join(root, "cli.ts"), ...args], {
    cwd: dir,
    env: { ...process.env, ...env },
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

try {
  const words = "the cat sat on the mat and the dog ran to the red ball in the park ".repeat(4000);
  fs.writeFileSync(path.join(dir, "corpus.txt"), words);
  const tok = cli(["tokenize", "--text", "corpus.txt", "--out", "data", "--vocab", "300"]);
  const t = await tok.done;
  if (t.code !== 0) throw new Error(`tokenize exited ${t.code}: ${tok.stderr}`);

  console.log("one SIGINT: finish the step, write the checkpoint, exit 2");
  const a = cli(["pretrain", "--data", "data.tokens", "--out", "a.gguf", ...RUN]);
  try {
    await a.waitFor(isStep, "the first step line");
  } catch (e) {
    if (/no GPU adapter found/.test(a.stderr)) {
      if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
        throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
      }
      console.log("  SKIP pretrain SIGINT checks: no GPU adapter found");
      process.exit(0);
    }
    throw e;
  }
  a.signal("SIGINT");
  const ra = await a.done;
  check(ra.code === 2, "exits 2 after one SIGINT", `code ${ra.code}, signal ${ra.signal}`);
  check(/stopped on request/.test(a.stderr), "stderr says it stopped on request", a.stderr.trim());
  const ckpts = a.lines.map(parseCkptLine).filter((c) => c !== null);
  const last = ckpts.at(-1);
  check(last !== undefined, "prints a [ckpt @ N] line", `${ckpts.length} checkpoint line(s)`);
  const n = last!.step;
  check(n < 2999, "it stopped early", `checkpoint at step ${n} of 3000`);
  const g = await readGGUFFileHeader(path.join(dir, "a.gguf"));
  const opt = await readOptStateFile(path.join(dir, "a.gguf.optstate"));
  check(g.tensors.length > 0, "the GGUF loads", `${g.tensors.length} tensors`);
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
  check(!fs.existsSync(path.join(dir, "a.gguf.tmp")), "no temp file is left behind");

  console.log("--resume from that pair reads the sidecar and stops the same way");
  const b = cli([
    "pretrain",
    "--data",
    "data.tokens",
    "--out",
    "a.gguf",
    ...RUN,
    "--resume",
    "a.gguf",
    "--start-step",
    String(n),
  ]);
  await b.waitFor(isStep, "the first resumed step line");
  b.signal("SIGINT");
  const rb = await b.done;
  check(b.lines.some((l) => l.startsWith("Resumed optimizer state")), "the sidecar was read");
  check(rb.code === 2, "the resumed run stops the same way", `code ${rb.code}`);

  console.log("a LoRA run stops the same way, without a sidecar");
  const c = cli([
    "pretrain",
    "--data",
    "data.tokens",
    "--out",
    "lora.gguf",
    ...RUN,
    "--resume",
    "a.gguf",
    "--lora-rank",
    "4",
  ]);
  await c.waitFor(isStep, "the first LoRA step line");
  c.signal("SIGINT");
  const rc = await c.done;
  const lc = c.lines.map(parseCkptLine).filter((x) => x !== null).at(-1);
  check(rc.code === 2, "exits 2", `code ${rc.code}`);
  check(lc !== undefined && lc.optstateMB === null, "prints a checkpoint line with no sidecar");
  check(fs.existsSync(path.join(dir, "lora.gguf")), "the GGUF is written");
  check(!fs.existsSync(path.join(dir, "lora.gguf.optstate")), "no sidecar is written");

  console.log("a second SIGINT exits at once");
  // Deterministic, not timed: the second SIGINT goes only after the child has
  // printed that it handled the first (two signals sent back to back can merge
  // into one), and the test-only hold keeps the stop from reaching its
  // checkpoint, so the graceful path cannot finish before the second lands.
  const d = cli(["pretrain", "--data", "data.tokens", "--out", "d.gguf", ...RUN], {
    GGUF_TRAINER_TEST_HOLD_STOP: "1",
  });
  await d.waitFor(isStep, "the first step line");
  d.signal("SIGINT");
  await d.waitFor(isStopLine, "the first SIGINT's acknowledgement");
  d.signal("SIGINT");
  const rd = await d.done;
  check(!rd.timedOut, "the child ended before the test's timeout");
  check(!/test hold expired/.test(d.stderr), "the test hold did not expire", d.stderr.trim());
  check(rd.code === 2, "exits 2", `code ${rd.code}, signal ${rd.signal}`);
  check(/again/.test(d.stderr), "stderr says it exits at once", d.stderr.trim().split("\n").at(-1));

  console.log("a stop on the last step finishes the run: sample, final export, exit 0");
  // Deterministic: the test-only start hold waits for the SIGINT before the
  // first step, so the request is in place when the only step, the last one, ends.
  const e = cli(
    [
      "pretrain",
      "--data",
      "data.tokens",
      "--out",
      "e.gguf",
      ...SHAPE,
      "--batch",
      "2",
      "--steps",
      "1",
    ],
    { GGUF_TRAINER_TEST_HOLD_START: "1" },
  );
  await e.waitFor((l) => l.startsWith("test hold: waiting for SIGINT"), "the start hold");
  e.signal("SIGINT");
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
    e.lines.some((l) => l.startsWith("Wrote e.gguf ")),
    "writes the final export",
    e.lines.find((l) => l.startsWith("Wrote ")),
  );
  check(fs.existsSync(path.join(dir, "e.gguf")), "the GGUF is on disk");
  console.log("=== pretrain SIGINT checks passed ===");
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}
