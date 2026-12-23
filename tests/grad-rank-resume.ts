// A --grad-rank run stops on request and resumes, and the optimizer sidecar
// pair gate (#133) does not refuse it: grad-rank loads no sidecar, so a
// sidecar beside the resumed file, even one from another step, is not its own.
//
// Trains tiny models on the GPU; SKIPs without an adapter unless
// GGUF_TRAINER_REQUIRE_GPU=1.
// Run: bun --no-install tests/grad-rank-resume.ts

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gpuRuntimeLoadError } from "../src/cli/gpu.ts";
import { initWebGPU } from "../src/backend/webgpu.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { parseStepLine, STOP_FILE_ENV } from "../src/train/progress.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-grad-rank-resume-"));
const cli = (...args: string[]) => {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args], {
    cwd: dir,
  });
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
};
const last = (s: string) => s.trim().split("\n").at(-1) ?? "";

/** A run that is asked to stop through its stop file right after its first step line. */
function stopAfterFirstStep(
  args: string[],
): Promise<{ code: number | null; out: string; err: string }> {
  const stopFile = path.join(dir, `stop-${Math.random().toString(36).slice(2)}`);
  const child = spawn(process.execPath, ["--no-install", path.join(root, "cli.ts"), ...args], {
    cwd: dir,
    env: { ...process.env, [STOP_FILE_ENV]: stopFile },
  });
  let out = "", err = "", asked = false;
  const watchdog = setTimeout(() => child.kill("SIGKILL"), 90_000);
  child.stdout.on("data", (c) => {
    out += c;
    if (!asked && out.split("\n").some((l) => parseStepLine(l) !== null)) {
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

try {
  const loadError = gpuRuntimeLoadError();
  const gpu = loadError ? null : await initWebGPU();
  if (!gpu) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      check("a GPU adapter exists", false, String(loadError ?? "no adapter"));
    } else {
      console.log("  SKIP grad-rank resume checks: no GPU adapter found");
    }
  } else {
    const words = "the a fox dog runs sleeps over under near big small red blue cat sees bird tree"
      .split(" ");
    const rng = mulberry32(5);
    fs.writeFileSync(
      path.join(dir, "corpus.txt"),
      Array.from(
        { length: 3000 },
        (_, i) =>
          words[Math.floor(rng() * words.length)] + (i % 40 === 39 ? ".\n<|endoftext|>\n" : " "),
      ).join(""),
    );
    const shape = [
      "--arch",
      "qwen3",
      "--hidden",
      "64",
      "--layers",
      "1",
      "--seq-len",
      "32",
      "--batch",
      "1",
    ];

    console.log("=== a base whose sidecar is from another step ===");
    const other = cli(
      "pretrain",
      "--data",
      "corpus.txt",
      "--out",
      "other.gguf",
      "--steps",
      "2",
      ...shape,
    );
    const base = cli(
      "pretrain",
      "--data",
      "corpus.txt",
      "--out",
      "base.gguf",
      "--steps",
      "4",
      ...shape,
    );
    check(
      "two full pretrains: exit 0",
      other.code === 0 && base.code === 0,
      last(other.err) + last(base.err),
    );
    fs.copyFileSync(path.join(dir, "other.gguf.optstate"), path.join(dir, "base.gguf.optstate"));
    // Continued pretraining from the base, a new run (--start-step 0) that keeps
    // the optimizer warm, so it would load the sidecar beside the base.
    const ft = [
      "pretrain",
      "--resume",
      "base.gguf",
      "--start-step",
      "0",
      "--data",
      "corpus.tokens",
      ...shape,
    ];
    const full = cli(...ft, "--out", "full.gguf", "--steps", "3");
    check(
      "a full continued pretrain of that pair is refused (the #133 gate works here)",
      full.code === 1 && /step/.test(last(full.err)),
      `exit ${full.code}: ${last(full.err)}`,
    );
    const g = cli(...ft, "--out", "g.gguf", "--steps", "3", "--grad-rank", "4", "--json");
    check(
      "a --grad-rank one of the same pair is not: it loads no sidecar",
      g.code === 0 && g.err.includes("--grad-rank: ignoring any optimizer state"),
      `exit ${g.code}: ${last(g.err)}`,
    );
    const result = g.code === 0 ? JSON.parse(last(g.out)) : null;
    check(
      "its --json result has no sidecar size, as for LoRA",
      result?.type === "result" && result.optstateBytes === null &&
        !fs.existsSync(path.join(dir, "g.gguf.optstate")),
      last(g.out),
    );

    console.log("=== stop on request, then resume ===");
    const steps = ["--steps", "3000", "--grad-rank", "4"];
    const a = await stopAfterFirstStep([...ft, "--out", "s.gguf", ...steps]);
    const savedAt = Number(/Stopped on request after step (\d+)/.exec(a.out)?.[1]);
    check(
      "the stop saves a checkpoint and exits 2",
      a.code === 2 && Number.isInteger(savedAt) && fs.existsSync(path.join(dir, "s.gguf")),
      `exit ${a.code}: ${last(a.err)}`,
    );
    check(
      "and leaves no sidecar",
      a.code === 2 && !fs.existsSync(path.join(dir, "s.gguf.optstate")),
    );
    const b = await stopAfterFirstStep([
      "pretrain",
      "--resume",
      "s.gguf",
      "--data",
      "corpus.tokens",
      ...shape,
      "--out",
      "s.gguf",
      "--start-step",
      String(savedAt),
      ...steps,
    ]);
    const firstResumed = b.out.split("\n").map(parseStepLine).find((s) => s !== null)?.step;
    check(
      // --start-step N, as the stop message says, names the checkpoint written after
      // step N, so the counter, the windows and the schedule go on from step N + 1.
      "the resume continues after the saved step, cold, and stops on request again",
      b.code === 2 && firstResumed === savedAt + 1 &&
        b.out.includes("--grad-rank: ignoring any optimizer state"),
      `exit ${b.code}, saved ${savedAt}, first resumed step ${firstResumed}: ${last(b.err)}`,
    );

    console.log("=== a resume at a refit step draws that refit's projection ===");
    // The diagnostic a refit prints depends only on the weights, the step's first window and
    // the refit's seeded projection, so a resume whose first step is a refit step prints what
    // the uninterrupted run printed there. Refits every 4 steps; the resume is from the kept
    // checkpoint of step 3 (grad-rank writes no sidecar, so the copy is a whole checkpoint).
    const refit = ["--steps", "8", "--grad-rank", "4", "--grad-refit-every", "4"];
    const gu = cli(
      ...ft,
      "--out",
      "gu.gguf",
      ...refit,
      "--checkpoint-every",
      "1",
      "--keep-checkpoints",
    );
    const gr = cli(
      "pretrain",
      "--resume",
      "gu-step3.gguf",
      "--start-step",
      "3",
      "--data",
      "corpus.tokens",
      ...shape,
      "--out",
      "gr.gguf",
      ...refit,
    );
    const diag = (out: string) => out.split("\n").filter((l) => l.startsWith("Grad rank diag:"));
    const du = diag(gu.out);
    const dr = diag(gr.out);
    check(
      "its first refit, at step 4, prints the uninterrupted run's diagnostic of step 4",
      gu.code === 0 && gr.code === 0 && dr.length > 0 && du.length === 2 * dr.length &&
        JSON.stringify(du.slice(dr.length)) === JSON.stringify(dr),
      `exit ${gu.code}/${gr.code}, ${du.length}/${dr.length} lines: ${dr[0] ?? last(gr.err)} | ${
        du[dr.length] ?? last(gu.err)
      }`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0
    ? "\ngrad-rank-resume: all checks passed"
    : `\ngrad-rank-resume: ${failures} FAILURES`,
);
if (failures > 0) throw new Error(`${failures} grad-rank-resume failures`);
