// GRPO unit checks that do not need a GPU: rewards, rollout response parsing,
// and the small engine interface. The end-to-end GPU cases are added below the
// command implementation.

import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { boxedAnswer, lastNumber, loadReward } from "../src/train/rewards.ts";
import {
  generateRolloutBatch,
  parseCompletionPayload,
  type RolloutEngine,
} from "../src/train/rollout.ts";
import { parseGrpoLine } from "../src/train/progress.ts";
import {
  completionTargets,
  groupStats,
  importanceWeight,
  parityStats,
  promptOrder,
  shuffled,
} from "../src/train/grpo.ts";

let failures = 0;
function check(name: string, condition: boolean, detail = "") {
  if (!condition) failures++;
  console.log(`  ${condition ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

async function rejects(fn: () => unknown, text: string): Promise<boolean> {
  try {
    await fn();
    return false;
  } catch (e) {
    return (e as Error).message.includes(text);
  }
}

check("last number handles arithmetic", lastNumber("2 + 2 = 4") === "4");
check("last number handles commas", lastNumber("total 1,234") === "1,234");
check("boxed answer balances braces", boxedAnswer("x \\boxed{frac{1}{2}} y") === "frac{1}{2}");

const row = { prompt: "2 + 2 =", answer: "4" };
const last = await loadReward("last-number");
check("last-number reward", await last(row.prompt, "The answer is 4", row) === 1);
check(
  "last-number reward rejects another number",
  await last(row.prompt, "The answer is 5", row) === 0,
);
const boxed = await loadReward("boxed");
check("boxed reward", await boxed(row.prompt, "\\boxed{4}", row) === 1);
const exact = await loadReward("exact");
check("exact reward trims outer whitespace", await exact(row.prompt, " 4\n", row) === 1);
const substring = await loadReward("substring");
check("substring reward", await substring(row.prompt, "the answer is 4 please", row) === 1);

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-grpo-"));
try {
  const rewardPath = path.join(dir, "custom-reward.ts");
  fs.writeFileSync(
    rewardPath,
    "export function score(_prompt: string, completion: string) {\n" +
      '  return completion.includes("4") ? 0.5 : Number.NaN;\n' +
      "}\n",
  );
  const custom = await loadReward(`${rewardPath}:score`);
  check("dynamic reward loads from an absolute path", await custom(row.prompt, "4", row) === 0.5);
  check(
    "dynamic reward rejects a non-finite result and names the row",
    await rejects(() => custom(row.prompt, "5", row), "finite number"),
  );
  check(
    "a missing custom export is an error",
    await rejects(() => loadReward(`${rewardPath}:missing`), "not a function"),
  );
  check(
    "a malformed reward specification is an error",
    await rejects(() => loadReward("not-a-reward"), "expected a built-in name"),
  );
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

const payload = {
  tokens_predicted: 2,
  stop_type: "eos",
  completion_probabilities: [
    { id: 97, logprob: -0.5 },
    { id: 256, logprob: -1.5 },
  ],
};
const parsed = parseCompletionPayload(payload, 256);
check("completion parser keeps sampled ids", parsed.ids.join(",") === "97,256");
check("completion parser aligns logprobs", parsed.logprobs.join(",") === "-0.5,-1.5");
check("completion parser recognizes EOS", parsed.finished);
check(
  "completion parser rejects missing probabilities",
  await rejects(
    () => parseCompletionPayload({ tokens_predicted: 1 }, 256),
    "no completion_probabilities",
  ),
);
const oldCorrupt = process.env.GGUF_TRAINER_TEST_GRPO_CORRUPT_LOGPROBS;
process.env.GGUF_TRAINER_TEST_GRPO_CORRUPT_LOGPROBS = "1";
try {
  const corrupted = parseCompletionPayload(payload, 256);
  check("test corruption shifts engine logprobs", corrupted.logprobs[0] === 0.25);
} finally {
  if (oldCorrupt === undefined) delete process.env.GGUF_TRAINER_TEST_GRPO_CORRUPT_LOGPROBS;
  else process.env.GGUF_TRAINER_TEST_GRPO_CORRUPT_LOGPROBS = oldCorrupt;
}

const seeds: number[] = [];
const fake: RolloutEngine = {
  async generate(_promptIds, samples, _maxNew, seed) {
    seeds.push(seed);
    return Array.from({ length: samples }, () => ({ ids: [1], logprobs: [-1], finished: false }));
  },
};
const groups = await generateRolloutBatch(fake, [[1], [2]], 2, 3, 10);
check(
  "fallback batch preserves prompt groups",
  groups.length === 2 && groups.every((g) => g.length === 2),
);
check("fallback batch varies seeds by prompt", seeds.join(",") === "10,12");

const stats = groupStats([1, 0, 1, 0]);
check(
  "Dr. GRPO centers without std division",
  stats.mean === 0.5 && stats.std === 0.5 &&
    stats.advantages.join(",") === "0.5,-0.5,0.5,-0.5",
);
check(
  "equal-reward groups are marked",
  groupStats([2, 2]).equal &&
    groupStats([2, 2]).advantages.join(",") === "0,0",
);
check(
  "prompt order is seeded and update-dependent",
  JSON.stringify(promptOrder(8, 3, 0, 42)) === JSON.stringify(promptOrder(8, 3, 0, 42)) &&
    JSON.stringify(promptOrder(8, 3, 0, 42)) !== JSON.stringify(promptOrder(8, 3, 1, 42)),
);
check("shuffle preserves the row set", shuffled([1, 2, 3, 4], 7).sort().join(",") === "1,2,3,4");
check(
  "completion targets ignore prompt positions",
  completionTargets(2, [10, 11, 12, 13]).join(",") === "-1,12,13",
);
check(
  "importance weights cap at two",
  importanceWeight(0, -1) === 2 &&
    importanceWeight(-1, -1) === 1,
);
const parity = parityStats([0, 1, 2, 3]);
check("parity mean and nearest-rank p95", parity.mean === 1.5 && parity.p95 === 3);

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

{
  // Refused before the GPU or the checkpoint is touched, so placeholder files do.
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-grpo-bin-"));
  try {
    const placeholder = path.join(dir, "placeholder");
    fs.writeFileSync(placeholder, "");
    const missing = Bun.spawnSync(
      [
        process.execPath,
        "--no-install",
        path.join(root, "cli.ts"),
        "grpo",
        "--resume",
        placeholder,
        "--out",
        path.join(dir, "out.gguf"),
        "--data",
        placeholder,
        "--updates",
        "1",
      ],
      {
        cwd: root,
        env: { ...process.env, GGUF_TRAINER_LLAMA_SERVER: path.join(dir, "no-llama-server") },
        stdout: "pipe",
        stderr: "pipe",
      },
    );
    const stderr = missing.stderr.toString();
    check(
      "a missing llama-server is a usage error that names the fix",
      missing.exitCode === 1 && stderr.includes("cannot find llama-server") &&
        stderr.includes("GGUF_TRAINER_LLAMA_SERVER"),
      stderr,
    );
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

async function makeToy(dir: string): Promise<{ modelPath: string; dataPath: string }> {
  const { BPETokenizer } = await import("../src/tokenizer/bpe.ts");
  const { gemma3 } = await import("../src/arch/gemma3.ts");
  const { mulberry32 } = await import("../src/model/autograd.ts");
  const { writeGGUFFile } = await import("../src/gguf/gguf.ts");
  const corpus = `
the cat sat on the mat. the cat saw a red ball. the dog ran to the cat.
the dog and the cat played with the red ball on the mat. the sun was warm.
a bird sang in the tree. the cat looked at the bird. the bird flew away.
the dog ran after the ball. the cat sat on the mat and slept in the sun.
`.trim().repeat(12);
  const tokenizer = new BPETokenizer();
  tokenizer.train(corpus, 280);
  const cfg = {
    ...gemma3.tinyConfig(tokenizer.vocabSize),
    hiddenSize: 96,
    nLayers: 3,
    nHeads: 4,
    nKVHeads: 2,
    headDim: 24,
    ffnDim: 256,
    maxSeq: 128,
    tieEmbeddings: false,
    slidingWindow: 64,
    swaPattern: 6,
  };
  const model = gemma3.build(cfg, mulberry32(1234)) as import("../src/arch/gemma3.ts").Gemma3Model;
  const promptIds = tokenizer.encode("1 +");
  const { hidden, readout } = model.forwardToReadout(promptIds);
  if (readout === model.tokenEmbd) throw new Error("the toy fixture needs an untied readout");
  const target = tokenizer.idOf("1")!;
  for (let v = 0; v < cfg.vocabSize; v++) {
    for (let h = 0; h < cfg.hiddenSize; h++) {
      readout.data[v * cfg.hiddenSize + h] = v === target ? hidden.data[h] * 0.2 : 0;
    }
  }
  const modelPath = path.join(dir, "toy-target.gguf");
  await writeGGUFFile(
    modelPath,
    gemma3.exportGGUF(model, tokenizer.export(), cfg, { quant: "f16", name: "grpo-toy" }),
  );
  const dataPath = path.join(dir, "prompts.jsonl");
  fs.writeFileSync(dataPath, `${JSON.stringify({ prompt: "1 +", answer: "1" })}\n`);
  return { modelPath, dataPath };
}

const gpuRuntime = await import("../src/cli/gpu.ts");
const { initWebGPU } = await import("../src/backend/webgpu.ts");
const gpu = await initWebGPU();
const gpuLoadError = gpuRuntime.gpuRuntimeLoadError();
if (gpuLoadError) throw new Error(`WebGPU runtime failed to load: ${gpuLoadError.message}`);
if (!gpu) {
  if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
    throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
  }
  console.log("SKIP: no GPU adapter found, so the GRPO end-to-end checks were skipped.");
} else {
  const server = process.env.GGUF_TRAINER_LLAMA_SERVER ?? Bun.which("llama-server");
  if (!server) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error(
        "llama-server not found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP: install llama.cpp " +
          "or set GGUF_TRAINER_LLAMA_SERVER",
      );
    }
    console.log("SKIP: llama-server not found, so the GRPO end-to-end checks were skipped.");
  } else {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-grpo-e2e-"));
    const runCli = (args: string[], extraEnv: Record<string, string> = {}) => {
      const result = Bun.spawnSync(
        [process.execPath, "--no-install", path.join(root, "cli.ts"), ...args],
        {
          cwd: root,
          env: { ...process.env, GGUF_TRAINER_REQUIRE_GPU: "1", ...extraEnv },
          stdout: "pipe",
          stderr: "pipe",
        },
      );
      return {
        code: result.exitCode,
        stdout: result.stdout.toString(),
        stderr: result.stderr.toString(),
      };
    };
    try {
      const { modelPath, dataPath } = await makeToy(dir);
      const common = [
        "--resume",
        modelPath,
        "--data",
        dataPath,
        "--prompts",
        "1",
        "--max-new-tokens",
        "1",
        "--no-zero-on-truncation",
        "--seed",
        "42",
        "--reward",
        "exact",
        "--checkpoint-precision",
        "f16",
      ];
      const learnPath = path.join(dir, "learn.gguf");
      const learned = runCli([
        "grpo",
        ...common,
        "--out",
        learnPath,
        "--updates",
        "5",
        "--samples",
        "32",
        "--max-rounds",
        "25",
        "--lr",
        "0.0001",
        "--aux-lr",
        "0.0001",
      ]);
      if (learned.code !== 0) {
        throw new Error(
          `GRPO learning run failed (${learned.code}): ${learned.stderr}\n${learned.stdout}`,
        );
      }
      const updates = learned.stdout.split("\n").flatMap((line) => {
        const parsed = parseGrpoLine(line);
        return parsed ? [parsed] : [];
      });
      check("five GRPO updates stepped", updates.length === 5, learned.stdout);
      check(
        "mean reward rises on the toy task",
        updates.length === 5 && updates[4].rewardMean > updates[0].rewardMean,
        updates.map((u) => u.rewardMean).join(" -> "),
      );
      check(
        "learning writes a checkpoint pair",
        fs.existsSync(learnPath) && fs.existsSync(`${learnPath}.optstate`),
      );

      const resumedPath = path.join(dir, "resumed.gguf");
      const resumed = runCli([
        "grpo",
        ...common,
        "--resume",
        learnPath,
        "--out",
        resumedPath,
        "--updates",
        "5",
        "--start-step",
        "5",
        "--samples",
        "2",
      ]);
      check("resume from a completed checkpoint exits 0", resumed.code === 0, resumed.stderr);
      check(
        "resume writes a matching pair",
        fs.existsSync(resumedPath) && fs.existsSync(`${resumedPath}.optstate`),
      );
      check(
        "a continuation reads the sidecar",
        resumed.stdout.includes(`Resumed optimizer state from ${learnPath}.optstate`),
        resumed.stdout,
      );

      // learn.gguf has a sidecar from another run, as an SFT checkpoint would.
      // A new run must not inherit its momentum.
      const fresh = runCli([
        "grpo",
        ...common,
        "--resume",
        learnPath,
        "--out",
        path.join(dir, "fresh.gguf"),
        "--updates",
        "1",
        "--samples",
        "32",
        "--max-rounds",
        "25",
      ]);
      check(
        "a new run (--start-step 0) cold-starts despite a sidecar beside --resume",
        fresh.code === 0 && fresh.stdout.includes("Optimizer cold-starts") &&
          !fresh.stdout.includes("Resumed optimizer state"),
        fresh.stdout + fresh.stderr,
      );

      const corrupted = runCli([
        "grpo",
        ...common,
        "--out",
        path.join(dir, "corrupt.gguf"),
        "--updates",
        "1",
        "--samples",
        "8",
        "--max-rounds",
        "1",
      ], { GGUF_TRAINER_TEST_GRPO_CORRUPT_LOGPROBS: "1" });
      check(
        "corrupted rollout log-probs exit 2 with parity evidence",
        corrupted.code === 2 && corrupted.stderr.includes("rollout parity failed") &&
          corrupted.stderr.includes("mean absolute") && corrupted.stderr.includes("p95") &&
          corrupted.stderr.includes("first prompt row"),
        corrupted.stderr,
      );

      const zeroPath = path.join(dir, "zero-reward.ts");
      fs.writeFileSync(zeroPath, "export function zero() { return 0; }\n");
      const zero = runCli([
        "grpo",
        ...common,
        "--out",
        path.join(dir, "zero.gguf"),
        "--updates",
        "1",
        "--samples",
        "2",
        "--max-rounds",
        "1",
        "--reward",
        `${zeroPath}:zero`,
      ]);
      check(
        "always-zero reward gets the no-signal exit",
        zero.code === 2 && zero.stderr.includes(
          "only 0 of 1 updates had a usable reward signal: check the reward and the task",
        ),
        zero.stderr,
      );

      const stopPath = path.join(dir, "stop");
      const stopOut = path.join(dir, "stopped.gguf");
      const child = spawn(
        process.execPath,
        [
          "--no-install",
          path.join(root, "cli.ts"),
          "grpo",
          ...common,
          "--out",
          stopOut,
          "--updates",
          "100",
          "--samples",
          "8",
          "--max-rounds",
          "1000",
          // The learning run's rate: at the default the toy model answers the
          // same way after one update, and its resume below has no signal left.
          "--lr",
          "0.0001",
          "--aux-lr",
          "0.0001",
        ],
        {
          cwd: root,
          env: {
            ...process.env,
            GGUF_TRAINER_REQUIRE_GPU: "1",
            GGUF_TRAINER_STOP_FILE: stopPath,
          },
          stdio: ["ignore", "pipe", "pipe"],
        },
      );
      let stopStdout = "";
      let stopStderr = "";
      child.stdout.on("data", (chunk) => {
        stopStdout += chunk.toString();
        if (stopStdout.includes("[ckpt @ 1]") && !fs.existsSync(stopPath)) {
          fs.writeFileSync(stopPath, "");
        }
      });
      child.stderr.on("data", (chunk) => {
        stopStderr += chunk.toString();
      });
      const timer = setTimeout(() => child.kill("SIGKILL"), 30_000);
      const stopCode = await new Promise<number | null>((resolve, reject) => {
        child.on("error", reject);
        child.on("close", resolve);
      });
      clearTimeout(timer);
      // The request lands while update 1 or a later one runs, and that update
      // finishes first: the step comes from the run's own message.
      const stopMatch = /Stopped on request after update (\d+)\./.exec(stopStdout);
      const stoppedAt = stopMatch ? Number(stopMatch[1]) : null;
      check(
        "stop request saves a pair and exits 2",
        stopCode === 2 && stoppedAt !== null && stopStdout.includes(`[ckpt @ ${stoppedAt}]`) &&
          stopStdout.includes("Stop requested") &&
          stopStdout.includes(`--start-step ${stoppedAt}`) && fs.existsSync(stopOut) &&
          fs.existsSync(`${stopOut}.optstate`),
        stopStderr,
      );

      // Both halves of the pair record the update they are from, so a resume can
      // tell a sidecar from another update (#133).
      const { readOptStateFile } = await import("../src/backend/muon-gpu.ts");
      const { readGGUFFileHeader } = await import("../src/gguf/gguf.ts");
      const { GRPO_STEP_KEY } = await import("../src/commands/grpo.ts");
      const ggufStep = fs.existsSync(stopOut)
        ? (await readGGUFFileHeader(stopOut)).metadata.get(GRPO_STEP_KEY)
        : null;
      const sidecarStep = fs.existsSync(`${stopOut}.optstate`)
        ? (await readOptStateFile(`${stopOut}.optstate`)).step
        : null;
      check(
        "a grpo checkpoint and its sidecar record the update they are from",
        stoppedAt !== null && ggufStep === stoppedAt && sidecarStep === stoppedAt,
        `stopped at ${stoppedAt}, GGUF ${ggufStep}, sidecar ${sidecarStep}`,
      );

      // The same weights beside a sidecar from another update: refused before
      // the GPU is asked for, with the message pretrain prints for its pairs.
      const mismatched = path.join(dir, "mismatched.gguf");
      if (fs.existsSync(stopOut) && stoppedAt !== null) {
        fs.copyFileSync(stopOut, mismatched);
        const sidecar = fs.readFileSync(`${stopOut}.optstate`);
        // OPT2 header: magic, adamT, then the step, each a little-endian u32.
        sidecar.writeUInt32LE(stoppedAt + 5, 8);
        fs.writeFileSync(`${mismatched}.optstate`, sidecar);
      }
      const refused = runCli([
        "grpo",
        ...common,
        "--resume",
        mismatched,
        "--out",
        path.join(dir, "refused.gguf"),
        "--start-step",
        String(stoppedAt),
        "--updates",
        String(stoppedAt! + 1),
      ]);
      check(
        "a resume whose sidecar is from another update is refused before any GPU work",
        stoppedAt !== null && refused.code === 1 &&
          refused.stderr.includes(
            `${mismatched}.optstate is from step ${stoppedAt + 5} and ${mismatched} is from step ` +
              `${stoppedAt}: restore the matching pair, or pass --cold-optimizer`,
          ) && !refused.stdout.includes("ptimizer") &&
          !fs.existsSync(path.join(dir, "refused.gguf")),
        `exit ${refused.code}; ${refused.stdout}${refused.stderr}`,
      );

      // Resume the stopped run as its own message says, and train on from it.
      const stoppedSteps = fs.existsSync(`${stopOut}.optstate`)
        ? (await readOptStateFile(`${stopOut}.optstate`)).adamT
        : null;
      const continuedOut = path.join(dir, "continued.gguf");
      const continued = runCli([
        "grpo",
        ...common,
        "--resume",
        stopOut,
        "--out",
        continuedOut,
        "--start-step",
        String(stoppedAt),
        "--updates",
        String(stoppedAt! + 1),
        "--samples",
        "32",
        "--max-rounds",
        "25",
        "--lr",
        "0.0001",
        "--aux-lr",
        "0.0001",
      ]);
      const continuedUpdates = continued.stdout.split("\n").flatMap((line) => {
        const parsed = parseGrpoLine(line);
        return parsed ? [parsed.update] : [];
      });
      const continuedSteps = fs.existsSync(`${continuedOut}.optstate`)
        ? (await readOptStateFile(`${continuedOut}.optstate`)).adamT
        : null;
      check(
        "a stopped run resumes at its next update with its optimizer state",
        continued.code === 0 &&
          continued.stdout.includes(`Resumed optimizer state from ${stopOut}.optstate`) &&
          // Only checkOptStatePair's unchecked lines start this way: the stamped pair matched.
          !continued.stdout.includes("Optimizer state:") &&
          stoppedAt !== null &&
          continuedUpdates.join(",") === String(stoppedAt + 1) &&
          continued.stdout.includes(`[ckpt @ ${stoppedAt + 1}]`) && fs.existsSync(continuedOut) &&
          stoppedSteps === stoppedAt && continuedSteps === stoppedAt + 1,
        `exit ${continued.code}, updates [${continuedUpdates}], optimizer steps ` +
          `${stoppedSteps} -> ${continuedSteps}; ${continued.stderr}`,
      );

      if (process.platform !== "win32") {
        // Ctrl+C in a terminal signals the whole process group. The rollout
        // server must not be in it, or the first request kills the update's
        // rollouts instead of letting the update finish and save.
        const startGrpo = (out: string, samples: number, env: Record<string, string> = {}) => {
          const grpo = spawn(
            process.execPath,
            [
              "--no-install",
              path.join(root, "cli.ts"),
              "grpo",
              ...common,
              "--out",
              out,
              "--updates",
              "100",
              "--samples",
              String(samples),
              "--max-rounds",
              "1000",
            ],
            {
              cwd: root,
              env: { ...process.env, GGUF_TRAINER_REQUIRE_GPU: "1", ...env },
              stdio: ["ignore", "pipe", "pipe"],
              detached: true,
            },
          );
          const output = { stdout: "", stderr: "" };
          grpo.stdout.on("data", (chunk) => {
            output.stdout += chunk.toString();
          });
          grpo.stderr.on("data", (chunk) => {
            output.stderr += chunk.toString();
          });
          const exited = new Promise<number | null>((resolve, reject) => {
            grpo.on("error", reject);
            grpo.on("close", resolve);
          });
          return { grpo, output, exited };
        };
        // The llama-server that grpo spawned, once one is running.
        const serverChild = async (pid: number): Promise<number | null> => {
          const deadline = Date.now() + 30_000;
          while (Date.now() < deadline) {
            const found = Bun.spawnSync(["pgrep", "-P", String(pid), "-f", "llama-server"]);
            const line = found.stdout.toString().trim().split("\n")[0];
            if (line) return Number(line);
            await Bun.sleep(20);
          }
          return null;
        };
        const alive = (pid: number) => {
          try {
            process.kill(pid, 0);
            return true;
          } catch {
            return false;
          }
        };

        const intOut = path.join(dir, "sigint.gguf");
        const run = startGrpo(intOut, 256);
        const server = await serverChild(run.grpo.pid!);
        if (server !== null) process.kill(-run.grpo.pid!, "SIGINT");
        const timer = setTimeout(() => process.kill(-run.grpo.pid!, "SIGKILL"), 60_000);
        const intCode = await run.exited;
        clearTimeout(timer);
        check(
          "a process-group SIGINT during rollouts finishes the update, saves a pair and exits 2",
          server !== null && intCode === 2 && run.output.stdout.includes("Stopped on request") &&
            fs.existsSync(intOut) && fs.existsSync(`${intOut}.optstate`),
          run.output.stderr,
        );

        const nowFile = path.join(dir, "stop-now");
        // Enough samples that the server is still sampling when "now" lands;
        // the run exits before it would ever train on them.
        const nowRun = startGrpo(path.join(dir, "now.gguf"), 20_000, {
          GGUF_TRAINER_STOP_FILE: nowFile,
        });
        const nowServer = await serverChild(nowRun.grpo.pid!);
        if (nowServer !== null) fs.writeFileSync(nowFile, "now");
        const nowTimer = setTimeout(() => process.kill(-nowRun.grpo.pid!, "SIGKILL"), 60_000);
        const nowCode = await nowRun.exited;
        clearTimeout(nowTimer);
        await Bun.sleep(200);
        const orphaned = nowServer !== null && alive(nowServer);
        if (orphaned) process.kill(nowServer!, "SIGKILL");
        check(
          "a second stop request exits at once without leaving its rollout server running",
          nowServer !== null && nowCode === 2 && nowRun.output.stderr.includes("says now") &&
            !orphaned,
          `${nowRun.output.stderr} server ${nowServer} orphaned ${orphaned}`,
        );
      }
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
      gpu.destroy();
    }
  }
}

console.log(
  failures === 0 ? "\n=== grpo checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} grpo failures`);
