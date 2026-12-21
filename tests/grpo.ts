// GRPO unit checks that do not need a GPU: rewards, rollout response parsing,
// and the small engine interface. The end-to-end GPU cases are added below the
// command implementation.

import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { boxedAnswer, lastNumber, loadReward } from "../src/train/rewards.ts";
import {
  generateRolloutBatch,
  parseCompletionPayload,
  type RolloutEngine,
} from "../src/train/rollout.ts";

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

console.log(
  failures === 0 ? "\n=== grpo unit checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} grpo unit failures`);
