// Standalone assert check for the repetition penalty and host-side sampler on
// the trainer's completion loop: the sign-dependent nudge, penalty=1 identity,
// seeded reproducibility, truncation, and the loop the preset exists to break.
// Run:  bun tests/generate-penalty.ts
import {
  argmax,
  greedyComplete,
  penalizedArgmax,
  SAMPLE_PRESET,
  sampleToken,
} from "../src/eval/generate.ts";
import type { LanguageModel } from "../src/model/arch.ts";
import path from "node:path";
import { fileURLToPath } from "node:url";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

const row = (...v: number[]) => Float32Array.from(v);

ok(penalizedArgmax(row(3, 2.9, 1), [0], 1) === 0, "penalty 1 leaves argmax alone");
ok(argmax(row(3, 2.9, 1)) === 0, "unpenalized argmax picks the top logit");

// Positive logits are divided: 3 / 1.15 = 2.61 loses to an untouched 2.9.
ok(penalizedArgmax(row(3, 2.9, 1), [0], 1.15) === 1, "positive logit is divided down");

// Negative logits are multiplied, so the push is downward on that side too:
// -1 * 2 = -2 loses to an untouched -1.5.
ok(penalizedArgmax(row(-1, -1.5), [0], 2) === 1, "negative logit is multiplied down");

// A token outside the window keeps its logit.
ok(penalizedArgmax(row(3, 2.9, 1), [1], 1.15) === 0, "unseen token is untouched");

// The sampling helper retains the exact greedy path at penalty 1 and does not
// consume randomness when temperature is zero.
ok(
  sampleToken(row(3, 2.9, 1), [0], { repeatPenalty: 1 }, () => {
    throw new Error("greedy selection must not draw from the RNG");
  }) === 0,
  "penalty-1 sampling-helper identity is argmax",
);

// The sampled path applies the same sign-dependent nudge before its draw:
// zero selects the highest adjusted logit, which changes from token 0 to 1.
ok(
  sampleToken(row(3, 2.9, 1), [0], { temperature: 1 }, () => 0) === 0,
  "unpenalized sampling control starts at the highest logit",
);
ok(
  sampleToken(
    row(3, 2.9, 1),
    [0],
    { temperature: 1, repeatPenalty: 1.15 },
    () => 0,
  ) === 1,
  "sampled repetition penalty uses the same logit nudge",
);

// Top-k truncates before the categorical draw. A near-one draw selects the
// second retained token, while k=1 leaves only the highest-logit token.
ok(
  sampleToken(row(3, 2, 1), [], { temperature: 1, topK: 2 }, () => 0.999999) === 1,
  "top-k retains the two highest logits",
);
ok(
  sampleToken(row(3, 2, 1), [], { temperature: 1, topK: 1 }, () => 0.999999) === 0,
  "top-k=1 selects the highest logit",
);

// With these logits the untruncated near-one draw reaches the lowest token;
// top-p=0.5 retains only the highest token and therefore cannot reach it.
ok(
  sampleToken(row(0, 1, 2), [], { temperature: 1 }, () => 0.999) === 0,
  "untruncated sampling can select a lower-logit token",
);
ok(
  sampleToken(row(0, 1, 2), [], { temperature: 1, topP: 0.5 }, () => 0.999) === 2,
  "top-p truncates the nucleus before sampling",
);

// A model that always prefers the token it just emitted: bare greedy repeats it
// forever, which is the "The world was in a state of chaos." x6 failure.
const V = 4;
const loopy = {
  cfg: { vocabSize: V, maxSeq: 64 },
  forward(ctx: number[]) {
    const data = new Float32Array(ctx.length * V);
    for (let t = 0; t < ctx.length; t++) data.set([0, 3, 2.9, 0.1], t * V);
    return { data };
  },
} as unknown as LanguageModel;

const bare = await greedyComplete(loopy, null, [0], 12);
ok(new Set(bare.slice(1)).size === 1, `bare greedy loops on one token, got ${bare.slice(1)}`);

const penalized = await greedyComplete(loopy, null, [0], 12, [], SAMPLE_PRESET);
ok(
  new Set(penalized.slice(1)).size > 1,
  `the preset breaks the loop, got ${penalized.slice(1)}`,
);

const samplingOpts = { temperature: 1, topK: 4, seed: 7 };
const sampledA = await greedyComplete(loopy, null, [0], 12, [], samplingOpts);
const sampledB = await greedyComplete(loopy, null, [0], 12, [], samplingOpts);
ok(sampledA.join() === sampledB.join(), "the same seed reproduces the sampled ids");
const sampledC = await greedyComplete(loopy, null, [0], 12, [], { ...samplingOpts, seed: 8 });
ok(sampledC.join() !== sampledA.join(), "a different seed gives different ids");
ok(
  sampledA.slice(1).join() !== bare.slice(1).join(),
  "a positive temperature actually samples instead of repeating bare greedy",
);

// The command refuses bad sampling flags before it loads the model or asks for
// a GPU, so package.json stands in for the checkpoint. A sampler flag at the
// default temperature 0 would be accepted and ignored, so it is refused too.
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const generate = (...args: string[]) => {
  const r = Bun.spawnSync([
    process.execPath,
    "--no-install",
    path.join(root, "cli.ts"),
    "generate",
    "--model",
    path.join(root, "package.json"),
    "--prompt",
    "hi",
    ...args,
  ]);
  return { code: r.exitCode, err: r.stderr.toString() };
};
// Each row asserts the validation text, not only the flag name: on a build
// without these flags, "unknown flag --top-p" names the flag too.
for (
  const [args, want] of [
    [["--temperature", "-1"], "--temperature must be >= 0"],
    [["--temperature", "1", "--top-p", "0"], "--top-p must be in (0, 1]"],
    [["--temperature", "1", "--top-k", "1.5"], "--top-k must be a non-negative integer"],
    [["--repeat-penalty", "0"], "--repeat-penalty must be greater than zero"],
    [["--temperature", "1", "--seed", "0.5"], "--seed must be an integer"],
    [["--top-k", "40"], "--top-k only applies when sampling"],
    [["--top-p", "0.9"], "--top-p only applies when sampling"],
    [["--seed", "7"], "--seed only applies when sampling"],
  ] as const
) {
  const r = generate(...args);
  ok(
    r.code === 1 && r.err.includes(want),
    `generate ${args.join(" ")} exits 1 with "${want}", got ${r.code}: ${r.err.trim()}`,
  );
}

console.log("generate-penalty: all checks passed");
