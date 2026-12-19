// `generate`: complete a prompt with the trainer's own forward pass.
//
// This exists to answer "did the training actually produce a model" without
// leaving the repo. It is greedy by default, with optional host-side sampling,
// and has no KV cache, so it re-forwards the whole window per token: fine for a
// 60-token smoke test, useless for serving. Real generation is llama.cpp's job,
// on an exported GGUF.

import { loadModelFromGGUFFile } from "../export/load-gguf.ts";
import { greedyComplete, SAMPLE_PRESET } from "../eval/generate.ts";
import { freezeForScoring } from "../train/loss.ts";
import { requireGPU } from "../backend/webgpu.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";

async function run(v: Values) {
  const path = v.str("model");
  const prompt = v.str("prompt");
  const maxNew = v.num("max-tokens");
  const temperature = v.num("temperature");
  const topP = v.num("top-p");
  const topK = v.num("top-k");
  const repeatPenalty = v.num("repeat-penalty");
  const seed = v.num("seed");
  if (temperature < 0) throw new UsageError(`--temperature must be >= 0, got ${temperature}`);
  if (topP <= 0 || topP > 1) {
    throw new UsageError(`--top-p must be in (0, 1], got ${topP}`);
  }
  if (topK < 0 || !Number.isInteger(topK)) {
    throw new UsageError(`--top-k must be a non-negative integer, got ${topK}`);
  }
  if (repeatPenalty <= 0) {
    throw new UsageError(`--repeat-penalty must be greater than zero, got ${repeatPenalty}`);
  }
  if (!Number.isInteger(seed)) throw new UsageError(`--seed must be an integer, got ${seed}`);
  // Greedy decoding draws nothing, so these would be accepted and ignored.
  for (const name of ["top-p", "top-k", "seed"]) {
    if (temperature === 0 && v.given(name)) {
      throw new UsageError(`--${name} only applies when sampling: pass --temperature above 0`);
    }
  }
  const { model, tokenizer } = await loadModelFromGGUFFile(path).catch(
    unreadable(`cannot read ${path}`),
  );
  // Generation never runs backward, and greedyComplete syncs once per token, so
  // an unfrozen parameter is a gradient buffer copied back on every one of them.
  // Here rather than inside greedyComplete: that helper is shared, and pretrain
  // hands it the model it just trained, on the backend it trained through. An
  // irreversible mutation of a caller-owned model does not belong in a forward
  // helper, whether or not it would happen to be safe for today's callers.
  freezeForScoring(model);

  const gpu = await requireGPU("generate");
  gpu.install();
  gpu.uploadParams(model.params());
  try {
    const promptIds = tokenizer.encode(prompt);
    const stop = [tokenizer.eosId];
    const samplingRequested = ["temperature", "top-p", "top-k", "repeat-penalty", "seed"]
      .some((name) => v.given(name));
    if (samplingRequested) {
      // The sampler settings and the seed only when something is drawn.
      const drawn = temperature > 0 ? ` top-p=${topP} top-k=${topK} seed=${seed}` : "";
      console.error(
        `generate: temperature=${temperature}${drawn} repeat-penalty=${repeatPenalty} ` +
          `repeat-last-n=${SAMPLE_PRESET.repeatLastN}`,
      );
    }
    const ids = await greedyComplete(model, gpu, promptIds, maxNew, stop, {
      repeatPenalty,
      repeatLastN: SAMPLE_PRESET.repeatLastN,
      temperature,
      topP,
      topK,
      seed,
    });
    const completion = tokenizer.decode(ids.slice(promptIds.length));
    console.log(v.bool("completion-only") ? completion : prompt + completion);
  } finally {
    gpu.uninstall();
  }
}

export const generateCommand: Command = {
  name: "generate",
  group: "ship a model",
  gpu: true,
  summary: "Complete a prompt with a checkpoint, without llama.cpp.",
  details: `Default decoding is greedy and reproducible: same model, same prompt, same output,
every time. That is what you want from a smoke test.

For a quality read, pass --repeat-penalty 1.15 (the SAMPLE_PRESET used by
scripts/eval-completions.sh); add --temperature, --top-p, --top-k and --seed for host-side
sampling. When any of these is passed, the settings are echoed on stderr, with the seed when
sampling, so a sample can be reproduced. A small base model can still loop without a repetition penalty.
There is no KV cache: every token re-forwards the trailing window.`,
  examples: [
    'generate --model model.gguf --prompt "Once upon a time, there was a little"',
    'generate --model model.gguf --prompt "The capital of France is" --max-tokens 40',
    'generate --model model.gguf --prompt "Once upon a time" --temperature 0.7 --top-p 0.9 ' +
    "--top-k 40 --repeat-penalty 1.15 --seed 42",
  ],
  flags: [
    {
      name: "model",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the GGUF to run",
    },
    {
      name: "prompt",
      type: "string",
      placeholder: "TEXT",
      required: true,
      describe: "the text to continue",
    },
    {
      name: "max-tokens",
      type: "number",
      default: 60,
      describe: "how many tokens to generate before stopping",
    },
    {
      name: "temperature",
      type: "number",
      default: 0,
      describe: "sampling temperature; 0 keeps greedy decoding",
    },
    {
      name: "top-p",
      type: "number",
      default: 1,
      describe:
        "nucleus probability mass to sample from, taken after the temperature; 1 disables top-p; needs --temperature above 0",
    },
    {
      name: "top-k",
      type: "number",
      default: 0,
      describe:
        "number of highest-logit tokens to sample from; 0 disables top-k; needs --temperature above 0",
    },
    {
      name: "repeat-penalty",
      type: "number",
      default: 1,
      describe:
        "repetition penalty over the last 128 tokens; 1.15 matches SAMPLE_PRESET (1 = disabled)",
    },
    {
      name: "seed",
      type: "number",
      default: 42,
      describe:
        "host-side sampling seed; the same model, prompt and flags reproduce output; needs --temperature above 0",
    },
    {
      name: "completion-only",
      type: "boolean",
      describe: "print only the generated text, without the prompt",
    },
  ],
  run: run,
};
