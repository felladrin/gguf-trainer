// `battery`: a fixed prompt list over one or more checkpoints, side by side.
//
// At 95M the benchmark scores sit near chance, so a checkpoint is judged by reading what it
// writes. This runs the same prompts through `generate`'s engine for every checkpoint, with
// one sampler for all of them, and refuses checkpoints that do not share a tokenizer: the
// same prompt text would be different input to each, and the comparison would measure that.

import { statSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { requireGPU } from "../backend/webgpu.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";
import { tokenizerFingerprint } from "../data/tokens.ts";
import { greedyComplete } from "../eval/generate.ts";
import { modelFromGGUF, tokenizerFromGGUF } from "../export/load-gguf.ts";
import { readGGUFFile, readGGUFFileHeader } from "../gguf/gguf.ts";
import { readFileText } from "../io.ts";
import { freezeForScoring } from "../train/loss.ts";
import { readRunRecord } from "../train/run-record.ts";
import { type Sampler, SAMPLER_FLAGS, samplerFromFlags } from "./generate.ts";

/** The default battery: the roleplay prompts of scripts/eval-rp-completions.sh. */
export const DEFAULT_BATTERY = fileURLToPath(new URL("../eval/battery-rp.txt", import.meta.url));

/** Prompts are separated by a line holding only `---`; every other byte is the prompt. */
export function parseBattery(text: string): string[] {
  const prompts = text.replace(/\r\n/g, "\n").replace(/\n$/, "").split("\n---\n");
  const empty = prompts.findIndex((p) => !p.trim());
  if (empty >= 0) throw new UsageError(`prompt ${empty + 1} of the battery is empty`);
  return prompts;
}

export interface CheckpointTokenizer {
  path: string;
  vocab: number;
  fingerprint: string;
}

/** The shared fingerprint, or a usage error naming the checkpoints that differ. */
export function sameTokenizer(all: CheckpointTokenizer[]): string {
  const first = all[0];
  const odd = all.filter((t) => t.fingerprint !== first.fingerprint);
  if (odd.length === 0) return first.fingerprint;
  const name = (t: CheckpointTokenizer) =>
    `${t.path} (vocab ${t.vocab}, ${t.fingerprint.slice(0, 12)})`;
  throw new UsageError(
    `the checkpoints do not share one tokenizer, so the same prompt is different input to each: ` +
      `${name(first)} vs ${odd.map(name).join(", ")}`,
  );
}

export interface BatteryResult {
  prompts: string[];
  maxTokens: number;
  sampler: Sampler;
  tokenizer: string;
  checkpoints: {
    path: string;
    /** The step the file recorded (gguf_trainer.run.step), null without a run record. */
    step: number | null;
    bytes: number;
    modifiedAt: number;
    completions: string[];
  }[];
}

/** The side-by-side text: each prompt once, then every checkpoint's completion of it. */
export function formatBattery(r: BatteryResult): string {
  const s = r.sampler;
  const decoding = s.temperature > 0
    ? `temperature ${s.temperature}, top-p ${s.topP}, top-k ${s.topK}, seed ${s.seed}`
    : "greedy";
  const out = [
    `battery: ${r.prompts.length} prompts x ${r.checkpoints.length} checkpoints, ${decoding}, ` +
    `repeat-penalty ${s.repeatPenalty} over ${s.repeatLastN}, ${r.maxTokens} tokens`,
  ];
  r.prompts.forEach((p, i) => {
    out.push("", `########## prompt ${i + 1}`, p);
    for (const c of r.checkpoints) {
      out.push(`=== ${c.path}${c.step === null ? "" : ` (step ${c.step})`}`, c.completions[i]);
    }
  });
  return out.join("\n");
}

async function run(v: Values) {
  const paths = v.str("models").split(",").map((p) => p.trim()).filter((p) => p.length > 0);
  if (paths.length === 0) throw new UsageError("--models names no checkpoint");
  const twice = paths.find((p, i) => paths.indexOf(p) !== i);
  if (twice) throw new UsageError(`--models lists ${twice} twice`);
  const maxTokens = v.num("max-tokens");
  if (!Number.isInteger(maxTokens) || maxTokens < 1) {
    throw new UsageError(`--max-tokens must be a positive whole number, got ${maxTokens}`);
  }
  const sampler = samplerFromFlags(v);
  const promptsPath = v.opt("prompts") ?? DEFAULT_BATTERY;
  const prompts = parseBattery(
    await readFileText(promptsPath).catch(unreadable(`cannot read --prompts ${promptsPath}`)),
  );

  // Every tokenizer before any weights or GPU: a mismatch found after the first
  // checkpoint has generated would waste its run.
  const tokenizers: CheckpointTokenizer[] = [];
  // Which checkpoint: --out is overwritten at every save, so only the recorded step joins a
  // battery to an eval result of the same file. The same name and meaning as eval-loss's.
  const steps: (number | null)[] = [];
  for (const path of paths) {
    const head = await readGGUFFileHeader(path).catch(unreadable(`cannot read ${path}`));
    const record = readRunRecord(head);
    if (record.kind === "invalid") console.error(`${record.message}; the result records no step`);
    steps.push(record.kind === "record" ? record.record.step : null);
    const data = tokenizerFromGGUF(head);
    tokenizers.push({
      path,
      vocab: data.tokens.length,
      fingerprint: await tokenizerFingerprint(data),
    });
  }
  const tokenizer = sameTokenizer(tokenizers);

  const result: BatteryResult = { prompts, maxTokens, sampler, tokenizer, checkpoints: [] };
  for (const [n, path] of paths.entries()) {
    // The weights, the step and the tokenizer from one read of the file. The header pass above
    // ran before the earlier checkpoints generated (minutes), and pretrain renames a new save
    // over --out: the file read now can be a later save, or another model.
    const file = await readGGUFFile(path).catch(unreadable(`cannot read ${path}`));
    const st = statSync(path);
    const record = readRunRecord(file);
    const step = record.kind === "record" ? record.record.step : null;
    const fingerprint = await tokenizerFingerprint(tokenizerFromGGUF(file));
    if (step !== steps[n] || fingerprint !== tokenizer) {
      throw new UsageError(
        `${path} changed while the battery ran: it was step ${steps[n]}, tokenizer ${
          tokenizer.slice(0, 12)
        } when the battery started, and is step ${step}, tokenizer ${fingerprint.slice(0, 12)} now`,
      );
    }
    const { model, tokenizer: tok } = modelFromGGUF(file);
    // As in generate: no backward pass, so no gradient buffers to sync per token.
    freezeForScoring(model);
    const gpu = await requireGPU("battery");
    gpu.install();
    gpu.uploadParams(model.params());
    const completions: string[] = [];
    try {
      for (const [i, prompt] of prompts.entries()) {
        console.error(
          `battery: checkpoint ${n + 1}/${paths.length}, prompt ${i + 1}/${prompts.length}`,
        );
        const ids = tok.encode(prompt);
        const out = await greedyComplete(model, gpu, ids, maxTokens, [tok.eosId], sampler);
        completions.push(tok.decode(out.slice(ids.length)));
      }
    } finally {
      gpu.uninstall();
      gpu.destroy();
    }
    result.checkpoints.push({
      path,
      step: steps[n],
      bytes: st.size,
      modifiedAt: st.mtimeMs,
      completions,
    });
  }
  console.log(v.bool("json") ? JSON.stringify(result, null, 2) : formatBattery(result));
}

export const batteryCommand: Command = {
  name: "battery",
  group: "evaluate",
  gpu: true,
  summary: "Run a fixed prompt list over one or more checkpoints and show them side by side.",
  details: `Every checkpoint completes every prompt with the same sampler, one checkpoint at a
time, through the same engine as generate. Two checkpoints make an A/B read; more line up the
same way. The checkpoints must share one tokenizer, checked from their headers before any
weights load, or the same prompt would be different input to each. A checkpoint whose step or
tokenizer differs when its turn comes (a run saved over it meanwhile) stops the battery.

Decoding is greedy by default, so a battery reproduces exactly; with --temperature above 0 it
samples with --seed, and the text and --json output both record the sampler and seed. The
default --repeat-penalty is 1.15, the SAMPLE_PRESET a quality read of a mid-training checkpoint
uses (src/eval/generate.ts), so a small model that loops does not hide the rest.

--prompts is a plain text file, prompts separated by a line holding only ---. The default is
src/eval/battery-rp.txt, the roleplay battery of scripts/eval-rp-completions.sh; copy it to
change it. There is no stop sequence: a completion runs to --max-tokens or the end-of-text token,
so a model that writes the user's next line shows it.`,
  examples: [
    "battery --models step-2000.gguf,step-4000.gguf",
    "battery --models model.gguf --prompts my-prompts.txt --max-tokens 120 --json",
  ],
  flags: [
    {
      name: "models",
      type: "string",
      required: true,
      placeholder: "PATH[,PATH]",
      path: "file-in",
      describe: "the checkpoints to compare, comma-separated, in column order",
    },
    {
      name: "prompts",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe: "prompt list, separated by --- lines (default: src/eval/battery-rp.txt)",
    },
    {
      name: "max-tokens",
      type: "number",
      default: 80,
      describe: "tokens each completion may generate",
    },
    ...SAMPLER_FLAGS.map((f) =>
      f.name === "repeat-penalty"
        ? {
          ...f,
          default: 1.15,
          describe: "repetition penalty over the last 128 tokens; 1 disables it",
        }
        : f
    ),
    {
      name: "json",
      type: "boolean",
      describe:
        "print one JSON document: prompts, sampler, tokenizer, and each checkpoint's completions",
    },
  ],
  run,
};
