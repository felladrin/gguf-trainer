// GRPO: reinforcement learning with verifiable rewards.
//
// Rollouts come from llama.cpp through RolloutEngine. The training forward uses
// the sampled token ids directly, scores only completion tokens, and applies
// Dr. GRPO advantages with detached importance weights. One optimizer step is
// taken per usable update; an update with no reward signal is retried with a
// new rollout seed rather than silently stepping on zero gradients.

import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import process from "node:process";
import { Template } from "@huggingface/jinja";
import { loadModelFromGGUFFile } from "../export/load-gguf.ts";
import { acquireRunLock, readFileBytes, readFileText } from "../io.ts";
import { fetchParquetUrls, fetchRepoDataFiles } from "../data/hf.ts";
import { parseDataFile, type Row } from "../data/parse.ts";
import {
  backward,
  crossEntropy,
  fusedCrossEntropy,
  fusedTokenLogProbs,
  mulberry32,
  setCheckpointing,
  type Tensor,
  tokenLogProbs,
} from "../model/autograd.ts";
import type { BPETokenizer } from "../tokenizer/bpe.ts";
import { requireGPU } from "../backend/webgpu.ts";
import { MuonGpu, readOptStateFile, readOptStateStep } from "../backend/muon-gpu.ts";
import { applyLora, clearLora } from "../train/lora.ts";
import { lossChunkModelError, lossChunkValueError } from "../train/loss.ts";
import { type GGUFWriter, readGGUFFileHeader, writeGGUFFile } from "../gguf/gguf.ts";
import { checkOptStatePair, readRunRecord } from "../train/run-record.ts";
import type { QuantName } from "../gguf/quantize.ts";
import {
  commitCheckpoint as commitCheckpointShared,
  writeCheckpointTmp as writeCheckpointTmpShared,
} from "../train/checkpoint.ts";
import { type StopState, watchStopRequests } from "../train/stop.ts";
import { formatCkptLine, formatGrpoLine, STOP_FILE_ENV } from "../train/progress.ts";
import { BUILTIN_REWARD_NAMES, loadReward, type RewardFunction } from "../train/rewards.ts";
import {
  generateRolloutBatch,
  LlamaServerRolloutEngine,
  type RolloutSample,
} from "../train/rollout.ts";
import {
  completionTargets,
  groupStats,
  importanceWeight,
  parityStats,
  promptOrder,
} from "../train/grpo.ts";
import type { Command, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";

function die(message: string): never {
  throw new UsageError(message);
}

/**
 * The update a grpo checkpoint is at, which its sidecar records too. Outside
 * gguf_trainer.run.*: a grpo run has no pretrain or finetune schedule, and a
 * partial run record there would read as an invalid one.
 */
export const GRPO_STEP_KEY = "gguf_trainer.grpo.step";

/** The step a checkpoint's GGUF records: a pretrain or finetune run record's, else grpo's. */
function checkpointStep(head: Parameters<typeof readRunRecord>[0]): number | undefined {
  const record = readRunRecord(head);
  if (record.kind === "record") return record.record.step;
  const step = head.metadata.get(GRPO_STEP_KEY);
  return typeof step === "number" && Number.isInteger(step) && step >= 0 ? step : undefined;
}

interface PreparedPrompt {
  row: Row;
  rowIndex: number;
  rawPrompt: string;
  text: string;
  ids: number[];
}

interface ScoredCompletion {
  prepared: PreparedPrompt;
  sample: RolloutSample;
  completionText: string;
  reward: number;
  advantage: number;
}

/**
 * llama-server 1.1.1 omits completion_probabilities when a sampled byte token
 * is invalid UTF-8. Rename only those display strings in the temporary rollout
 * GGUF; ids, merges, weights and the training tokenizer stay untouched, and
 * prompts are sent as ids so the display change cannot alter tokenization.
 */
function rolloutTokenizerData(tokenizer: BPETokenizer) {
  const data = tokenizer.export();
  data.tokens = data.tokens.map((token, id) =>
    !token.startsWith("<|") && tokenizer.decode([id]).includes("\uFFFD") ? `byte_${id}` : token
  );
  return data;
}

async function localRows(file: string): Promise<Row[]> {
  const bytes = await readFileBytes(file).catch(unreadable(`cannot read ${file}`));
  return parseDataFile(file, bytes);
}

async function sourceRows(spec: string): Promise<{ rows: Row[]; field: string }> {
  const parts = spec.split(":");
  if (parts.length !== 3 || parts.some((p) => p.length === 0)) {
    die(`--source must be "id:config:field", got ${spec}`);
  }
  const [id, config, field] = parts;
  let urls = await fetchParquetUrls(id, config, "train");
  if (urls.length === 0) urls = (await fetchRepoDataFiles(id, "train")).map((f) => f.url);
  if (urls.length === 0) die(`no data files for ${id} [${config}/train]`);
  const rows: Row[] = [];
  for (const url of urls) {
    const response = await fetch(url);
    if (!response.ok) die(`fetch ${url} -> ${response.status} ${response.statusText}`);
    rows.push(...await parseDataFile(url, new Uint8Array(await response.arrayBuffer())));
  }
  return { rows, field };
}

async function inputRows(data: string | undefined, source: string | undefined) {
  if ((data === undefined) === (source === undefined)) {
    die("pass exactly one of --data (local JSONL) or --source (id:config:field)");
  }
  if (data !== undefined) return { rows: await localRows(data), field: "prompt" };
  return sourceRows(source!);
}

function preparePromptRows(
  rows: Row[],
  field: string,
  render: (text: string) => string,
  tokenizer: BPETokenizer,
  maxPrompt: number,
): { items: PreparedPrompt[]; trimmed: number } {
  if (rows.length === 0) die("the prompt dataset has no rows");
  let trimmed = 0;
  const items = rows.map((original, rowIndex): PreparedPrompt => {
    const value = original[field];
    if (typeof value !== "string" || value.length === 0) {
      die(`prompt row ${rowIndex} has no non-empty string ${field} field`);
    }
    const rawPrompt = value;
    let text: string;
    try {
      text = render(rawPrompt);
    } catch (e) {
      die(`could not render prompt row ${rowIndex}: ${(e as Error).message}`);
    }
    let ids = tokenizer.encode(text);
    if (ids.length === 0) die(`prompt row ${rowIndex} tokenizes to no tokens`);
    if (ids.length > maxPrompt) {
      ids = ids.slice(ids.length - maxPrompt);
      trimmed++;
    }
    return { row: { ...original, prompt: rawPrompt }, rowIndex, rawPrompt, text, ids };
  });
  return { items, trimmed };
}

async function scoreRolloutGroup(
  prepared: PreparedPrompt,
  samples: RolloutSample[],
  reward: RewardFunction,
  tokenizer: BPETokenizer,
  zeroOnTruncation: boolean,
): Promise<ScoredCompletion[]> {
  const out: ScoredCompletion[] = [];
  for (const sample of samples) {
    if (sample.ids.length === 0 || sample.ids.length !== sample.logprobs.length) {
      throw new Error("rollout returned empty ids or misaligned logprobs");
    }
    if (sample.ids.some((id) => id >= tokenizer.vocabSize)) {
      throw new Error("rollout returned a token id outside the checkpoint vocab");
    }
    if (sample.logprobs.some((x) => !Number.isFinite(x))) {
      throw new Error("rollout returned a non-finite logprob");
    }
    const completionText = tokenizer.decode(sample.ids);
    let value = await reward(prepared.rawPrompt, completionText, prepared.row);
    if (zeroOnTruncation && !sample.finished) value = 0;
    out.push({ prepared, sample, completionText, reward: value, advantage: 0 });
  }
  return out;
}

function mean(values: number[]): number {
  return values.reduce((a, b) => a + b, 0) / values.length;
}

function integer(value: number, name: string, minimum = 0): number {
  if (!Number.isSafeInteger(value) || value < minimum) {
    die(`--${name} must be a whole number >= ${minimum}, got ${value}`);
  }
  return value;
}

async function run(v: Values, stop: StopState): Promise<void> {
  const resumePath = v.str("resume");
  const outPath = v.str("out");
  const updates = integer(v.num("updates"), "updates", 1);
  const startStep = integer(v.num("start-step"), "start-step", 0);
  if (startStep > updates) die(`--start-step ${startStep} exceeds --updates ${updates}`);
  const prompts = integer(v.num("prompts"), "prompts", 1);
  const samples = integer(v.num("samples"), "samples", 1);
  const maxNew = integer(v.num("max-new-tokens"), "max-new-tokens", 1);
  const maxRounds = v.has("max-rounds")
    ? integer(v.num("max-rounds"), "max-rounds", 1)
    : updates * 10;
  integer(maxRounds, "max-rounds", 1);
  const seed = integer(v.num("seed"), "seed", -Number.MAX_SAFE_INTEGER);
  const evalEvery = integer(v.num("eval-every"), "eval-every", 1);
  const lr = v.num("lr");
  const auxLr = v.num("aux-lr");
  if (!(lr > 0)) die(`--lr must be greater than 0, got ${lr}`);
  if (!(auxLr > 0)) die(`--aux-lr must be greater than 0, got ${auxLr}`);
  const loraRank = integer(v.num("lora-rank"), "lora-rank", 0);
  const loraAlpha = v.num("lora-alpha");
  if (loraRank > 0 && !(loraAlpha > 0)) die(`--lora-alpha must be positive, got ${loraAlpha}`);
  if (loraRank === 0 && v.given("lora-alpha")) die("--lora-alpha does nothing without --lora-rank");
  const lossChunk = v.num("loss-chunk");
  const badChunk = lossChunkValueError(lossChunk);
  if (badChunk) die(badChunk);
  const quant = v.str("checkpoint-precision") as QuantName;
  const zeroOnTruncation = v.bool("zero-on-truncation");
  // A new run starts cold, like finetune: the base's momentum comes from another
  // objective and pulls back toward it. Only a continuation reads the sidecar.
  const coldOptimizer = v.has("cold-optimizer") ? v.bool("cold-optimizer") : startStep === 0;
  // Before anything is read, as in pretrain: two runs on one --out would rename
  // their checkpoints over each other. The exit handler removes it on every exit.
  const outDir = dirname(resolve(outPath));
  if (!existsSync(outDir)) die(`the folder of --out does not exist: ${outDir}`);
  const lock = await acquireRunLock(outPath);
  if (lock.kind === "held") die(lock.message);
  if (lock.line) console.log(lock.line);
  const reward = await loadReward(v.str("reward")).catch((e: Error) => die(e.message));
  const serverName = process.env.GGUF_TRAINER_LLAMA_SERVER || "llama-server";
  const serverBinary = Bun.which(serverName) ??
    die(
      `cannot find llama-server (${serverName}), which grpo runs for its rollouts: install ` +
        "llama.cpp, or set GGUF_TRAINER_LLAMA_SERVER to the binary's path",
    );

  // The sidecar the optimizer block loads must be from the step the weights are
  // from: momentum from another step corrupts the run without an error. Checked
  // before any data or GPU work, because the answer needs only the two headers.
  if (loraRank === 0 && !coldOptimizer && existsSync(`${resumePath}.optstate`)) {
    const head = await readGGUFFileHeader(resumePath).catch(
      unreadable(`cannot read --resume ${resumePath}`),
    );
    const pair = checkOptStatePair(
      resumePath,
      checkpointStep(head),
      await readOptStateStep(`${resumePath}.optstate`),
    );
    if (pair.kind === "refuse") die(pair.message);
    if (pair.kind === "unchecked") console.log(pair.line);
  }

  const input = await inputRows(v.opt("data"), v.opt("source"));
  const loaded = await loadModelFromGGUFFile(resumePath).catch(
    unreadable(`cannot read --resume ${resumePath}`),
  );
  const { model, cfg, tokenizer, arch } = loaded;
  const maxSeq = v.has("max-seq") ? v.num("max-seq") : cfg.maxSeq;
  integer(maxSeq, "max-seq", 2);
  if (maxSeq > cfg.maxSeq) {
    die(`--max-seq ${maxSeq} exceeds the checkpoint context ${cfg.maxSeq}`);
  }
  if (maxNew >= maxSeq) die(`--max-new-tokens ${maxNew} must be smaller than --max-seq ${maxSeq}`);
  const maxPrompt = maxSeq - maxNew;
  const badForModel = lossChunkModelError(lossChunk, cfg.vocabSize, arch.name, model);
  if (badForModel) die(badForModel);

  const templatePath = v.opt("template");
  const chatTemplate = templatePath
    ? await readFileText(templatePath).catch(() => die(`cannot read --template ${templatePath}`))
    : undefined;
  let render = (text: string) => text;
  if (chatTemplate !== undefined) {
    let template: Template;
    try {
      template = new Template(chatTemplate);
    } catch (e) {
      die(`could not parse --template ${templatePath}: ${(e as Error).message}`);
    }
    render = (text) =>
      template.render({
        messages: [{ role: "user", content: text }],
        add_generation_prompt: true,
      });
  }
  const prepared = preparePromptRows(input.rows, input.field, render, tokenizer, maxPrompt);
  if (prepared.trimmed > 0) {
    console.log(
      `Prompts: left-trimmed ${prepared.trimmed} of ${prepared.items.length} rows to fit context`,
    );
  }
  const evalPath = v.opt("eval-data");
  const evalPrepared = evalPath
    ? preparePromptRows(await localRows(evalPath), "prompt", render, tokenizer, maxPrompt)
    : null;
  if (evalPrepared?.trimmed) {
    console.log(
      `Eval prompts: left-trimmed ${evalPrepared.trimmed} of ${evalPrepared.items.length} rows`,
    );
  }
  const name = v.opt("name") ?? "grpo";
  const denominator = prompts * samples * maxNew;
  if (!Number.isSafeInteger(denominator) || denominator < 1) {
    die("prompt/sample/token count is too large");
  }

  let gpu: Awaited<ReturnType<typeof requireGPU>> | null = null;
  let installed = false;
  let lora: ReturnType<typeof applyLora> | null = null;
  let tempDir: string | null = null;
  try {
    gpu = await requireGPU("grpo");
    gpu.install();
    installed = true;
    setCheckpointing(false);
    lora = loraRank > 0 ? applyLora(model, loraRank, loraAlpha, mulberry32(4321)) : null;
    const groups = lora ? lora.groups : model.paramGroups();
    const opt = new MuonGpu(gpu, groups.muon, groups.aux, {
      lr,
      momentum: 0.95,
      aux: { lr: auxLr, weightDecay: 0.0, clip: 1.0 },
    });
    if (lora) {
      console.log(`LoRA: rank ${loraRank}, alpha ${loraAlpha}; optimizer state cold-starts`);
    } else if (!coldOptimizer && existsSync(`${resumePath}.optstate`)) {
      opt.importState(await readOptStateFile(`${resumePath}.optstate`));
      console.log(`Resumed optimizer state from ${resumePath}.optstate`);
    } else if (coldOptimizer) {
      console.log(
        "Optimizer cold-starts: " +
          (v.has("cold-optimizer")
            ? "--cold-optimizer"
            : "a new run (--start-step 0); --no-cold-optimizer inherits the sidecar"),
      );
    } else {
      console.log(`No optimizer state at ${resumePath}.optstate; optimizer cold-starts`);
    }
    // The optimizer uploads its trainable groups. This also uploads frozen base
    // weights under LoRA, which are not in its param groups.
    gpu.uploadParams(model.params());
    const trainable = [...groups.muon, ...groups.aux];

    tempDir = mkdtempSync(join(tmpdir(), "gguf-grpo-"));
    const rolloutPath = join(tempDir, "rollout.gguf");
    const exportWriter = (q: QuantName, atStep: number): GGUFWriter => {
      lora?.merge();
      try {
        return arch.exportGGUF(model, tokenizer.export(), cfg, { quant: q, name, chatTemplate })
          .meta_u32(GRPO_STEP_KEY, atStep);
      } finally {
        lora?.unmerge();
      }
    };
    const rolloutTokens = rolloutTokenizerData(tokenizer);
    const rolloutWriter = (q: QuantName): GGUFWriter => {
      lora?.merge();
      try {
        return arch.exportGGUF(model, rolloutTokens, cfg, { quant: q, name, chatTemplate });
      } finally {
        lora?.unmerge();
      }
    };
    const writeRollout = async () => {
      await writeGGUFFile(rolloutPath, rolloutWriter(quant));
    };
    await writeRollout();
    const engine = new LlamaServerRolloutEngine({
      modelPath: rolloutPath,
      maxSeq,
      eosId: tokenizer.eosId,
      binary: serverBinary,
    });
    const optStatePath = `${outPath}.optstate`;
    const t0 = Date.now();
    let step = startStep;
    let rounds = 0;
    let lastCheckpointStep: number | null = null;
    let lastLoss = 0;

    const saveCheckpoint = async (atStep: number, stopping: boolean, loss: number) => {
      const { bytes, optBytes } = await writeCheckpointTmpShared(
        outPath,
        optStatePath,
        (q) => exportWriter(q, atStep),
        quant,
        lora !== null,
        opt,
        atStep,
      );
      commitCheckpointShared(outPath, optStatePath, lora !== null, () => {
        lastCheckpointStep = atStep;
        const elapsed = (Date.now() - t0) / 1000;
        const rate = (atStep - startStep) / Math.max(elapsed, 1e-9);
        console.log(formatCkptLine({
          step: atStep,
          file: basename(outPath),
          bytes,
          optBytes: lora ? "lora" : optBytes,
          loss,
          rate,
          etaSec: rate > 0 ? (updates - atStep) / rate : Infinity,
          mem: gpu!.residentBytes(),
        }));
        if (stopping && atStep < updates) stop.savedAt = atStep;
      });
    };
    const stopped = async (): Promise<void> => {
      if (!stop.requested) return;
      if (step >= updates) {
        console.log(
          `The run had already reached its last update (${updates}), so it finishes as usual: ` +
            "the final export, then exit 0. A second stop request exits at once.",
        );
        return;
      }
      if (lastCheckpointStep !== step) await saveCheckpoint(step, true, lastLoss);
      else stop.savedAt = step;
      console.log(
        `Stopped on request after update ${step}. Resume with --resume ${outPath} ` +
          `--start-step ${step} and the same --updates.`,
      );
      throw new Error(
        `stopped on request after update ${step} of ${updates}; its checkpoint is saved`,
      );
    };
    const evaluate = async (atStep: number) => {
      if (!evalPrepared) return;
      const groups = await generateRolloutBatch(
        engine,
        evalPrepared.items.map((p) => p.ids),
        1,
        maxNew,
        seed + atStep * 1_000_003 + 7,
        0,
      );
      const rewards: number[] = [];
      for (let i = 0; i < evalPrepared.items.length; i++) {
        const scored = await scoreRolloutGroup(
          evalPrepared.items[i],
          groups[i],
          reward,
          tokenizer,
          zeroOnTruncation,
        );
        rewards.push(...scored.map((x) => x.reward));
      }
      const accuracy = rewards.filter((r) => r > 0).length / rewards.length;
      console.log(
        `  eval @ ${atStep} accuracy ${accuracy.toFixed(3)} reward ${mean(rewards).toFixed(3)} ` +
          `(${rewards.length} prompts)`,
      );
    };

    stop.training = true;
    while (step < updates) {
      await stopped();
      if (rounds >= maxRounds) {
        throw new Error(
          `only ${step} of ${updates} updates had a usable reward signal: check the reward and the task`,
        );
      }
      const round = rounds++;
      const selected = promptOrder(input.rows.length, prompts, step, seed).map((i) =>
        prepared.items[i]
      );
      const rolloutSeed = seed + step * 1_000_003 + round * 1_009;
      const rolloutGroups = await generateRolloutBatch(
        engine,
        selected.map((p) => p.ids),
        samples,
        maxNew,
        rolloutSeed,
        1,
      );
      const all: ScoredCompletion[] = [];
      const usable: ScoredCompletion[] = [];
      let equalCount = 0;
      for (let groupIndex = 0; groupIndex < selected.length; groupIndex++) {
        const group = await scoreRolloutGroup(
          selected[groupIndex],
          rolloutGroups[groupIndex],
          reward,
          tokenizer,
          zeroOnTruncation,
        );
        const stats = groupStats(group.map((x) => x.reward));
        if (stats.equal) equalCount++;
        else {
          for (let i = 0; i < group.length; i++) group[i].advantage = stats.advantages[i];
          usable.push(...group);
        }
        all.push(...group);
      }
      const overall = groupStats(all.map((x) => x.reward));
      const meanLength = mean(all.map((x) => x.sample.ids.length));
      if (usable.length === 0) {
        console.log(
          `  round ${round + 1}/${maxRounds}: no usable reward signal at update ${step + 1}`,
        );
        await stopped();
        continue;
      }
      usable.sort((a, b) => a.sample.ids.length - b.sample.ids.length);
      const differences: number[] = [];
      const losses: Tensor[] = [];
      let firstDisagreement: { rowIndex: number; prompt: string; diff: number } | null = null;
      const updateStart = Date.now();
      for (const record of usable) {
        const fullIds = [...record.prepared.ids, ...record.sample.ids];
        if (fullIds.length > maxSeq) throw new Error("rollout exceeded the training context");
        const inputIds = fullIds.slice(0, -1);
        const targets = completionTargets(record.prepared.ids.length, fullIds);
        let logprobTensor: Tensor;
        let makeLoss: (weights: number[]) => Tensor;
        if (lossChunk > 0) {
          const { hidden, readout } = model.forwardToReadout!(inputIds);
          logprobTensor = fusedTokenLogProbs(hidden, readout, targets, lossChunk);
          makeLoss = (weights) => fusedCrossEntropy(hidden, readout, targets, lossChunk, weights);
        } else {
          const logits = model.forward(inputIds);
          logprobTensor = tokenLogProbs(logits, targets);
          makeLoss = (weights) => crossEntropy(logits, targets, weights);
        }
        const trainLogprobs = await gpu.readValues(logprobTensor);
        const start = record.prepared.ids.length - 1;
        if (trainLogprobs.length !== targets.length) {
          throw new Error("training logprob shape does not match the target rows");
        }
        const weights = new Array<number>(targets.length).fill(0);
        for (let j = 0; j < record.sample.ids.length; j++) {
          const train = trainLogprobs[start + j];
          const rollout = record.sample.logprobs[j];
          if (!Number.isFinite(train) || !Number.isFinite(rollout)) {
            throw new Error("non-finite logprob during rollout parity");
          }
          const diff = Math.abs(train - rollout);
          differences.push(diff);
          if (diff > 0.35 && !firstDisagreement) {
            firstDisagreement = {
              rowIndex: record.prepared.rowIndex,
              prompt: record.prepared.rawPrompt.slice(0, 120).replaceAll("\n", " "),
              diff,
            };
          }
          weights[start + j] = record.advantage * importanceWeight(train, rollout) / denominator;
        }
        const loss = makeLoss(weights);
        backward(loss, 1);
        losses.push(loss);
        await gpu.reclaimStepTransients(losses);
      }
      const parity = parityStats(differences);
      if (parity.mean > 0.35 || parity.p95 > 1.0) {
        const first = firstDisagreement ?? {
          rowIndex: usable[0].prepared.rowIndex,
          prompt: usable[0].prepared.rawPrompt.slice(0, 120).replaceAll("\n", " "),
          diff: Math.max(...differences),
        };
        throw new Error(
          `rollout parity failed: mean absolute log-prob difference ${parity.mean.toFixed(6)}, ` +
            `p95 ${parity.p95.toFixed(6)}; first prompt row ${first.rowIndex} ` +
            `(${first.prompt}) diff ${first.diff.toFixed(6)}`,
        );
      }
      await gpu.sync(losses, trainable);
      let gradSum = 0;
      for (const tensor of trainable) {
        for (const value of tensor.grad) gradSum += value * value;
      }
      const gradNorm = Math.sqrt(gradSum);
      const meanLoss = mean(losses.map((loss) => loss.data[0]));
      opt.recordStep();
      await gpu.sync([]);
      await opt.syncWeightsToHost();
      step++;
      lastLoss = meanLoss;
      await writeRollout();
      await saveCheckpoint(step, stop.requested && step < updates, meanLoss);
      console.log(formatGrpoLine({
        update: step,
        rewardMean: overall.mean,
        rewardStd: overall.std,
        equalFraction: equalCount / selected.length,
        meanCompletionLength: meanLength,
        gradNorm,
        parityMean: parity.mean,
        parityP95: parity.p95,
        seconds: (Date.now() - updateStart) / 1000,
      }));
      await stopped();
      if (evalPrepared && step % evalEvery === 0) await evaluate(step);
      await stopped();
    }
    stop.trainingDone = true;
    if (lastCheckpointStep !== step) {
      await opt.syncWeightsToHost();
      await saveCheckpoint(step, false, lastLoss);
    }
    if (stop.requested) await stopped();
    console.log(
      `=== grpo complete: ${step - startStep} updates in ${
        ((Date.now() - t0) / 1000).toFixed(1)
      }s ===`,
    );
  } finally {
    if (installed) gpu?.uninstall();
    if (lora) clearLora(model);
    if (tempDir) rmSync(tempDir, { recursive: true, force: true });
  }
}

export const grpoCommand: Command = {
  name: "grpo",
  group: "train",
  gpu: true,
  summary: "Improve a checkpoint with rollouts scored by verifiable rewards.",
  details: `Each update samples --samples completions per prompt at temperature 1, top-p 1 and no
repetition penalty. Rewards are centered within each prompt group with Dr. GRPO normalization;
groups with equal rewards are skipped. The training forward uses the sampled token ids, supervises
only completion tokens, and takes one optimizer step per usable update.

Rollouts use llama-server's /completion endpoint with sampled ids and log-probs. Set
GGUF_TRAINER_LLAMA_SERVER to the binary path if llama-server is not on PATH. A temporary GGUF is
exported for each update; --out receives the atomic GGUF and optimizer-state checkpoint pair.

--data is a local JSONL file with a prompt field and optional answer/extra fields. --source instead
takes id:config:field for a Hugging Face dataset. --template renders one user message with
add_generation_prompt true; without it the prompt is raw text. --eval-data holds out local JSONL
prompts and reports accuracy (fraction with reward > 0) and mean reward every --eval-every updates
at temperature 0. Custom rewards use --reward path/to/file.ts:name.

Ctrl+C or GGUF_TRAINER_STOP_FILE finishes the current update, writes a matching checkpoint pair,
prints [ckpt @ N] and exits 2. Resume with --resume <out> --start-step N and the same --updates.
A second request exits at once; a request on the last update finishes with exit 0.

A new run (--start-step 0) cold-starts the optimizer, like finetune: the base checkpoint's
.optstate holds momentum from another objective. A continuation (--start-step above 0) reads the
--resume checkpoint's sidecar. --cold-optimizer / --no-cold-optimizer overrides either.`,
  examples: [
    "grpo --resume instruct.gguf --out rl.gguf --data prompts.jsonl --updates 100 --reward last-number",
    "grpo --resume instruct.gguf --out rl.gguf --source owner/math:default:question --template chat.template.txt --updates 100",
  ],
  flags: [
    {
      name: "resume",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "base or previous GRPO GGUF checkpoint",
    },
    {
      name: "out",
      type: "string",
      placeholder: "PATH",
      path: "file-out",
      required: true,
      describe: "where to write the atomic GGUF and optimizer-state checkpoints",
    },
    {
      name: "data",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe: "local JSONL rows with a prompt field and optional answer/extra fields",
    },
    {
      name: "source",
      type: "string",
      placeholder: "ID:CONFIG:FIELD",
      describe: "Hugging Face prompt dataset instead of --data",
    },
    {
      name: "eval-data",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe: "held-out local JSONL prompts for temperature-0 accuracy reports",
    },
    {
      name: "template",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe: "Jinja chat template to render prompts and embed in exports",
    },
    {
      name: "reward",
      type: "string",
      default: "last-number",
      describe: "built-in last-number/boxed/exact/substring, or path/to/file.ts:name",
      loadsCode: BUILTIN_REWARD_NAMES,
    },
    { name: "prompts", type: "number", default: 16, describe: "prompt rows per update" },
    { name: "samples", type: "number", default: 8, describe: "rollout completions per prompt" },
    {
      name: "max-new-tokens",
      type: "number",
      default: 256,
      describe: "maximum completion tokens per rollout",
    },
    {
      name: "updates",
      type: "number",
      required: true,
      describe: "total optimizer updates to reach, including --start-step",
    },
    { name: "start-step", type: "number", default: 0, describe: "resume the update counter here" },
    {
      name: "max-rounds",
      type: "number",
      describe: "maximum rollout rounds without a usable update (default: 10 x --updates)",
    },
    { name: "seed", type: "number", default: 42, describe: "prompt order and rollout seed" },
    {
      name: "zero-on-truncation",
      type: "boolean",
      default: true,
      describe: "give reward 0 when max-new-tokens is hit without EOS",
    },
    {
      name: "eval-every",
      type: "number",
      default: 1,
      describe: "held-out evaluation cadence in updates",
    },
    {
      name: "max-seq",
      type: "number",
      placeholder: "N",
      describe: "effective context length; cannot exceed the checkpoint context",
    },
    {
      name: "lr",
      type: "number",
      default: 0.001,
      describe: "Muon learning rate; sweep and record it in docs/notes",
    },
    {
      name: "aux-lr",
      type: "number",
      default: 0.003,
      describe: "AdamW learning rate for embeddings, norms and LoRA adapters",
    },
    {
      name: "lora-rank",
      type: "number",
      default: 0,
      describe: "train rank-N LoRA adapters instead of full fine-tuning (0 = full)",
    },
    { name: "lora-alpha", type: "number", default: 16, describe: "LoRA scaling numerator" },
    {
      name: "loss-chunk",
      type: "number",
      default: 0,
      describe: "stream readout+cross-entropy in vocab chunks of N (0 = dense)",
    },
    {
      name: "checkpoint-precision",
      type: "string",
      default: "f32",
      choices: ["f32", "f16"],
      describe: "checkpoint storage precision",
    },
    {
      name: "cold-optimizer",
      type: "boolean",
      describe:
        "ignore the resume checkpoint's .optstate sidecar (default: on at --start-step 0, off for a continuation)",
    },
    {
      name: "name",
      type: "string",
      placeholder: "STR",
      describe: "general.name in exported GGUF checkpoints",
    },
  ],
  run: async (v) => {
    const stop = watchStopRequests(process.env[STOP_FILE_ENV] || undefined);
    try {
      await run(v, stop);
    } finally {
      stop.dispose();
    }
  },
};
