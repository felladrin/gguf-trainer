// `pretrain --dry-run` and `finetune --dry-run`: the checks that would otherwise stop a
// run hours in, run before the model is built or any step runs.
//
// Every line reads `preflight <check>: <PASS|WARN|FAIL|INFO> <detail>`, and a FAIL adds
// `; fix: <what to change>`. A FAIL makes the pass exit 1; a WARN does not. A flag or
// input error found earlier, before the pass starts, stops it with its usual one-line
// error and exit 1, as it would stop the run.

import { readFileSync, statfsSync } from "node:fs";
import { totalmem } from "node:os";
import { dirname, resolve } from "node:path";
import { requireGPU } from "../backend/webgpu.ts";
import { assertCorpusFitsVocab, type TokenSource } from "../data/tokens.ts";
import type { GGUFHeader } from "../gguf/gguf.ts";
import type { Architecture, ModelConfig } from "../model/arch.ts";
import { windowShortfall } from "./trainer.ts";
import {
  type AdapterId,
  parseManifest,
  type RateKey,
  type RunManifest,
  type RunRate,
} from "./manifest.ts";
import {
  type Budget,
  type BudgetLimits,
  type BudgetMeasured,
  type BudgetShape,
  memoryBudget,
} from "./memory-budget.ts";

export type CheckStatus = "PASS" | "WARN" | "FAIL" | "INFO";

export interface Check {
  name: string;
  status: CheckStatus;
  detail: string;
  fix?: string;
}

export function formatCheck(c: Check): string {
  return `preflight ${c.name}: ${c.status} ${c.detail}${c.fix ? `; fix: ${c.fix}` : ""}`;
}

/** GiB from 1 GiB up, MiB below it, so a small shape does not print as 0.0. */
export const formatBytes = (n: number) =>
  n >= 2 ** 30 ? `${(n / 2 ** 30).toFixed(1)} GiB` : `${(n / 2 ** 20).toFixed(1)} MiB`;
const gib = formatBytes;

/**
 * The buffer and memory lines. `budget` is the verdict `bench --suite shapes` reports for
 * the same shape; `pool` is the same budget with the buffer limits lifted, so the memory
 * line still says something when a buffer already fails.
 */
export function memoryChecks(
  budget: Budget,
  pool: Budget,
  o: { measured: boolean; uncounted: string[] },
): Check[] {
  const out: Check[] = [];
  const over = budget.binding && budget.binding.limitName !== "memory" ? budget.binding : null;
  if (over) {
    out.push({
      name: "buffers",
      status: "FAIL",
      detail: `${over.name} needs ${gib(over.bytes)}, over this adapter's ${over.limitName} of ${
        gib(over.limit)
      }`,
      fix: over.name.startsWith("logits chunk")
        ? "a smaller --loss-chunk"
        : over.name.startsWith("logits")
        ? "pass --loss-chunk 8192, or lower --seq-len"
        : over.name.startsWith("readout")
        ? "a smaller --hidden or vocab (--loss-chunk does not shrink the readout weight)"
        : "lower --seq-len",
    });
  } else {
    const largest = budget.buffers[0];
    out.push({
      name: "buffers",
      status: "PASS",
      detail: `the largest single buffer is ${largest.name}, ${gib(largest.bytes)}`,
    });
  }
  // A flag the budget does not model only lowers the real peak, so with one on, an
  // estimate over the pool cannot say the run will fail: it warns instead.
  const high = o.uncounted.length > 0
    ? `; ${o.uncounted.join(" and ")} ${
      o.uncounted.length > 1 ? "are" : "is"
    } not counted, so this is high`
    : "";
  const source = o.measured ? "from the bench report's measured state and activations" : "estimate";
  const peak = `estimated peak ${gib(pool.totalBytes)} (${source}: state ${
    gib(pool.stateBytes)
  }, activations ${gib(pool.activationBytes)})${high}`;
  const limit = pool.binding?.limit ?? 0;
  if (pool.verdict === "does not fit" && !high) {
    out.push({
      name: "memory",
      status: "FAIL",
      detail: `${peak}, over ${gib(limit)} of memory`,
      fix: "add --reclaim or --recompute, or lower --batch or --seq-len",
    });
  } else if (pool.verdict !== "fits") {
    out.push({ name: "memory", status: "WARN", detail: `${peak}, near or over ${gib(limit)}` });
  } else {
    out.push({ name: "memory", status: "PASS", detail: peak });
  }
  return out;
}

/**
 * The most disk one checkpoint pair takes: the GGUF at its precision, and the optimizer
 * sidecar, which holds one f32 moment per Muon parameter and two per AdamW parameter
 * (MuonGpu.exportState), so at most 8 bytes per parameter. A LoRA or --grad-rank run writes
 * no sidecar.
 */
export function checkpointPairBytes(params: number, precision: string, noSidecar: boolean): number {
  return params * (precision === "f16" ? 2 : 4) + (noSidecar ? 0 : params * 8);
}

/** How many step-cadence checkpoints fall in (startStep, steps]. */
export function checkpointCount(startStep: number, steps: number, every: number): number {
  return Math.floor(steps / every) - Math.floor(startStep / every);
}

/**
 * Each checkpoint writes the new pair to temp files beside the old pair, then renames
 * (pretrain's writeCheckpointTmp and commitCheckpoint), so two pairs exist at that moment.
 * --keep-checkpoints also copies the GGUF once per checkpoint.
 */
export function diskCheck(o: {
  dir: string;
  freeBytes: number;
  pairBytes: number;
  keptBytes: number;
}): Check {
  const need = 2 * o.pairBytes + o.keptBytes;
  const kept = o.keptBytes > 0 ? `, ${gib(o.keptBytes)} of it kept checkpoints` : "";
  const detail = `${gib(o.freeBytes)} free in ${o.dir}, checkpoints need up to ${gib(need)}${kept}`;
  return o.freeBytes < need
    ? {
      name: "disk",
      status: "FAIL",
      detail,
      fix: "free space there, or point --out at another disk",
    }
    : { name: "disk", status: "PASS", detail };
}

export function formatDuration(seconds: number): string {
  const d = Math.floor(seconds / 86400);
  const h = Math.floor((seconds % 86400) / 3600);
  const m = Math.round((seconds % 3600) / 60);
  return d > 0 ? `${d}d ${h}h` : h > 0 ? `${h}h ${m}m` : `${Math.max(1, m)}m`;
}

/** The fields of a `bench --suite shapes --json` row this pass reads. */
export interface BenchRow {
  hidden: number;
  layers: number;
  headDim: number;
  vocab: number;
  seqLen: number;
  params: number;
  measured: { tokPerSec: number; stateBytes: number; activationBytesPerToken: number } | null;
}

/**
 * The measured report row for exactly this shape. The parameter count stands in for the
 * fields bench does not vary (architecture, KV heads, FFN width), so a run that changes
 * one of them does not borrow another shape's numbers.
 */
export function findBenchRow(
  report: unknown,
  shape: Omit<BenchRow, "measured">,
): BenchRow | null {
  const rows = (report as { rows?: unknown } | null)?.rows;
  if (!Array.isArray(rows)) {
    throw new Error("it has no rows: is it `bench --suite shapes --json` output?");
  }
  return (rows as BenchRow[]).find((r) =>
    r.measured !== null && r.hidden === shape.hidden && r.layers === shape.layers &&
    r.headDim === shape.headDim && r.vocab === shape.vocab && r.seqLen === shape.seqLen &&
    r.params === shape.params
  ) ?? null;
}

/** What decides a run's speed, as the run records it and the dry run looks it up. */
export function rateKey(
  // oxlint-disable-next-line typescript/no-explicit-any
  arch: Architecture<any>,
  cfg: ModelConfig & { headDim: number },
  o: Pick<
    RateKey,
    "seqLen" | "batch" | "lossChunk" | "reclaim" | "recompute" | "loraRank" | "gradRank"
  >,
): RateKey {
  return {
    arch: arch.name,
    hidden: cfg.hiddenSize,
    layers: cfg.nLayers,
    headDim: cfg.headDim,
    vocab: cfg.vocabSize,
    params: arch.paramCount(cfg),
    seqLen: o.seqLen,
    batch: o.batch,
    lossChunk: o.lossChunk,
    reclaim: o.reclaim,
    recompute: o.recompute,
    loraRank: o.loraRank,
    gradRank: o.gradRank,
  };
}

/**
 * A run's first step compiles the shaders, so a rate measured over a few seconds
 * reads too slow (a 1-step run of a tiny shape: 128 tok/s, where 50 steps gave
 * 6400). A match measured this long wins over a newer, shorter one.
 */
const MIN_RATE_SECONDS = 10;

const KEY_NAMES: Record<keyof RateKey, string> = {
  arch: "--arch",
  hidden: "--hidden",
  layers: "--layers",
  headDim: "--head-dim",
  vocab: "vocab",
  params: "parameter count",
  seqLen: "--seq-len",
  batch: "--batch",
  lossChunk: "--loss-chunk",
  reclaim: "--reclaim",
  recompute: "--recompute",
  loraRank: "--lora-rank",
  gradRank: "--grad-rank",
};
const keyValue = (
  x: string | number | boolean,
) => (typeof x === "boolean" ? (x ? "on" : "off") : x);

export type RunRateMatch =
  | { kind: "match"; manifest: string; rate: RunRate }
  | { kind: "none"; why: string };

/**
 * The newest finished run on this adapter with exactly this key, from the manifests
 * --rate-from names, or why none qualifies. A run on another adapter, or with any key
 * field different, is never used: a wrong rate is worse than none, and the bench row
 * is the fallback.
 */
export function findRunRate(
  manifests: { path: string; manifest: RunManifest }[],
  adapter: AdapterId | null,
  key: RateKey,
  noAdapter = "no adapter opened to compare them with",
): RunRateMatch {
  const runs = manifests.flatMap((m) => m.manifest.runs.map((entry) => ({ path: m.path, entry })));
  const rated = runs
    .filter((r) => r.entry.rate !== undefined)
    // ISO 8601 times in UTC sort as text.
    .sort((a, b) => b.entry.rate!.ended.localeCompare(a.entry.rate!.ended));
  const of = `none of the ${runs.length} run${runs.length === 1 ? "" : "s"} in --rate-from matched`;
  if (manifests.length === 0) return { kind: "none", why: "no --rate-from file could be read" };
  if (adapter === null) {
    return { kind: "none", why: `${of}: ${noAdapter}` };
  }
  // Newest first, so the first of each kind is the one the reason names.
  const matches: { path: string; rate: RunRate }[] = [];
  const otherAdapter: string[] = [];
  const otherKey: string[] = [];
  for (const { path, entry } of rated) {
    const a = entry.machine.adapter;
    if (
      a?.description !== adapter.description || a.vendor !== adapter.vendor ||
      a.architecture !== adapter.architecture
    ) {
      otherAdapter.push(a?.description ?? "none recorded");
      continue;
    }
    const k = entry.rate!.key;
    const diff = (Object.keys(KEY_NAMES) as (keyof RateKey)[]).find((f) => k[f] !== key[f]);
    if (diff === undefined) {
      matches.push({ path, rate: entry.rate! });
      continue;
    }
    otherKey.push(`${KEY_NAMES[diff]} ${keyValue(k[diff])}, this run ${keyValue(key[diff])}`);
  }
  if (matches.length > 0) {
    const steps = (r: RunRate) => r.toStep - r.fromStep;
    // The newest long enough measurement, or else the one over the most steps.
    const best = matches.find((m) => m.rate.seconds >= MIN_RATE_SECONDS) ??
      matches.reduce((a, b) => (steps(b.rate) > steps(a.rate) ? b : a));
    return { kind: "match", manifest: best.path, rate: best.rate };
  }
  const parts = [
    ...(runs.length > rated.length ? [`${runs.length - rated.length} recorded no rate`] : []),
    ...(otherAdapter.length > 0
      ? [`${otherAdapter.length} ran on another adapter (the newest on ${otherAdapter[0]})`]
      : []),
    ...(otherKey.length > 0
      ? [`${otherKey.length} had another shape or flags (the newest: ${otherKey[0]})`]
      : []),
  ];
  return { kind: "none", why: `${of}: ${parts.join("; ")}` };
}

/**
 * The plan line's ETA: at the newest matching finished run's rate, else at the bench
 * row's, else none, saying why. Always labeled an estimate, and always naming its source.
 */
export function planEta(
  tokens: number,
  o: { run: RunRateMatch | null; row: BenchRow | null; benchReport: boolean },
): string {
  if (o.run?.kind === "match") {
    const r = o.run.rate;
    const ended = `${r.ended.slice(0, 16).replace("T", " ")} UTC`;
    return `ETA ${formatDuration(tokens / r.tokensPerSecond)} (estimate, at ` +
      `${r.tokensPerSecond.toFixed(0)} tok/s, measured over ${r.toStep - r.fromStep} step${
        r.toStep - r.fromStep === 1 ? "" : "s"
      } by ` +
      `the run in ${o.run.manifest} that ended ${ended})`;
  }
  const why = o.run ? [o.run.why] : [];
  const rate = o.row?.measured?.tokPerSec;
  if (rate) {
    return [
      `ETA ${formatDuration(tokens / rate)} (estimate, at the bench report's ` +
      `${rate.toFixed(0)} tok/s, measured at batch 1)`,
      ...why,
    ].join("; ");
  }
  if (o.benchReport) why.push("the bench report has no measured row for this shape");
  return why.length > 0 ? `no ETA: ${why.join("; ")}` : "no ETA: no measured rate (pass " +
    "--rate-from with finished runs' <out>.run.json, or --bench-report with " +
    "`bench --suite shapes --json` output)";
}

/**
 * What a `bench --suite shapes --json` report says about the machine that wrote it: the
 * limits and memory size the memory checks need, and the adapter (null in a report from
 * before bench recorded its vendor and architecture).
 */
export function reportMachine(report: unknown): {
  device: string;
  limits: BudgetLimits;
  adapter: AdapterId | null;
} {
  const r = report as {
    device?: unknown;
    adapter?: Partial<AdapterId> | null;
    limits?: { maxStorageBufferBindingSize?: unknown; maxBufferSize?: unknown } | null;
    memoryBytes?: unknown;
  } | null;
  const positive = (x: unknown): x is number => typeof x === "number" && x > 0;
  const binding = r?.limits?.maxStorageBufferBindingSize, buffer = r?.limits?.maxBufferSize;
  if (
    typeof r?.device !== "string" || !positive(binding) || !positive(buffer) ||
    !positive(r.memoryBytes)
  ) {
    throw new Error("it has no device, adapter limits or memory size");
  }
  const a = r.adapter;
  const adapter = typeof a?.description === "string" && typeof a.vendor === "string" &&
      typeof a.architecture === "string"
    ? { description: a.description, vendor: a.vendor, architecture: a.architecture }
    : null;
  return {
    device: r.device,
    limits: {
      maxStorageBufferBindingSize: binding,
      maxBufferSize: buffer,
      memoryBytes: r.memoryBytes,
    },
    adapter,
  };
}

/** The corpus as the run will read it, or the raw text it would tokenize first. */
export type PreflightData =
  | { tokens: TokenSource; path: string; mask: string | undefined }
  // mostTokens: an upper bound on what the run will tokenize, when the caller has one.
  | { pending: string; path: string; mostTokens: number | undefined };

/** pretrain's --inject stream, opened and stamp-checked as --data is. */
export interface PreflightInject {
  tokens: TokenSource;
  path: string;
}

export interface PreflightInput {
  // oxlint-disable-next-line typescript/no-explicit-any
  arch: Architecture<any>;
  cfg: ModelConfig & { nHeads: number; headDim: number; hiddenSize: number; nLayers: number };
  data: PreflightData;
  /** Null without --inject, and while raw --data waits to be tokenized. */
  inject: PreflightInject | null;
  seqLen: number;
  batch: number;
  steps: number;
  startStep: number;
  lossChunk: number;
  reclaim: boolean;
  recompute: boolean;
  loraRank: number;
  /** --grad-rank: projected optimizer state, smaller than the budget counts, and no sidecar. */
  gradRank: number;
  resume: { path: string; head: GGUFHeader; kind: "new" | "continue" } | null;
  outPath: string;
  precision: string;
  keepCheckpoints: boolean;
  checkpointEvery: number;
  benchReport: string | undefined;
  /** --rate-from: run manifests whose finished runs may give the ETA; null when not given. */
  rateFrom: string[] | null;
}

/** Run every check and print one line each. The caller refuses the run if any failed. */
export async function preflight(p: PreflightInput): Promise<Check[]> {
  const checks: Check[] = [];
  const add = (c: Check) => {
    checks.push(c);
    console.log(formatCheck(c));
  };
  const { arch, cfg } = p;
  const params = arch.paramCount(cfg);

  if ("pending" in p.data) {
    const short = p.data.mostTokens === undefined
      ? null
      : windowShortfall(p.data.mostTokens, p.seqLen);
    add(
      short
        ? {
          name: "data",
          status: "FAIL",
          detail: `${p.data.path} is not tokenized yet, and holds at most ${short.detail}`,
          fix: "a larger corpus, or a smaller --seq-len",
        }
        : { name: "data", status: "WARN", detail: p.data.pending },
    );
  } else {
    // The stamp and mask checks ran on the way here; this adds the id scan the run
    // does only after the GPU is requested.
    try {
      assertCorpusFitsVocab(p.data.tokens, cfg.vocabSize, p.data.path);
      const short = windowShortfall(p.data.tokens.length, p.seqLen);
      add(
        short
          ? {
            name: "data",
            status: "FAIL",
            detail: `${p.data.path}: ${short.detail}`,
            fix: short.fix,
          }
          : {
            name: "data",
            status: "PASS",
            detail: `${p.data.path}: ${p.data.tokens.length} tokens, every id under vocab ` +
              `${cfg.vocabSize}, tokenizer stamp matches` +
              (p.data.mask ? `, mask ${p.data.mask} has the same count` : ""),
          },
      );
    } catch (e) {
      add({
        name: "data",
        status: "FAIL",
        detail: (e as Error).message,
        fix: "rebuild the .tokens file with this tokenizer",
      });
    }
  }

  if (p.inject) {
    // The --data rule and words: a stream shorter than one window would never be drawn.
    const { tokens, path } = p.inject;
    try {
      assertCorpusFitsVocab(tokens, cfg.vocabSize, path);
      const short = windowShortfall(tokens.length, p.seqLen, "--inject file");
      add(
        short
          ? {
            name: "inject",
            status: "FAIL",
            detail: `--inject ${path}: ${short.detail}`,
            fix: short.fix,
          }
          : {
            name: "inject",
            status: "PASS",
            detail: `--inject ${path}: ${tokens.length} tokens, every id under vocab ` +
              `${cfg.vocabSize}, tokenizer stamp matches`,
          },
      );
    } catch (e) {
      add({
        name: "inject",
        status: "FAIL",
        detail: (e as Error).message,
        fix: "rebuild the --inject .tokens file with this tokenizer",
      });
    }
  }

  if (p.resume) {
    const mismatch = arch.configMatches(cfg, arch.configFromGGUF(p.resume.head));
    const kind = p.resume.kind === "continue"
      ? "continues its recorded run"
      : "starts a new schedule";
    add(
      mismatch
        ? {
          name: "resume",
          status: "FAIL",
          detail: `--resume config mismatch (${mismatch})`,
          fix: "build the same shape as the checkpoint",
        }
        : { name: "resume", status: "PASS", detail: `${p.resume.path} has this shape; ${kind}` },
    );
  } else if (p.loraRank > 0) {
    add({
      name: "resume",
      status: "FAIL",
      detail: "--lora-rank needs --resume: adapters on a frozen random init learn against noise",
      fix: "pass --resume <base.gguf>, or drop --lora-rank",
    });
  }

  // A bench report was measured on this machine, so its adapter limits, memory size
  // and adapter stand in for the adapter: with one, the pass opens none, and a GPU
  // busy with a training run is not asked for a second device.
  let row: BenchRow | null = null;
  let limits: BudgetLimits | null = null;
  let adapter: AdapterId | null = null;
  let noAdapter = "no adapter opened to compare them with";
  if (p.benchReport) {
    try {
      const report = JSON.parse(readFileSync(p.benchReport, "utf8"));
      row = findBenchRow(report, {
        hidden: cfg.hiddenSize,
        layers: cfg.nLayers,
        headDim: cfg.headDim,
        vocab: cfg.vocabSize,
        seqLen: p.seqLen,
        params,
      });
      const machine = reportMachine(report);
      limits = machine.limits;
      adapter = machine.adapter;
      if (!adapter) {
        noAdapter = "the bench report predates the adapter's vendor and architecture " +
          "(measure this machine again)";
      }
      add({
        name: "adapter",
        status: "INFO",
        detail: `limits and memory from the bench report (${machine.device}); no adapter opened`,
      });
    } catch (e) {
      add({
        name: "bench-report",
        status: "FAIL",
        detail: `cannot use ${p.benchReport}: ${(e as Error).message}`,
        fix: "pass the JSON that `bench --suite shapes --json` prints",
      });
    }
  }

  const manifests: { path: string; manifest: RunManifest }[] = [];
  for (const path of p.rateFrom ?? []) {
    try {
      manifests.push({ path, manifest: parseManifest(readFileSync(path, "utf8"), path) });
    } catch (e) {
      add({
        name: "rate-from",
        status: "FAIL",
        detail: `cannot use ${path}: ${(e as Error).message}`,
        fix: "pass the <out>.run.json files that training runs write",
      });
    }
  }

  if (!p.benchReport) {
    try {
      const gpu = await requireGPU("the preflight");
      limits = {
        maxStorageBufferBindingSize: gpu.caps.maxStorageBufferBindingSize,
        maxBufferSize: gpu.caps.maxBufferSize,
        memoryBytes: totalmem(),
      };
      // As the run's manifest records it (initWebGPU's noteAdapter).
      adapter = {
        description: gpu.adapterName,
        vendor: gpu.caps.vendor,
        architecture: gpu.caps.architecture,
      };
      gpu.destroy();
    } catch (e) {
      add({ name: "adapter", status: "FAIL", detail: (e as Error).message });
    }
  }
  if (limits) {
    // The shape bench measures, so a report row for it gives the same verdict here.
    const shape: BudgetShape = {
      params,
      vocab: cfg.vocabSize,
      hidden: cfg.hiddenSize,
      layers: cfg.nLayers,
      heads: cfg.nHeads,
      seqLen: p.seqLen,
      batch: p.batch,
      lossChunk: p.lossChunk,
      reclaim: p.reclaim,
    };
    let measured: BudgetMeasured = {};
    if (row?.measured) {
      const { stateBytes, activationBytesPerToken } = row.measured;
      measured = { stateBytes, activationBytesPerToken };
    }
    const budget = memoryBudget(shape, limits, measured);
    const lifted = { ...limits, maxStorageBufferBindingSize: Infinity, maxBufferSize: Infinity };
    const uncounted = [
      ...(p.recompute ? ["--recompute"] : []),
      ...(p.loraRank > 0 ? ["--lora-rank"] : []),
      ...(p.gradRank > 0 ? ["--grad-rank"] : []),
    ];
    const pool = memoryBudget(shape, lifted, measured);
    for (const c of memoryChecks(budget, pool, { measured: !!row, uncounted })) add(c);
  }

  const dir = dirname(resolve(p.outPath));
  try {
    const fs = statfsSync(dir);
    const noSidecar = p.loraRank > 0 || p.gradRank > 0;
    const kept = p.keepCheckpoints
      ? checkpointCount(p.startStep, p.steps, p.checkpointEvery) *
        checkpointPairBytes(params, p.precision, true)
      : 0;
    add(diskCheck({
      dir,
      freeBytes: fs.bavail * fs.bsize,
      pairBytes: checkpointPairBytes(params, p.precision, noSidecar),
      keptBytes: kept,
    }));
  } catch (e) {
    add({
      name: "disk",
      status: "FAIL",
      detail: `cannot read ${dir}: ${(e as Error).message}`,
      fix: "create the --out directory first",
    });
  }

  const tokens = (p.steps - p.startStep) * p.batch * p.seqLen;
  const epochs = "tokens" in p.data
    ? `, ${(tokens / p.data.tokens.length).toFixed(2)} epochs of ${p.data.tokens.length}`
    : "";
  const eta = planEta(tokens, {
    run: p.rateFrom === null
      ? null
      : findRunRate(manifests, adapter, rateKey(arch, cfg, p), noAdapter),
    row,
    benchReport: !!p.benchReport,
  });
  add({
    name: "plan",
    status: "INFO",
    detail: `${p.steps - p.startStep} steps x ${p.batch} x ${p.seqLen} = ${tokens} tokens` +
      `${epochs}; ${eta}`,
  });

  return checks;
}
