// Deterministic GRPO math and prompt ordering, kept independent of WebGPU and
// llama.cpp so the update contract can be tested without a GPU.

import { mulberry32 } from "../model/autograd.ts";

/** A seeded Fisher-Yates shuffle, returning a new array. */
export function shuffled<T>(items: T[], seed: number): T[] {
  const out = items.slice();
  const rng = mulberry32(seed);
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** The rows for one update, cyclic and dependent only on update number and seed. */
export function promptOrder(
  rowCount: number,
  prompts: number,
  update: number,
  seed: number,
): number[] {
  if (rowCount < 1) throw new Error("GRPO needs at least one prompt row");
  const order = shuffled(Array.from({ length: rowCount }, (_, i) => i), seed);
  return Array.from({ length: prompts }, (_, j) => order[(update * prompts + j) % rowCount]);
}

export interface GroupStats {
  mean: number;
  std: number;
  equal: boolean;
  advantages: number[];
}

/** Dr. GRPO: center by the group mean, with no standard-deviation division. */
export function groupStats(rewards: number[]): GroupStats {
  if (rewards.length === 0) throw new Error("GRPO group has no rewards");
  const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
  const variance = rewards.reduce((a, r) => a + (r - mean) ** 2, 0) / rewards.length;
  const equal = rewards.every((r) => r === rewards[0]);
  return { mean, std: Math.sqrt(variance), equal, advantages: rewards.map((r) => r - mean) };
}

/** Nearest-rank percentile, with the input left untouched. */
export function percentile(values: number[], fraction: number): number {
  if (values.length === 0) throw new Error("percentile needs at least one value");
  if (!(fraction >= 0 && fraction <= 1)) throw new Error(`invalid percentile ${fraction}`);
  const sorted = values.slice().sort((a, b) => a - b);
  const rank = Math.max(1, Math.ceil(fraction * sorted.length));
  return sorted[rank - 1];
}

export function parityStats(differences: number[]): { mean: number; p95: number } {
  if (differences.length === 0) throw new Error("parity needs at least one token difference");
  return {
    mean: differences.reduce((a, b) => a + b, 0) / differences.length,
    p95: percentile(differences, 0.95),
  };
}

/** Detached importance ratio, capped at two as in the GRPO objective. */
export function importanceWeight(trainLogprob: number, rolloutLogprob: number): number {
  return Math.min(Math.exp(trainLogprob - rolloutLogprob), 2);
}

/**
 * Targets for `model.forward(fullIds.slice(0, -1))`. The first completion token
 * is predicted by the last prompt token, so prompt targets start at index
 * promptLength - 1; every earlier target is ignored.
 */
export function completionTargets(promptLength: number, fullIds: number[]): number[] {
  if (promptLength < 1) throw new Error("a GRPO prompt needs at least one token");
  if (fullIds.length <= promptLength) throw new Error("a GRPO completion needs at least one token");
  return fullIds.slice(1).map((id, index) => (index < promptLength - 1 ? -1 : id));
}
