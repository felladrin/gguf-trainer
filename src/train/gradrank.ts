// `--grad-rank`: full-weight fine-tuning whose matrix gradients live in a
// low-rank basis fitted to each projection's input activations.
//
// The host half of the mode: installing the projected set on a model, the
// seeded Omega sketch generator, the Householder QR that turns a sketch into an
// orthonormal basis Q, and the reference math the GPU kernels are held to.
// The device optimizer is src/backend/gradrank-gpu.ts; autograd's `linear`
// consults the map installed here on the reference path and the GPU backend's
// linear backward consults it on the device path.

import {
  mulberry32,
  type ProjectedGrad,
  randn,
  setProjectedGradients,
  type Tensor,
} from "../model/autograd.ts";
import type { LanguageModel } from "../model/arch.ts";

/** One projected matrix: the dense weight, its basis rank, and the shape. */
export interface GradRankProjection {
  weight: Tensor;
  rank: number; // capped to min(outDim, inDim)
  outDim: number;
  inDim: number;
}

export interface GradRankHandle {
  /** Projected matrices in paramGroups().muon order. */
  projections: GradRankProjection[];
  /** Trainable 1-D aux params (norms), which stay on AdamW. */
  auxParams: Tensor[];
  /** Shape the probe keep-list reader expects; muon group is trained by projection. */
  groups: { muon: Tensor[]; aux: Tensor[] };
  requestedRank: number;
  refitEvery: number;
  adapted: number;
  /** Tensors left untrained (embeddings, an untied readout); projections are not counted. */
  frozen: number;
  /** Set when requestedRank exceeded min(out,in) on at least one matrix. */
  capped: { count: number; smallest: number } | null;
  /** One line describing the cap, or null when nothing was capped. */
  capLine: string | null;
}

/** Deterministic seed for one (run seed, projection index, refit number) tuple. */
export function gradRankSeed(seed: number, projIndex: number, refitIndex: number): number {
  let h = seed >>> 0;
  h = Math.imul(h ^ ((projIndex + 1) >>> 0), 0x9e3779b1) >>> 0;
  h = Math.imul(h ^ ((refitIndex + 1) >>> 0), 0x85ebca6b) >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 13;
  return h >>> 0;
}

/** Seeded generator for a projection's refit: Omega first, then the jitter. */
export function gradRankRng(seed: number, projIndex: number, refitIndex: number): () => number {
  return mulberry32(gradRankSeed(seed, projIndex, refitIndex));
}

/** Draw the [rank, tokens] Gaussian sketch matrix from `rng`. */
export function generateOmega(rng: () => number, rank: number, tokens: number): Float32Array {
  const out = new Float32Array(rank * tokens);
  for (let i = 0; i < out.length; i++) out[i] = randn(rng);
  return out;
}

/**
 * Sketch `S += Omega X` on the host: Omega [rank, tokens], X [tokens, inDim],
 * S [rank, inDim], all row-major.
 */
export function sketchAccumulateHost(
  omega: Float32Array,
  x: Float32Array,
  s: Float32Array,
  rank: number,
  inDim: number,
  tokens: number,
): void {
  for (let k = 0; k < rank; k++) {
    const kb = k * tokens;
    const sb = k * inDim;
    for (let t = 0; t < tokens; t++) {
      const o = omega[kb + t];
      const xb = t * inDim;
      for (let i = 0; i < inDim; i++) s[sb + i] += o * x[xb + i];
    }
  }
}

/**
 * Fit an orthonormal basis Q [rank, inDim] (orthonormal rows) from a sketch
 * S [rank, inDim]: add jitter of 1e-3 * mean row norm / sqrt(inDim), take a
 * thin Householder QR of S^T = Q^T R, and negate each column of Q^T whose
 * R diagonal is negative so the basis does not flip between refits.
 */
export function fitBasisHost(
  S: Float32Array,
  rank: number,
  inDim: number,
  rng: () => number,
): Float32Array {
  if (rank <= 0 || rank > inDim) {
    throw new Error(`fitBasis: rank ${rank} must be in [1, ${inDim}]`);
  }
  // The jitter uses the sketch as it was drawn, not the jittered copy.
  let sumNorm = 0;
  for (let k = 0; k < rank; k++) {
    let sq = 0;
    const b = k * inDim;
    for (let i = 0; i < inDim; i++) sq += S[b + i] * S[b + i];
    sumNorm += Math.sqrt(sq);
  }
  const meanRowNorm = sumNorm / rank;
  if (!(meanRowNorm > 0)) {
    throw new Error("fitBasis: input sketch has zero norm, so no basis can be oriented from it");
  }
  const jitter = 1e-3 * meanRowNorm / Math.sqrt(inDim);

  // A = S_jittered^T is [inDim, rank], column-major access as A[i * rank + k].
  const m = inDim;
  const n = rank;
  const A = new Float32Array(m * n);
  for (let k = 0; k < n; k++) {
    for (let i = 0; i < m; i++) {
      A[i * n + k] = S[k * inDim + i] + jitter * randn(rng);
    }
  }

  // Householder QR (thin): reflectors H_0..H_{n-1} and R diagonals.
  const vs: Float32Array[] = [];
  const betas: number[] = [];
  const diag: number[] = [];
  for (let j = 0; j < n; j++) {
    const len = m - j;
    const v = new Float32Array(len);
    let norm = 0;
    for (let i = 0; i < len; i++) {
      const x = A[(j + i) * n + j];
      v[i] = x;
      norm += x * x;
    }
    norm = Math.sqrt(norm);
    const x0 = v[0];
    const alpha = x0 >= 0 ? -norm : norm;
    if (norm === 0) {
      throw new Error(`fitBasis: rank-deficient sketch at column ${j}`);
    }
    v[0] = x0 - alpha;
    let vv = 0;
    for (let i = 0; i < len; i++) vv += v[i] * v[i];
    const beta = vv === 0 ? 0 : 2 / vv;
    vs.push(v);
    betas.push(beta);
    diag.push(alpha);
    // Apply H_j = I - beta v v^T to columns j..n-1 of A.
    for (let c = j; c < n; c++) {
      let dot = 0;
      for (let i = 0; i < len; i++) dot += v[i] * A[(j + i) * n + c];
      const f = beta * dot;
      for (let i = 0; i < len; i++) A[(j + i) * n + c] -= f * v[i];
    }
  }

  // Q_full = H_0 H_1 ... H_{n-1} E, E the first n columns of I_m. Build by
  // applying reflectors to E in reverse order.
  const B = new Float32Array(m * n);
  for (let k = 0; k < n; k++) B[k * n + k] = 1;
  for (let j = n - 1; j >= 0; j--) {
    const v = vs[j];
    const beta = betas[j];
    const len = m - j;
    for (let c = 0; c < n; c++) {
      let dot = 0;
      for (let i = 0; i < len; i++) dot += v[i] * B[(j + i) * n + c];
      const f = beta * dot;
      for (let i = 0; i < len; i++) B[(j + i) * n + c] -= f * v[i];
    }
  }

  // Q [n, m] = (sign(R_jj) * Q_full[:, j])^T per column; rows are orthonormal.
  const Q = new Float32Array(n * m);
  for (let k = 0; k < n; k++) {
    const sign = diag[k] < 0 ? -1 : 1;
    for (let i = 0; i < m; i++) Q[k * m + i] = sign * B[i * n + k];
  }
  return Q;
}

/** Reference projected gradient: G [out, rank] = dW [out, in] * Q^T. */
export function projectGradHost(
  dW: Float32Array,
  outDim: number,
  inDim: number,
  Q: Float32Array,
  rank: number,
): Float32Array {
  const G = new Float32Array(outDim * rank);
  for (let o = 0; o < outDim; o++) {
    const wb = o * inDim;
    for (let k = 0; k < rank; k++) {
      let acc = 0;
      const qb = k * inDim;
      for (let i = 0; i < inDim; i++) acc += dW[wb + i] * Q[qb + i];
      G[o * rank + k] = acc;
    }
  }
  return G;
}

/** Reference momentum carry M <- M (Q_old Q_new^T); M is [out, rank]. */
export function momentumCarryHost(
  M: Float32Array,
  outDim: number,
  rank: number,
  inDim: number,
  Qold: Float32Array,
  Qnew: Float32Array,
): Float32Array {
  const P = new Float32Array(rank * rank);
  for (let a = 0; a < rank; a++) {
    for (let b = 0; b < rank; b++) {
      let acc = 0;
      const ab = a * inDim;
      const bb = b * inDim;
      for (let i = 0; i < inDim; i++) acc += Qold[ab + i] * Qnew[bb + i];
      P[a * rank + b] = acc;
    }
  }
  const out = new Float32Array(outDim * rank);
  for (let o = 0; o < outDim; o++) {
    const mb = o * rank;
    for (let b = 0; b < rank; b++) {
      let acc = 0;
      for (let a = 0; a < rank; a++) acc += M[mb + a] * P[a * rank + b];
      out[mb + b] = acc;
    }
  }
  return out;
}

export interface RowAdamStateOpts {
  outDim: number;
  inDim: number;
  rank: number;
  t: number;
  lr: number;
  clipScale: number;
  beta1?: number;
  beta2?: number;
  eps?: number;
}

/**
 * One projected row-wise Adam step, state half: clip G, update M [out,rank]
 * and v [out] (mean of squared row of G), and write U = -lr*sqrt(in/rank) *
 * mHat / (sqrt(vHat) + eps) for the lift W += U Q.
 */
export function rowAdamStateHost(
  G: Float32Array,
  M: Float32Array,
  v: Float32Array,
  o: RowAdamStateOpts,
): { M: Float32Array; v: Float32Array; U: Float32Array } {
  const b1 = o.beta1 ?? 0.9;
  const b2 = o.beta2 ?? 0.95;
  const eps = o.eps ?? 1e-8;
  const { outDim, inDim, rank, t, lr, clipScale } = o;
  const nextM = new Float32Array(M);
  const nextV = new Float32Array(v);
  const U = new Float32Array(outDim * rank);
  const bc1 = 1 - Math.pow(b1, t);
  const bc2 = 1 - Math.pow(b2, t);
  const factor = lr * Math.sqrt(inDim / rank);
  for (let row = 0; row < outDim; row++) {
    const b = row * rank;
    let sq = 0;
    for (let k = 0; k < rank; k++) {
      const g = G[b + k] * clipScale;
      const m = b1 * nextM[b + k] + (1 - b1) * g;
      nextM[b + k] = m;
      sq += g * g;
    }
    nextV[row] = b2 * nextV[row] + (1 - b2) * (sq / rank);
    const denom = Math.sqrt(nextV[row] / bc2) + eps;
    const fac = -factor / (bc1 * denom);
    for (let k = 0; k < rank; k++) U[b + k] = fac * nextM[b + k];
  }
  return { M: nextM, v: nextV, U };
}

/** Lift update W [out,in] += U [out,rank] * Q [rank,in]. */
export function liftUpdateHost(
  W: Float32Array,
  U: Float32Array,
  Q: Float32Array,
  outDim: number,
  inDim: number,
  rank: number,
): void {
  for (let o = 0; o < outDim; o++) {
    const ub = o * rank;
    const wb = o * inDim;
    for (let k = 0; k < rank; k++) {
      const u = U[ub + k];
      if (u === 0) continue;
      const qb = k * inDim;
      for (let i = 0; i < inDim; i++) W[wb + i] += u * Q[qb + i];
    }
  }
}

/**
 * Install projected gradients on a model: every muon matrix is trained through
 * its rank-capped projected basis, embeddings and the readout stay frozen, and
 * the 1-D aux params (norms) remain trainable on AdamW. The map entries carry
 * host Q/G only when `host` is set (reference path); the GPU optimizer installs
 * device callbacks instead.
 */
export function applyGradRank(
  model: LanguageModel,
  requestedRank: number,
  refitEvery: number,
  opts: { host?: boolean } = {},
): GradRankHandle {
  if (!Number.isInteger(requestedRank) || requestedRank <= 0) {
    throw new Error(`applyGradRank: rank must be a positive integer, got ${requestedRank}`);
  }
  if (!Number.isInteger(refitEvery) || refitEvery <= 0) {
    throw new Error(`applyGradRank: refitEvery must be a positive integer, got ${refitEvery}`);
  }
  const groups = model.paramGroups();
  for (const t of model.params()) t.requiresGrad = false;
  const auxParams = groups.aux.filter((t) => t.shape.length === 1);
  for (const t of auxParams) t.requiresGrad = true;

  const projections: GradRankProjection[] = [];
  const map = new Map<Tensor, ProjectedGrad>();
  let cappedCount = 0;
  let smallest = requestedRank;
  for (const w of groups.muon) {
    if (w.shape.length !== 2) {
      throw new Error(
        `--grad-rank: muon parameter has shape [${w.shape.join(", ")}], expected 2-D`,
      );
    }
    const [outDim, inDim] = w.shape;
    const rank = Math.min(requestedRank, outDim, inDim);
    if (rank < requestedRank) {
      cappedCount++;
      smallest = Math.min(smallest, rank);
    }
    projections.push({ weight: w, rank, outDim, inDim });
    const entry: ProjectedGrad = { rank, inDim, outDim };
    if (opts.host) {
      entry.Q = new Float32Array(rank * inDim);
      entry.G = new Float32Array(outDim * rank);
    }
    map.set(w, entry);
  }
  setProjectedGradients(map);

  const capped = cappedCount > 0 ? { count: cappedCount, smallest } : null;
  const capLine = capped
    ? `Grad rank cap: requested ${requestedRank} exceeds min(out, in) on ${capped.count} of ` +
      `${projections.length} projections, capped to ${capped.smallest}`
    : null;
  return {
    projections,
    auxParams,
    groups: { muon: [], aux: auxParams },
    requestedRank,
    refitEvery,
    adapted: projections.length,
    // Projected matrices have requiresGrad off only so no dense gradient is
    // built; the lift trains them.
    frozen: model.params().length - auxParams.length - projections.length,
    capped,
    capLine,
  };
}

/** Detach the projected map and thaw the model, for tests and reference reuse. */
export function clearGradRank(model: LanguageModel): void {
  setProjectedGradients(new Map());
  for (const t of model.params()) t.requiresGrad = true;
}
