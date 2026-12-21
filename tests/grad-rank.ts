// Host reference checks for --grad-rank: basis fitting, projected gradients,
// momentum carry, row-wise Adam/lift, and the model freeze/cap contract.
// Run:  bun --no-install tests/grad-rank.ts

import { gemma3 } from "../src/arch/gemma3.ts";
import { linear, mulberry32, randn, setProjectedGradients, Tensor } from "../src/model/autograd.ts";
import {
  applyGradRank,
  clearGradRank,
  fitBasisHost,
  generateOmega,
  gradRankRng,
  liftUpdateHost,
  momentumCarryHost,
  projectGradHost,
  rowAdamStateHost,
} from "../src/train/gradrank.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

function close(got: number, want: number, tol: number, msg: string): void {
  if (!(Math.abs(got - want) <= tol)) {
    throw new Error(`${msg}: got ${got}, want ${want} (tol ${tol})`);
  }
}

function throws(fn: () => unknown, msg: string): void {
  let threw = false;
  try {
    fn();
  } catch {
    threw = true;
  }
  if (!threw) throw new Error(`${msg}: did not throw`);
}

/** Backward from a non-scalar output with an explicitly seeded gradient. */
function backwardFrom(out: Tensor, gradOut: Float32Array): void {
  const topo: Tensor[] = [];
  const seen = new Set<Tensor>();
  const build = (t: Tensor) => {
    if (seen.has(t)) return;
    seen.add(t);
    for (const p of t._prev) build(p);
    topo.push(t);
  };
  build(out);
  out.grad.set(gradOut);
  for (let i = topo.length - 1; i >= 0; i--) topo[i]._backward();
}

// QR basis: rows are orthonormal and a repeated seed repeats the basis.
{
  const rng = mulberry32(0x1234);
  const rank = 3, inDim = 7;
  const S = new Float32Array(rank * inDim);
  for (let i = 0; i < S.length; i++) S[i] = randn(rng);
  const q1 = fitBasisHost(S, rank, inDim, mulberry32(99));
  const q2 = fitBasisHost(S, rank, inDim, mulberry32(99));
  for (let i = 0; i < q1.length; i++) close(q1[i], q2[i], 1e-6, "QR determinism");
  for (let a = 0; a < rank; a++) {
    let norm = 0;
    for (let i = 0; i < inDim; i++) norm += q1[a * inDim + i] ** 2;
    close(norm, 1, 2e-4, `Q row ${a} norm`);
    for (let b = a + 1; b < rank; b++) {
      let dot = 0;
      for (let i = 0; i < inDim; i++) dot += q1[a * inDim + i] * q1[b * inDim + i];
      close(dot, 0, 2e-4, `Q rows ${a}/${b} orthogonal`);
    }
  }
  throws(
    () => fitBasisHost(new Float32Array(rank * inDim), rank, inDim, mulberry32(1)),
    "zero sketch",
  );
}

// Projected backward equals dense dW Q^T, leaves the dense weight gradient
// untouched, and leaves dX unchanged. The dense and projected graphs use the
// same input and output-gradient seed.
{
  const rng = mulberry32(0xabcd);
  const T = 4, outDim = 5, inDim = 6, rank = 3;
  const xData = new Float32Array(T * inDim);
  const wData = new Float32Array(outDim * inDim);
  const gradOut = new Float32Array(T * outDim);
  for (let i = 0; i < xData.length; i++) xData[i] = randn(rng) * 0.5;
  for (let i = 0; i < wData.length; i++) wData[i] = randn(rng) * 0.5;
  for (let i = 0; i < gradOut.length; i++) gradOut[i] = randn(rng) * 0.5;
  const qRng = mulberry32(77);
  const S = new Float32Array(rank * inDim);
  for (let i = 0; i < S.length; i++) S[i] = randn(qRng);
  const Q = fitBasisHost(S, rank, inDim, mulberry32(78));

  const xDense = Tensor.zeros([T, inDim], true);
  const wDense = Tensor.zeros([outDim, inDim], true);
  xDense.data.set(xData);
  wDense.data.set(wData);
  const denseOut = linear(xDense, wDense);
  backwardFrom(denseOut, gradOut);
  const denseDW = wDense.grad.slice();
  const denseDX = xDense.grad.slice();
  const expected = projectGradHost(denseDW, outDim, inDim, Q, rank);

  const xProj = Tensor.zeros([T, inDim], true);
  const wProj = Tensor.zeros([outDim, inDim], false);
  xProj.data.set(xData);
  wProj.data.set(wData);
  const G = new Float32Array(outDim * rank);
  setProjectedGradients(new Map([[wProj, { rank, inDim, outDim, Q, G }]]));
  const projectedOut = linear(xProj, wProj);
  backwardFrom(projectedOut, gradOut);
  setProjectedGradients(new Map());
  for (let i = 0; i < G.length; i++) close(G[i], expected[i], 2e-5, `projected G[${i}]`);
  for (let i = 0; i < wProj.grad.length; i++) {
    close(wProj.grad[i], 0, 0, "frozen projected weight grad");
  }
  for (let i = 0; i < denseDX.length; i++) close(xProj.grad[i], denseDX[i], 2e-5, `dX[${i}]`);
}

// Momentum carry with the same basis is the identity, and Omega generation is
// deterministic for a (seed, projection, refit) tuple.
{
  const rng = mulberry32(0x5151);
  const outDim = 4, rank = 3, inDim = 6;
  const M = new Float32Array(outDim * rank);
  const Q = new Float32Array(rank * inDim);
  for (let i = 0; i < M.length; i++) M[i] = randn(rng);
  for (let i = 0; i < Q.length; i++) Q[i] = randn(rng);
  // Orthonormalize Q through the same host fit so the identity has the
  // mathematical precondition, rather than relying on random rows.
  const S = Q.slice();
  const ortho = fitBasisHost(S, rank, inDim, mulberry32(4));
  const carried = momentumCarryHost(M, outDim, rank, inDim, ortho, ortho);
  for (let i = 0; i < M.length; i++) close(carried[i], M[i], 2e-4, `carry identity[${i}]`);
  const a = generateOmega(gradRankRng(123, 2, 5), rank, 4);
  const b = generateOmega(gradRankRng(123, 2, 5), rank, 4);
  for (let i = 0; i < a.length; i++) close(a[i], b[i], 0, "Omega determinism");
}

// Row-wise Adam and lift: with zero state and t=1 the update is the normalized
// clipped gradient, scaled by lr*sqrt(in/rank), and W receives U Q.
{
  const outDim = 2, rank = 2, inDim = 3;
  const G = Float32Array.from([1, -2, 0.5, 4]);
  const M = new Float32Array(outDim * rank);
  const v = new Float32Array(outDim);
  const result = rowAdamStateHost(G, M, v, {
    outDim,
    inDim,
    rank,
    t: 1,
    lr: 0.01,
    clipScale: 0.5,
  });
  for (let i = 0; i < result.U.length; i++) ok(Number.isFinite(result.U[i]), `U[${i}] finite`);
  ok(result.U[0] < 0 && result.U[1] > 0, "Adam descent signs");
  const W = new Float32Array(outDim * inDim);
  const Q = Float32Array.from([1, 0, 0, 0, 1, 0]);
  liftUpdateHost(W, result.U, Q, outDim, inDim, rank);
  for (let o = 0; o < outDim; o++) {
    close(W[o * inDim], result.U[o * rank], 1e-6, `lift row ${o} col 0`);
    close(W[o * inDim + 1], result.U[o * rank + 1], 1e-6, `lift row ${o} col 1`);
    close(W[o * inDim + 2], 0, 1e-6, `lift row ${o} col 2`);
  }
}

// Model installation: cap every matrix to min(out,in), freeze everything except
// 1-D aux norms, and thaw cleanly afterwards.
{
  const model = gemma3.build(gemma3.tinyConfig(16), mulberry32(1234));
  const handle = applyGradRank(model, 100, 8, { host: true });
  ok(handle.projections.length > 0, "tiny model has projections");
  let capped = false;
  for (const p of handle.projections) {
    ok(p.rank <= Math.min(p.outDim, p.inDim), "rank cap");
    if (p.rank < 100) capped = true;
    const entryQ = p.weight;
    ok(entryQ.requiresGrad === false, "projected weight frozen");
  }
  ok(capped && handle.capLine !== null, "cap is reported");
  // The startup line prints `frozen`: projected matrices are trained through the
  // lift, so only the tied embedding/readout counts as untrained here.
  const untrained = model.params().filter((t) =>
    !handle.auxParams.includes(t) && !handle.projections.some((p) => p.weight === t)
  );
  ok(untrained.length === 1, `tiny tied model has one untrained tensor, got ${untrained.length}`);
  ok(handle.frozen === untrained.length, `frozen count ${handle.frozen} is the untrained tensors`);
  for (const t of model.params()) {
    const shouldTrain = handle.auxParams.includes(t);
    ok(t.requiresGrad === shouldTrain, `freeze/thaw contract for ${t.shape.join("x")}`);
    if (shouldTrain) ok(t.shape.length === 1, "only 1-D aux params train");
  }
  clearGradRank(model);
  for (const t of model.params()) ok(t.requiresGrad, "clearGradRank thaws all params");
  throws(() => applyGradRank(model, 0, 8), "zero rank rejected");
  throws(() => applyGradRank(model, 2, 0), "zero refit rejected");
}

console.log("grad-rank: all assertions passed");
