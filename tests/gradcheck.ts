// Finite-difference gradient check for every autograd op, against the reference
// implementation the GPU kernels are held to. The gate .github/contributing.md
// asks every new op to clear.
//
// For every op: build small random inputs, take loss = sum(r ⊙ f(x)) with fixed
// random weights r, backprop the analytic gradient, then perturb each input
// element by ±ε and compare (f(x+ε) − f(x−ε)) / 2ε against it. A whole-model
// check does the same on sampled Gemma3 parameter elements through the real
// forward + crossEntropy. A negative control with a deliberately wrong backward
// proves the harness actually rejects bad gradients.
//
// Run:  bun tests/gradcheck.ts

import process from "node:process";
import {
  add,
  attention,
  backward,
  checkpoint,
  crossEntropy,
  embedding,
  fusedCrossEntropy,
  fusedTokenLogProbs,
  gelu,
  linear,
  mul,
  mulberry32,
  randn,
  rmsNorm,
  rmsNormHeads,
  rope,
  scale,
  setCheckpointing,
  setLoraAdapters,
  setProjectedGradients,
  silu,
  softCrossEntropy,
  Tensor,
  tokenLogProbs,
} from "../src/model/autograd.ts";
import { ARCHITECTURES } from "../src/model/registry.ts";
import { gemma3, type Gemma3Config, Gemma3Model } from "../src/arch/gemma3.ts";
import { wsdSchedule } from "../src/train/schedule.ts";
import { applyQKClip, qkLogitScale } from "../src/train/qk-clip.ts";
import { loadModelFromGGUF } from "../src/export/load-gguf.ts";
import { readGGUF } from "../src/gguf/gguf.ts";
import { dequantize } from "../src/gguf/quantize.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { Muon } from "../src/train/muon.ts";
import { trainLM } from "../src/train/trainer.ts";
import { diskTokenSource, memTokenSource, tokenBytes, writeTokenFile } from "../src/data/tokens.ts";
import { assistantLossMask, maskedTargets } from "../src/data/chat.ts";
import { f16BitsToF32, f32ToF16Bits } from "../src/gguf/f16.ts";
import { fitBasisHost, momentumCarryHost, projectGradHost } from "../src/train/gradrank.ts";

// Storage is f32, so the finite difference carries ~1e-6 forward-rounding noise;
// ε=1e-2 keeps both that noise (δ/2ε) and the O(ε²) truncation well under tol.
const EPS = 1e-2;
const RTOL = 1.5e-2;
const ATOL = 2e-3;

let failures = 0;

function randTensor(shape: number[], rng: () => number, scale = 0.8): Tensor {
  const t = Tensor.zeros(shape, true);
  for (let i = 0; i < t.data.length; i++) t.data[i] = randn(rng) * scale;
  return t;
}

/** Like autograd.backward() but seeds a full gradient on a non-scalar output. */
function backwardFrom(out: Tensor, gradOut: Float32Array) {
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

function weightedLoss(out: Tensor, r: Float32Array): number {
  let s = 0;
  for (let i = 0; i < out.data.length; i++) s += out.data[i] * r[i];
  return s;
}

interface CheckOpts {
  eps?: number;
  rtol?: number;
  atol?: number;
  /** Check at most this many elements per input (all when omitted). */
  sample?: number;
  /** Expect the check to FAIL (negative control). */
  expectFail?: boolean;
}

/**
 * inputs: leaf tensors whose gradients get verified.
 * fwd: rebuilds the graph from the inputs' current data.
 */
function fdCheck(name: string, inputs: Tensor[], fwd: () => Tensor, o: CheckOpts = {}) {
  const eps = o.eps ?? EPS;
  const rtol = o.rtol ?? RTOL;
  const atol = o.atol ?? ATOL;

  const rngR = mulberry32(0xbeef);
  const out0 = fwd();
  const r = new Float32Array(out0.data.length);
  for (let i = 0; i < r.length; i++) r[i] = out0.data.length === 1 ? 1 : (rngR() * 2 - 1);

  for (const x of inputs) x.zeroGrad();
  backwardFrom(out0, r);
  const analytic = inputs.map((x) => x.grad.slice());

  let maxAbs = 0;
  let maxRel = 0;
  let bad = 0;
  let checked = 0;
  const rngPick = mulberry32(0xcafe);

  for (let k = 0; k < inputs.length; k++) {
    const x = inputs[k];
    let idxs: number[];
    if (o.sample !== undefined && x.data.length > o.sample) {
      const set = new Set<number>();
      while (set.size < o.sample) set.add(Math.floor(rngPick() * x.data.length));
      idxs = [...set];
    } else {
      idxs = [...x.data.length === 0 ? [] : Array(x.data.length).keys()];
    }

    for (const i of idxs) {
      const orig = x.data[i];
      // f32 storage rounds the perturbed values; divide by the step that was
      // actually applied, not by 2ε, to avoid a spurious O(eps_f32/ε) error.
      const xp = Math.fround(orig + eps);
      const xm = Math.fround(orig - eps);
      x.data[i] = xp;
      const lp = weightedLoss(fwd(), r);
      x.data[i] = xm;
      const lm = weightedLoss(fwd(), r);
      x.data[i] = orig;

      const fd = (lp - lm) / (xp - xm);
      const g = analytic[k][i];
      const abs = Math.abs(fd - g);
      const rel = abs / Math.max(Math.abs(fd), Math.abs(g), 1e-12);
      if (abs > maxAbs) maxAbs = abs;
      if (rel > maxRel && abs > atol) maxRel = rel;
      checked++;
      if (abs > atol + rtol * Math.max(Math.abs(fd), Math.abs(g))) {
        bad++;
        if (bad <= 3 && !o.expectFail) {
          console.log(`    MISMATCH ${name} input#${k}[${i}]: analytic=${g} fd=${fd}`);
        }
      }
    }
  }

  const failed = bad > 0;
  const ok = o.expectFail ? failed : !failed;
  if (!ok) failures++;
  const status = ok ? "ok " : "FAIL";
  const note = o.expectFail ? " (negative control: harness must flag this)" : "";
  console.log(
    `  ${status} ${name.padEnd(24)} ${String(checked).padStart(5)} elems  ` +
      `maxAbs=${maxAbs.toExponential(2)}  maxRel=${maxRel.toExponential(2)}${note}`,
  );
}

async function main() {
  console.log("=== finite-difference gradient checks (reference ops) ===\n");
  const rng = mulberry32(1234);

  {
    const a = randTensor([4, 6], rng);
    const b = randTensor([4, 6], rng);
    fdCheck("add", [a, b], () => add(a, b));
  }
  {
    const a = randTensor([4, 6], rng);
    const b = randTensor([4, 6], rng);
    fdCheck("mul", [a, b], () => mul(a, b));
  }
  {
    const x = randTensor([5, 7], rng, 1.5); // wider spread exercises both tails
    fdCheck("silu", [x], () => silu(x));
  }
  {
    const x = randTensor([5, 7], rng, 1.5);
    fdCheck("gelu", [x], () => gelu(x));
  }
  {
    const x = randTensor([4, 6], rng);
    fdCheck("scale", [x], () => scale(x, 2.5));
  }
  {
    const x = randTensor([3, 5], rng);
    const w = randTensor([4, 5], rng);
    fdCheck("linear", [x, w], () => linear(x, w));
  }
  {
    const x = randTensor([4, 6], rng);
    const w = Tensor.zeros([6], true);
    for (let i = 0; i < 6; i++) w.data[i] = 1 + 0.3 * randn(rng); // near init value 1
    fdCheck("rmsNorm", [x, w], () => rmsNorm(x, w, 1e-6));
  }
  {
    const T = 3, H = 2, hd = 4;
    const x = randTensor([T, H * hd], rng);
    const w = Tensor.zeros([hd], true);
    for (let i = 0; i < hd; i++) w.data[i] = 1 + 0.3 * randn(rng);
    fdCheck("rmsNormHeads", [x, w], () => rmsNormHeads(x, w, T, H, hd, 1e-6));
  }
  {
    const w = randTensor([7, 4], rng);
    const ids = [0, 3, 3, 6, 1, 3]; // repeats exercise gradient accumulation
    fdCheck("embedding", [w], () => embedding(w, ids));
  }
  {
    const T = 4, H = 2, hd = 6;
    const x = randTensor([T, H * hd], rng);
    fdCheck("rope", [x], () => rope(x, T, H, hd, 10000));
    fdCheck("rope(posOffset)", [x], () => rope(x, T, H, hd, 10000, 5));
  }
  {
    const T = 5, Hq = 4, Hkv = 2, hd = 6; // GQA group = 2
    const q = randTensor([T, Hq * hd], rng);
    const k = randTensor([T, Hkv * hd], rng);
    const v = randTensor([T, Hkv * hd], rng);
    fdCheck("attention(GQA)", [q, k, v], () => attention(q, k, v, T, Hq, Hkv, hd));
  }
  {
    // Sliding-window attention (Gemma3 SWA layers): window < T so it genuinely
    // restricts each query's key range. Validates the windowed reference backward
    // against finite differences (gpu_parity checks GPU-vs-reference separately).
    const T = 6, Hq = 4, Hkv = 2, hd = 6, W = 3;
    const q = randTensor([T, Hq * hd], rng);
    const k = randTensor([T, Hkv * hd], rng);
    const v = randTensor([T, Hkv * hd], rng);
    fdCheck("attention(SWA)", [q, k, v], () => attention(q, k, v, T, Hq, Hkv, hd, W));
  }
  {
    const T = 4, V = 9;
    const logits = randTensor([T, V], rng);
    const targets = [2, 7, 2, 0];
    fdCheck("crossEntropy", [logits], () => crossEntropy(logits, targets));
  }
  {
    // The policy loss is a weighted sum, not a mean. Include an ignored row,
    // a zero weight and a negative advantage so the gradient cannot pass by
    // accidentally keeping the unweighted denominator.
    const T = 4, V = 9;
    const logits = randTensor([T, V], rng);
    const targets = [2, -1, 5, 0];
    const weights = [0.5, 17, -2, 0];
    fdCheck("crossEntropy (weights)", [logits], () => crossEntropy(logits, targets, weights));
  }
  {
    // LoRA. Four claims: the adapted product is what the factorization says it
    // is, the gradient reaches A and B, the frozen base gets NOTHING (which is
    // what lets the backend skip its gradient buffer entirely), and merging the
    // adapters into the base reproduces the adapted function exactly.
    const T = 4, inDim = 5, outDim = 6, rank = 2, alpha = 4;
    const x = randTensor([T, inDim], rng);
    const w = randTensor([outDim, inDim], rng);
    const a = randTensor([rank, inDim], rng);
    const b = randTensor([outDim, rank], rng);
    const sc = alpha / rank;

    setLoraAdapters(new Map([[w, { a, b, scale: sc }]]));
    fdCheck("lora(linear)", [x, a, b], () => linear(x, w));

    for (const t of [x, w, a, b]) t.zeroGrad();
    w.requiresGrad = false;
    const out = linear(x, w);
    backwardFrom(out, new Float32Array(out.data.length).fill(1));
    let frozen = 0;
    for (const g of w.grad) frozen = Math.max(frozen, Math.abs(g));
    let adapterGrad = 0;
    for (const t of [a, b]) {
      for (const g of t.grad) adapterGrad = Math.max(adapterGrad, Math.abs(g));
    }
    setLoraAdapters(new Map());
    w.requiresGrad = true;

    // Merge: fold B*A*scale into the base and check the plain product agrees.
    const merged = new Float32Array(w.data);
    for (let o = 0; o < outDim; o++) {
      for (let i = 0; i < inDim; i++) {
        let acc = 0;
        for (let r = 0; r < rank; r++) acc += b.data[o * rank + r] * a.data[r * inDim + i];
        merged[o * inDim + i] += sc * acc;
      }
    }
    const wm = new Tensor(merged, [outDim, inDim], true);
    const plain = linear(x, wm);
    let mergeDelta = 0;
    for (let i = 0; i < out.data.length; i++) {
      mergeDelta = Math.max(mergeDelta, Math.abs(out.data[i] - plain.data[i]));
    }

    const ok = frozen === 0 && adapterGrad > 0 && mergeDelta < 1e-5;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"lora freeze + merge".padEnd(24)}        ` +
        `frozen grad=${frozen.toExponential(1)} adapter grad=${
          adapterGrad > 0 ? "nonzero" : "ZERO"
        } ` +
        `merge delta=${mergeDelta.toExponential(2)}`,
    );
  }
  {
    // Projected linear backward is the dense dW times Q^T, with dX unchanged
    // and no dense gradient on the frozen projected weight. The refit carry is
    // the identity when the basis does not change.
    const T = 4, inDim = 5, outDim = 6, rank = 3;
    const xDense = randTensor([T, inDim], rng);
    const wDense = randTensor([outDim, inDim], rng);
    const xProj = randTensor([T, inDim], rng);
    const wProj = Tensor.zeros([outDim, inDim], false);
    xProj.data.set(xDense.data);
    wProj.data.set(wDense.data);
    const gradOut = new Float32Array(T * outDim);
    for (let i = 0; i < gradOut.length; i++) gradOut[i] = randn(rng) * 0.5;
    const denseOut = linear(xDense, wDense);
    backwardFrom(denseOut, gradOut);
    const S = randTensor([rank, inDim], rng).data;
    const Q = fitBasisHost(S, rank, inDim, mulberry32(0x6a));
    const G = new Float32Array(outDim * rank);
    setProjectedGradients(new Map([[wProj, { rank, inDim, outDim, Q, G }]]));
    const projectedOut = linear(xProj, wProj);
    backwardFrom(projectedOut, gradOut);
    setProjectedGradients(new Map());
    const expected = projectGradHost(wDense.grad, outDim, inDim, Q, rank);
    let gradientError = 0, inputError = 0, frozenError = 0;
    for (let i = 0; i < G.length; i++) {
      gradientError = Math.max(gradientError, Math.abs(G[i] - expected[i]));
    }
    for (let i = 0; i < xProj.grad.length; i++) {
      inputError = Math.max(inputError, Math.abs(xProj.grad[i] - xDense.grad[i]));
    }
    for (const g of wProj.grad) frozenError = Math.max(frozenError, Math.abs(g));
    const M = randTensor([outDim, rank], rng).data;
    const carried = momentumCarryHost(M, outDim, rank, inDim, Q, Q);
    let carryError = 0;
    for (let i = 0; i < M.length; i++) {
      carryError = Math.max(carryError, Math.abs(carried[i] - M[i]));
    }
    const ok = gradientError < 1e-4 && inputError < 1e-4 && frozenError === 0 && carryError < 1e-4;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} grad-rank projected gradient + refit identity ` +
        `grad=${gradientError.toExponential(2)} dX=${inputError.toExponential(2)} ` +
        `frozen=${frozenError.toExponential(2)} carry=${carryError.toExponential(2)}`,
    );
  }
  {
    // The loss must stay exact when the target is far behind the maximum. Both
    // The reference losses used to read a normalized probability back and add 1e-12 to it,
    // which clamped every worse prediction at -log(1e-12) = 27.63: a 30-logit
    // gap reported 27.54 and a 90-logit gap still reported 27.63. Both GPU
    // kernels already used the logsumexp form, so this was a silent reference/GPU
    // divergence that only appeared once a model was badly wrong.
    // The target logit is -3, not 0: with a zero target the `- z_target` term
    // contributes nothing and deleting it entirely would still pass. The soft
    // case uses a truncated teacher mass (q = 0.6) for the same reason, so a
    // dropped `q` factor or a mis-grouped `mass * log(s)` cannot hide either.
    // `exact` is the closed form, an oracle independent of the logsumexp the
    // implementations evaluate.
    // Gap 1 is not decoration. `log(Σ exp(z-m))` shrinks out of the comparison as
    // the gap grows: in the f64 this reference computes with it is 1.9184e-13 at
    // gap 30 and exactly 0 from about gap 37, and even gap 10 is worth only
    // 9.3056e-5 against a 1e-4 threshold. So deleting the `log(sum)` term this
    // fix ADDED would pass on gaps 10 to 90 alone, with 7% to spare. At gap 1 it
    // is worth 0.5619, which nothing can hide.
    let worst = 0;
    for (const gap of [1, 10, 30, 60, 90]) {
      const row = [gap, 0, 0, -3];
      const logits = new Tensor(Float32Array.from(row), [1, row.length], true);
      const exact = Math.log(Math.exp(gap) + 2 + Math.exp(-3)) - -3;
      worst = Math.max(worst, Math.abs(crossEntropy(logits, [3]).data[0] - exact));
      const q = 0.6;
      worst = Math.max(worst, Math.abs(softCrossEntropy(logits, [3], [q], 1).data[0] - q * exact));
    }
    const ok = worst < 1e-4;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"CE exact at big gaps".padEnd(24)}        ` +
        `hard and soft, max-to-target gaps to 93  maxAbs=${worst.toExponential(2)}`,
    );
  }
  {
    // A KEPT row that pads. Every zero-weight teacher entry elsewhere in the
    // suite sits in an ignored row, where both implementations return before the
    // loop, so the zero-weight skip itself was never executed by anything. The
    // pad's id points at a -Infinity logit, which is the one input the skip
    // saves: without it the expansion evaluates 0 * Infinity and the whole loss
    // goes NaN.
    const V = 5;
    const logits = new Tensor(Float32Array.from([1, 0, -Infinity, 2, 0]), [1, V], true);
    const l = softCrossEntropy(logits, [3, 0, 2], [0.7, 0.3, 0.0], 3).data[0];
    const ok = Number.isFinite(l);
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"softCE skips a zero pad".padEnd(24)}        ` +
        `kept row, -Infinity at the pad id  loss=${l}`,
    );
  }
  {
    // A loss input that is not the matrix its caller assumes. `const [T, V] =
    // logits.shape` on a 1-D tensor leaves V undefined, so every `id >= V` is
    // false and the range guards silently accept everything.
    //
    // Every case here is built to get PAST the checks that run before the rank
    // one. Measured with assertMatrix disabled, five of the eight refusals were
    // SILENT and three already threw something unhelpful:
    //
    //   crossEntropy [24]        -> NaN
    //   crossEntropy [2,3,4]     -> 0.8006, scored as T=2, V=3
    //   softCrossEntropy [24]    -> NaN
    //   fusedCrossEntropy pair   -> 3.1781, i.e. log(24)
    //   embedding [2,3,4]        -> a row read with stride shape[1]=3
    //   fusedCrossEntropy hidden -> "dim mismatch undefined vs 4"
    //   fusedCrossEntropy w      -> "dim mismatch 4 vs undefined"
    //   embedding [24]           -> "data length 0 != shape 2,"
    //
    // The last three are kept because the message is the deliverable there.
    const V = 6, H = 4;
    const r = mulberry32(0x2b1f);
    const flat = randTensor([V * H], r); // 24 floats, shape [24]
    // Filled, not zeroed: a zero buffer would score log(V) whatever the shape,
    // so it could not show that a 3-D input is read with the wrong extents.
    const cube = randTensor([2, 3, 4], r);
    const mat = randTensor([3, V], r);
    const hid = randTensor([3, H], r);
    const w = randTensor([V, H], r);
    const message = (fn: () => unknown): string => {
      try {
        fn();
        return "";
      } catch (e) {
        return (e as Error).message;
      }
    };
    // T = 24 for a [24] logits, so the count check passes and the id-range
    // clause is what would have to fire. Without assertMatrix it does not: V is
    // undefined, so `id >= V` is false for the 999 too.
    const longTargets = Array.from({ length: 24 }, (_, i) => (i === 0 ? 999 : 0));
    // Teacher arrays of length T*k = 24, so keptTeacherRows gets past its own
    // length check and its id range is the guard that would have to fire.
    const tIds = Array.from({ length: 24 }, (_, i) => (i === 0 ? 999 : 0));
    const tProbs = new Array(24).fill(1);

    const cases: [string, boolean][] = [
      [
        "crossEntropy refuses 1-D logits",
        /^crossEntropy: logits must be 2-D, got \[24\]/.test(
          message(() => crossEntropy(flat, longTargets)),
        ),
      ],
      // Destructured to T=2, V=3, so it scores two rows of three out of a
      // 24-float buffer and returns a plausible 0.8006.
      [
        "crossEntropy refuses 3-D logits",
        /^crossEntropy: logits must be 2-D, got \[2, 3, 4\]/.test(
          message(() => crossEntropy(cube, [0, 1])),
        ),
      ],
      [
        "softCrossEntropy refuses 1-D logits",
        /^softCrossEntropy: logits must be 2-D/.test(
          message(() => softCrossEntropy(flat, tIds, tProbs, 1)),
        ),
      ],
      [
        "fusedCrossEntropy refuses 1-D hidden",
        /^fusedCrossEntropy: hidden must be 2-D/.test(
          message(() => fusedCrossEntropy(flat, w, longTargets, 2)),
        ),
      ],
      [
        "fusedCrossEntropy refuses 1-D w",
        /^fusedCrossEntropy: w must be 2-D/.test(
          message(() => fusedCrossEntropy(hid, flat, [0, 1, 2], 2)),
        ),
      ],
      // Both 1-D: `undefined !== undefined` is false, so the pre-existing dim
      // check passes too, every dot() is zero and the loss comes out log(24).
      // The one fused shape that was silently wrong.
      [
        "fusedCrossEntropy refuses a 1-D pair",
        /^fusedCrossEntropy: hidden must be 2-D/.test(
          message(() => fusedCrossEntropy(flat, flat, new Array(24).fill(0), 2)),
        ),
      ],
      // embedding reads shape[0], so a 1-D table yields V*d and accepts ids past
      // the real vocab; a 3-D one takes V from shape[0] and the row stride from
      // shape[1], so the id passes and the row read is whatever those extents
      // land on.
      [
        "embedding refuses a 1-D table",
        /^embedding: weight must be 2-D/.test(message(() => embedding(flat, [0, 1]))),
      ],
      [
        "embedding refuses a 3-D table",
        /^embedding: weight must be 2-D/.test(message(() => embedding(cube, [0, 1]))),
      ],
      ["a 2-D logits still scores", Number.isFinite(crossEntropy(mat, [0, 1, 2]).data[0])],
      ["a 2-D table still reads", Number.isFinite(embedding(w, [0, 1]).data[0])],
    ];
    const bad = cases.filter(([, ok]) => !ok).map(([name]) => name);
    const ok = bad.length === 0;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"loss input rank".padEnd(24)}        ` +
        `${cases.length} cases${bad.length ? `, failed: ${bad.join(", ")}` : ""}`,
    );
  }
  {
    // Teacher ids outside the vocab. The reference checked these inside its per-row
    // loop and the GPU did not check them at all, which is #61 and the omission
    // a below-dispatch guard invites. Hoisting it also let both copies of the
    // shape guards go: they were duplicated verbatim in the two backends.
    const T = 3, V = 6, k = 2;
    const r = mulberry32(0x51c3);
    const logits = randTensor([T, V], r);
    const probs = [0.6, 0.4, 0.7, 0.3, 0.5, 0.5];
    const message = (fn: () => unknown): string => {
      try {
        fn();
        return "";
      } catch (e) {
        return (e as Error).message;
      }
    };
    const call = (ids: number[], kk = k, q = probs) => () => softCrossEntropy(logits, ids, q, kk);
    const refuses = (ids: number[], pattern: RegExp, kk = k, q = probs) =>
      pattern.test(message(call(ids, kk, q)));
    const range = /^softCrossEntropy: teacher id .* is not an integer in \[0,6\)/;
    const scores = (ids: number[]) => {
      try {
        return Number.isFinite(softCrossEntropy(logits, ids, probs, k).data[0]);
      } catch {
        return false;
      }
    };

    const cases: [string, boolean][] = [
      ["id == V in the first slot", refuses([V, 1, 0, 1, 2, 3], /at slot 0 of row 0/)],
      ["id == V in a later slot", refuses([0, V, 0, 1, 2, 3], /at slot 1 of row 0/)],
      ["id == V in a later row", refuses([0, 1, 0, 1, 2, V], /at slot 1 of row 2/)],
      ["a negative id after the first", refuses([0, -1, 0, 1, 2, 3], range)],
      ["a non-integer id", refuses([0, 1.5, 0, 1, 2, 3], range)],
      ["k < 1", refuses([0, 1], /k must be >= 1/, 0)],
      [
        "a teacher array of the wrong length",
        refuses([0, 1, 2, 3], /teacher arrays must be \[T\*k\]=6/),
      ],
      [
        "a probability array of the wrong length",
        refuses([0, 1, 2, 3, 4, 5], /teacher arrays must be \[T\*k\]=6/, k, [0.5, 0.5]),
      ],
      // Neither forward reads a pad slot, both skipping on q == 0, so nothing
      // would break today. The contract says a pad carries an in-range id, and
      // relaxing the validator to skip zero-probability slots passes every other
      // case here.
      [
        "an out-of-range id at a zero-probability pad",
        refuses([0, V, 0, 1, 2, 3], /at slot 1 of row 0/, k, [0.6, 0.0, 0.7, 0.3, 0.5, 0.5]),
      ],
      // -1 is the marker, not "any negative": uploadU32 turns -2 into a huge id
      // the GPU scores while the reference drops the row.
      ["a -2 in the first slot", refuses([-2, 1, 0, 1, 2, 3], /at slot 0 of row 0/)],
      ["a -0.5 in the first slot", refuses([-0.5, 1, 0, 1, 2, 3], /at slot 0 of row 0/)],
      // The ignore marker is the FIRST id of a row, and the rest of that row is
      // never read, so junk there must not be refused: masked positions are
      // written that way.
      // Wrapped so that a guard which wrongly refuses these reports as a failed
      // case instead of aborting the whole file.
      ["an ignored row's other ids are not checked", scores([-1, 999, 0, 1, 2, 3])],
      ["a valid set still scores", scores([0, 1, 2, 3, 4, 5])],
      // kept == 0, which every case above misses: the smallest they reach is 2.
      // The denominator is clamped to 1 in both bodies, so the mean is 0 rather
      // than 0/0, and `!== 0` catches a dropped clamp because NaN !== 0 is true.
      // This is the only GPU-less coverage the softCrossEntropy clamp has, and
      // CI has no adapter, so `allIgnoredGate` in gpu-parity does not run there.
      // Wrapped like the two above it: a guard that wrongly refused this would
      // report as a failed case rather than aborting the file.
      [
        "every teacher row ignored",
        (() => {
          try {
            return softCrossEntropy(logits, [-1, 0, -1, 0, -1, 0], probs, k).data[0] === 0;
          } catch {
            return false;
          }
        })(),
      ],
    ];
    const bad = cases.filter(([, ok]) => !ok).map(([name]) => name);
    const ok = bad.length === 0;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"teacher id range".padEnd(24)}        ` +
        `V=${V}, k=${k}, ${cases.length} cases${bad.length ? `, failed: ${bad.join(", ")}` : ""}`,
    );
  }
  {
    // An embedding id outside the table. The input-side twin of the target
    // check below, and it fires first when a corpus and a checkpoint disagree
    // about the vocab, because the inputs go through the table before the
    // targets reach the loss. Measured before the guard, at V=4, d=3 with an id
    // of V+2: [NaN, NaN, NaN] on the reference, [0, 0, 0] on the GPU, neither of which
    // stops. There is no ignore marker here, unlike a target: every position of
    // a batch is a real token, so a negative is refused too.
    const V = 6, d = 4;
    const r = mulberry32(0x1d3a);
    const w = randTensor([V, d], r);
    const message = (fn: () => unknown): string => {
      try {
        fn();
        return "";
      } catch (e) {
        return (e as Error).message;
      }
    };
    const range = /is not an integer in \[0,6\)/;
    const refuses = (ids: number[], pattern: RegExp = range) =>
      pattern.test(message(() => embedding(w, ids)));
    const accepts = (ids: number[]) => {
      const out = embedding(w, ids);
      for (let t = 0; t < ids.length; t++) {
        for (let j = 0; j < d; j++) {
          if (out.data[t * d + j] !== w.data[ids[t] * d + j]) return false;
        }
      }
      return true;
    };
    const cases: [string, boolean][] = [
      // The position is asserted on one case, and one bad id sits FIRST. Without
      // either, a loop starting at t = 1 or reporting t + 1 passes everything,
      // and the "position 20 against position 19" argument in
      // docs/correctness.md rests on that number.
      // Anchored on the label too: "embedding:" against "crossEntropy:" is how a
      // reader tells which of the two guards fired, and the ordering argument
      // in docs/correctness.md is quoted from those prefixes.
      [
        "id == V",
        refuses([0, V, 1], /^embedding: id 6 at position 1 is not an integer in \[0,6\)/),
      ],
      ["id == V in the first position", refuses([V, 0, 1])],
      ["id far past V", refuses([0, 1, 999])],
      ["a negative id", refuses([0, -1, 1])],
      ["a non-integer id", refuses([0, 1.5, 1])],
      ["V-1 still reads its row", accepts([0, V - 1, 1])],
      ["a repeated id still reads its row", accepts([2, 2, 0])],
    ];
    const bad = cases.filter(([, ok]) => !ok).map(([name]) => name);
    const ok = bad.length === 0;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"embedding id range".padEnd(24)}        ` +
        `V=${V}, ${cases.length} cases${bad.length ? `, failed: ${bad.join(", ")}` : ""}`,
    );
  }
  {
    // A target outside the vocab. `logits.data[t * V + target]` lands in the
    // NEXT row, so the loss comes back finite and plausible rather than
    // stopping; only the last row reads past the array and gives NaN. The
    // chunked loss is quieter still, since an out-of-range target falls inside
    // no span and leaves tgtLogit at 0. Both refuse it now, through the same
    // helper the GPU backend calls, so the two paths cannot diverge on it.
    const T = 3, H = 4, V = 6;
    // A local seed: drawing from the shared rng would shift every later case's
    // data, so a block added here would silently re-roll the ones below it.
    const r = mulberry32(0x7a46);
    const hid = randTensor([T, H], r);
    const w = randTensor([V, H], r);
    const logits = linear(hid, w);

    const message = (fn: () => unknown): string => {
      try {
        fn();
        return "";
      } catch (e) {
        return (e as Error).message;
      }
    };
    // Every chunk width separately, not one try around the loop: the first width
    // would throw and the rest would never run, which is how a check that fired
    // for only some spans would still look green.
    const refuses = (targets: number[], pattern: RegExp) => {
      let ok = pattern.test(message(() => crossEntropy(logits, targets)));
      for (const chunk of [2, 4, V]) {
        ok = ok && pattern.test(message(() => fusedCrossEntropy(hid, w, targets, chunk)));
      }
      return ok;
    };
    // The oracle is computed here rather than taken from either loss: both draw
    // their denominator from the helper, so comparing them to each other would
    // agree on a wrong kept count.
    const accepts = (targets: number[]) => {
      let total = 0, kept = 0;
      for (let t = 0; t < T; t++) {
        if (targets[t] < 0) continue;
        let mx = -Infinity;
        for (let v = 0; v < V; v++) mx = Math.max(mx, logits.data[t * V + v]);
        let sum = 0;
        for (let v = 0; v < V; v++) sum += Math.exp(logits.data[t * V + v] - mx);
        total += Math.log(sum) + mx - logits.data[t * V + targets[t]];
        kept++;
      }
      const want = total / Math.max(1, kept);
      const d = crossEntropy(logits, targets).data[0];
      const f = fusedCrossEntropy(hid, w, targets, 2).data[0];
      return Math.abs(d - want) < 1e-4 && Math.abs(f - want) < 1e-4;
    };

    const range = /is not -1 \(ignore\) or an integer in \[0,6\)/;
    const cases: [string, boolean][] = [
      ["target == V", refuses([0, V, 1], range)],
      ["target far past V", refuses([0, 1, 999], range)],
      ["target on the last row", refuses([0, 1, V], range)],
      ["a non-integer target", refuses([0, 1.5, 1], range)],
      // -1 is the only ignore marker: uploadU32 turns -2 into 0xfffffffe, a
      // huge target the kernel scores while the reference would skip the row.
      ["a -2 ignore marker", refuses([0, -2, 1], range)],
      ["more targets than rows", refuses([0, 1, 2, 3], /4 targets for 3 logit rows/)],
      ["V-1 still scores", accepts([0, V - 1, 1])],
      ["-1 still means ignore", accepts([0, -1, 1])],
      ["every row ignored", accepts([-1, -1, -1])],
    ];
    const bad = cases.filter(([, ok]) => !ok).map(([name]) => name);
    const ok = bad.length === 0;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"target vocab range".padEnd(24)}        ` +
        `V=${V}, ${cases.length} cases${bad.length ? `, failed: ${bad.join(", ")}` : ""}`,
    );
  }
  {
    // The identity eval-choice depends on: it reads the mean over kept rows and
    // multiplies by that count to recover a summed NLL. That only survives the
    // chunked path if both denominators are the same count, so pin it on the
    // shape eval-choice actually builds, an ignored context prefix followed by
    // the scored choice tokens.
    const T = 7, H = 5, V = 23;
    const hid = randTensor([T, H], rng);
    const w = randTensor([V, H], rng);
    const targets = [-1, -1, -1, 4, 9, 2, 17];
    const kept = targets.filter((t) => t >= 0).length;

    // The reference is computed here, not taken from either implementation:
    // multiplying both sides by the same `kept` would cancel it, and a change
    // that moved BOTH to a different denominator would pass while every
    // eval-choice score shifted.
    const logits = linear(hid, w);
    let expected = 0;
    for (let t = 0; t < T; t++) {
      if (targets[t] < 0) continue;
      let mx = -Infinity;
      for (let v = 0; v < V; v++) mx = Math.max(mx, logits.data[t * V + v]);
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits.data[t * V + v] - mx);
      expected += Math.log(sum) + mx - logits.data[t * V + targets[t]];
    }

    let worst = Math.abs(crossEntropy(logits, targets).data[0] * kept - expected);
    for (const chunk of [4, 8, 100]) {
      const fused = fusedCrossEntropy(hid, w, targets, chunk).data[0] * kept;
      worst = Math.max(worst, Math.abs(fused - expected));
    }
    const ok = worst < 1e-4;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"chunked summed NLL".padEnd(24)}        ` +
        `mean*kept == summed NLL, ${kept} kept of ${T}  maxAbs=${worst.toExponential(2)}`,
    );
  }
  {
    // The same identity for the soft-target loss, and it exists because #93 took
    // the kept-row count away from both implementations and gave them one shared
    // source. That is the right shape, and it costs the weak cross-check the old
    // arrangement had: two independently written counts compared through a
    // parity case are unlikely to be identically wrong, while one count feeding
    // both scales the reference and GPU losses together and the parity cases stay
    // green. Every other softCE test is blind to it: the parity cases share the
    // count, the finite-difference check scales with it, and the two single-row
    // cases have T === kept.
    //
    // So the oracle is computed here and `kept` is written out as a literal
    // rather than derived, which is what makes this fail when the helper counts
    // the ignored row (or returns T) and pass otherwise.
    // Its own seed rather than the shared `rng`: drawing T*V from that stream
    // would shift every case below this one onto different inputs, and a new
    // test should not quietly re-roll the ones it was inserted above.
    const T = 4, V = 9, K = 2;
    const logits = randTensor([T, V], mulberry32(0x5f7a));
    const ids = [1, 4, -1, 0, 7, 2, 3, 3];
    const q = [0.6, 0.3, 0.0, 0.0, 0.5, 0.2, 0.25, 0.25];
    const kept = 3; // rows 0, 2 and 3; row 1 carries the -1 marker

    let expected = 0;
    for (let t = 0; t < T; t++) {
      if (ids[t * K] < 0) continue;
      let mx = -Infinity;
      for (let v = 0; v < V; v++) mx = Math.max(mx, logits.data[t * V + v]);
      let sum = 0;
      for (let v = 0; v < V; v++) sum += Math.exp(logits.data[t * V + v] - mx);
      for (let j = 0; j < K; j++) {
        const weight = q[t * K + j];
        if (weight === 0) continue;
        expected += weight * (Math.log(sum) + mx - logits.data[t * V + ids[t * K + j]]);
      }
    }

    const worst = Math.abs(softCrossEntropy(logits, ids, q, K).data[0] * kept - expected);
    const ok = worst < 1e-4;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"softCE summed NLL".padEnd(24)}        ` +
        `mean*kept == summed weighted NLL, ${kept} kept of ${T}  maxAbs=${worst.toExponential(2)}`,
    );
  }
  {
    // Activation recomputation. Two claims, and the second is the one that
    // matters: the analytic gradient still matches finite differences THROUGH a
    // recompute boundary, and enabling it changes nothing. The recompute is a
    // deterministic replay of the same ops on the same inputs, so "nothing"
    // means bit-exact, not merely within tolerance.
    const T = 4, H = 5;
    const x = randTensor([T, H], rng);
    const w1 = randTensor([H, H], rng);
    const w2 = randTensor([H, H], rng);
    const block = () => silu(linear(linear(x, w1), w2));

    setCheckpointing(true);
    fdCheck("checkpoint(block)", [x, w1, w2], () => checkpoint([x], block));
    setCheckpointing(false);

    const grads = (on: boolean) => {
      setCheckpointing(on);
      for (const t of [x, w1, w2]) t.zeroGrad();
      const out = checkpoint([x], block);
      backwardFrom(out, new Float32Array(out.data.length).fill(1));
      setCheckpointing(false);
      return [x, w1, w2].map((t) => t.grad.slice());
    };
    const gOff = grads(false), gOn = grads(true);
    let worst = 0;
    for (let k = 0; k < gOff.length; k++) {
      for (let i = 0; i < gOff[k].length; i++) {
        worst = Math.max(worst, Math.abs(gOff[k][i] - gOn[k][i]));
      }
    }
    const exact = worst === 0;
    if (!exact) failures++;
    console.log(
      `  ${exact ? "ok " : "FAIL"} ${"checkpoint == off".padEnd(24)}        bit-exact grads  ` +
        `maxAbs=${worst.toExponential(2)}`,
    );

    // The input contract, which is the one way to get a wrong gradient here and
    // still see a normal-looking loss curve: a block that reads a computed
    // tensor built outside it would run that tensor's backward once per block.
    setCheckpointing(true);
    const shared = linear(x, w1);
    const threw = (f: () => void) => {
      try {
        f();
        return false;
      } catch {
        return true;
      }
    };
    const caughtShared = threw(() => checkpoint([x], () => add(silu(linear(x, w1)), shared)));
    const caughtIdentity = threw(() => checkpoint([x], () => x));
    const allowed = !threw(() => checkpoint([x, shared], () => add(silu(linear(x, w1)), shared)));
    setCheckpointing(false);
    const guarded = caughtShared && caughtIdentity && allowed;
    if (!guarded) failures++;
    console.log(
      `  ${guarded ? "ok " : "FAIL"} ${"checkpoint input guard".padEnd(24)}        ` +
        `shared=${caughtShared} identity=${caughtIdentity} declared-ok=${allowed}`,
    );
  }
  {
    // Fused readout + chunked cross-entropy. Both inputs are differentiated,
    // and the chunk widths cover the three cases the vocab loop can hit: a
    // ragged final chunk, an exact split, and a single chunk wider than the
    // vocab. Row 1's target is -1 (ignored), so the ignore-index path is inside
    // the checked graph rather than beside it.
    const T = 4, H = 3, V = 9;
    const targets = [2, -1, 5, 0];
    for (const chunk of [4, 3, 20]) {
      const hidden = randTensor([T, H], rng);
      const w = randTensor([V, H], rng);
      fdCheck(
        `fusedCrossEntropy(chunk=${chunk})`,
        [hidden, w],
        () => fusedCrossEntropy(hidden, w, targets, chunk),
      );
    }
  }
  {
    // Weighted fused loss: same ignored-row and signed-weight coverage through
    // every chunk layout, including a ragged final span.
    const T = 4, H = 3, V = 9;
    const targets = [2, -1, 5, 0];
    const weights = [0.5, 17, -2, 0];
    for (const chunk of [4, 3, 20]) {
      const hidden = randTensor([T, H], rng);
      const w = randTensor([V, H], rng);
      fdCheck(
        `fusedCrossEntropy weighted(chunk=${chunk})`,
        [hidden, w],
        () => fusedCrossEntropy(hidden, w, targets, chunk, weights),
      );
    }
  }
  {
    // Per-token log-probs are forward-only values, so check them against an
    // independent one-row cross-entropy oracle rather than finite differences.
    const T = 4, H = 3, V = 9;
    const targets = [2, -1, 5, 0];
    const hidden = randTensor([T, H], rng);
    const w = randTensor([V, H], rng);
    const dense = tokenLogProbs(linear(hidden, w), targets);
    const fused = fusedTokenLogProbs(hidden, w, targets, 4);
    let worst = 0;
    for (let t = 0; t < T; t++) {
      const row = new Tensor(linear(hidden, w).data.slice(t * V, (t + 1) * V), [1, V]);
      const nll = targets[t] < 0 ? 0 : crossEntropy(row, [targets[t]]).data[0];
      const expected = targets[t] < 0 ? 0 : -nll;
      worst = Math.max(
        worst,
        Math.abs(dense.data[t] - expected),
        Math.abs(fused.data[t] - expected),
      );
    }
    const ok = worst <= 1e-5 && dense.data[1] === 0 && fused.data[1] === 0;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"tokenLogProbs oracle".padEnd(24)}        ` +
        `dense+fused maxAbs=${worst.toExponential(2)}`,
    );
  }
  {
    // Chunking must not change the answer: same inputs, dense vs fused, both
    // directions. A gradcheck alone would pass on a self-consistent but wrong
    // loss, so this pins the fused path to the dense one it replaces.
    const T = 5, H = 4, V = 11;
    const targets = [3, -1, 0, 10, 7];
    const mk = () => {
      const r = mulberry32(0x5eed);
      return { h: randTensor([T, H], r), w: randTensor([V, H], r) };
    };
    const a = mk(), b = mk();
    const dense = crossEntropy(linear(a.h, a.w), targets);
    backwardFrom(dense, new Float32Array([1]));
    const fused = fusedCrossEntropy(b.h, b.w, targets, 4);
    backwardFrom(fused, new Float32Array([1]));
    let worst = Math.abs(dense.data[0] - fused.data[0]);
    for (let i = 0; i < a.h.grad.length; i++) {
      worst = Math.max(worst, Math.abs(a.h.grad[i] - b.h.grad[i]));
    }
    for (let i = 0; i < a.w.grad.length; i++) {
      worst = Math.max(worst, Math.abs(a.w.grad[i] - b.w.grad[i]));
    }
    const ok = worst <= 1e-5;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} ${"fusedCE == dense".padEnd(24)}        loss+both grads  ` +
        `maxAbs=${worst.toExponential(2)}`,
    );
  }
  {
    // Soft-target CE (Phase B KL anchor). Three shapes in one graph: a
    // normalized teacher row (mass 1), a truncated top-k row (mass < 1, where
    // the gradient is S·p − q rather than p − q), and an ignored row (first id
    // -1: no loss, no gradient, out of the mean).
    const T = 4, V = 9, K = 3;
    const logits = randTensor([T, V], rng);
    const ids = [
      1,
      4,
      8, // normalized
      0,
      3,
      5, // truncated
      -1,
      0,
      0, // ignored
      2,
      2,
      7, // duplicate id: the two −q writes must both land
    ];
    const q = [
      0.5,
      0.3,
      0.2,
      0.4,
      0.2,
      0.1,
      0.0,
      0.0,
      0.0,
      0.25,
      0.25,
      0.5,
    ];
    fdCheck("softCrossEntropy", [logits], () => softCrossEntropy(logits, ids, q, K));
  }

  // Whole model, once per REGISTERED ARCHITECTURE: adding an architecture to the
  // registry automatically puts its forward pass under finite-difference check.
  for (const arch of ARCHITECTURES) {
    const cfg = arch.tinyConfig(13);
    const model = arch.build(cfg, mulberry32(99));
    const ids = [1, 5, 2, 9, 5];
    const targets = [5, 2, 9, 5, 12];

    // Per-element FD needs the perturbation to be small *relative to the
    // weights*; at the real 0.02 embedding init, ε=1e-2 is a ~50% perturbation
    // of an 8-wide RMSNorm'd row and curvature dominates the difference
    // quotient. So check per-element grads at O(1) parameter scale (same graph,
    // same code paths), then separately check the true init below.
    const rescale = mulberry32(4321);
    for (const p of model.params()) {
      const isNorm = p.shape.length === 1;
      for (let i = 0; i < p.data.length; i++) {
        p.data[i] = isNorm ? 1 + 0.2 * randn(rescale) : 0.5 * randn(rescale);
      }
    }
    fdCheck(
      `${arch.name} full model`,
      model.params(),
      () => crossEntropy(model.forward(ids), targets),
      { sample: 6, rtol: 2e-2, atol: 3e-3 },
    );

    // Directional derivative at the *real* init scale: perturb all parameters
    // along a random unit direction d and compare (L(θ+εd) − L(θ−εd)) / 2ε to
    // ⟨∇L, d⟩. The aggregate stays in the linear regime even for 0.02-scale
    // weights, and it exercises graph-level wiring (tied embeddings, fan-out).
    const fresh = arch.build(cfg, mulberry32(99));
    const params = fresh.params();
    const lossOf = () => crossEntropy(fresh.forward(ids), targets);
    for (const p of params) p.zeroGrad();
    backward(lossOf(), 1);
    const dirRng = mulberry32(777);
    let dirFails = 0;
    for (let trial = 0; trial < 4; trial++) {
      const dirs = params.map((p) => {
        const d = new Float32Array(p.size);
        for (let i = 0; i < d.length; i++) d[i] = randn(dirRng);
        return d;
      });
      let norm = 0;
      for (const d of dirs) for (let i = 0; i < d.length; i++) norm += d[i] * d[i];
      norm = Math.sqrt(norm);
      const eps = 2e-3;
      let dot = 0;
      for (let k = 0; k < params.length; k++) {
        for (let i = 0; i < dirs[k].length; i++) {
          dirs[k][i] /= norm;
          dot += params[k].grad[i] * dirs[k][i];
        }
      }
      const saved = params.map((p) => p.data.slice());
      const evalAt = (sign: number) => {
        for (let k = 0; k < params.length; k++) {
          for (let i = 0; i < params[k].size; i++) {
            params[k].data[i] = saved[k][i] + sign * eps * dirs[k][i];
          }
        }
        return lossOf().data[0];
      };
      const lp = evalAt(1);
      const lm = evalAt(-1);
      for (let k = 0; k < params.length; k++) params[k].data.set(saved[k]);
      const fd = (lp - lm) / (2 * eps);
      const rel = Math.abs(fd - dot) / Math.max(Math.abs(fd), Math.abs(dot), 1e-12);
      if (rel > 5e-2 && Math.abs(fd - dot) > 1e-3) dirFails++;
    }
    if (dirFails > 0) failures++;
    console.log(
      `  ${dirFails === 0 ? "ok " : "FAIL"} ${arch.name} @ real init (directional, 4 trials)`,
    );
  }

  // Negative control: a silu whose backward drops the x·σ'(x) term. The harness
  // is only trusted if it catches this.
  {
    const brokenSilu = (x: Tensor): Tensor => {
      const out = Tensor.zeros(x.shape);
      const sig = new Float32Array(x.data.length);
      for (let i = 0; i < x.data.length; i++) {
        const s = 1 / (1 + Math.exp(-x.data[i]));
        sig[i] = s;
        out.data[i] = x.data[i] * s;
      }
      out._prev = [x];
      out._backward = () => {
        for (let i = 0; i < x.data.length; i++) x.grad[i] += out.grad[i] * sig[i];
      };
      return out;
    };
    const x = randTensor([5, 7], rng, 1.5);
    fdCheck("broken silu", [x], () => brokenSilu(x), { expectFail: true });
  }

  // backward() itself: the seed argument must scale leaf grads linearly.
  {
    const x = randTensor([3, 4], rng);
    const w = randTensor([2, 4], rng);
    const loss = crossEntropy(linear(x, w), [1, 0, 1]);
    backward(loss, 0.5);
    const half = w.grad.slice();
    x.zeroGrad();
    w.zeroGrad();
    const loss2 = crossEntropy(linear(x, w), [1, 0, 1]);
    backward(loss2, 1);
    let ok = true;
    for (let i = 0; i < half.length; i++) {
      if (Math.abs(half[i] * 2 - w.grad[i]) > 1e-6 + 1e-4 * Math.abs(w.grad[i])) ok = false;
    }
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} backward(seed) scales leaf grads linearly`);
  }

  // WSD schedule shape (pure host math, no backend): warmup ramp, stable plateau,
  // linear cooldown to the floor. Guards the phase boundaries that the GPU/reference
  // trajectory parity in gpu-parity.ts then exercises end-to-end.
  {
    const s = wsdSchedule({ warmupSteps: 4, stableSteps: 3, cooldownSteps: 4, minScale: 0.1 });
    const got = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11].map(s);
    // warmup (step+1)/4: .25 .5 .75 1 | stable: 1 1 1 | cooldown 1->0.1 over 4:
    // 1-.9*(k/4) for k=1..4 => .775 .55 .325 .1 | past schedule: .1
    const want = [0.25, 0.5, 0.75, 1, 1, 1, 1, 0.775, 0.55, 0.325, 0.1, 0.1];
    let ok = got.length === want.length;
    for (let i = 0; i < want.length; i++) if (Math.abs(got[i] - want[i]) > 1e-6) ok = false;
    // Edge cases: no warmup starts at 1; no cooldown holds 1 then drops to floor.
    const noWarm = wsdSchedule({ warmupSteps: 0, stableSteps: 2, cooldownSteps: 2 });
    if (noWarm(0) !== 1) ok = false;
    const noCool = wsdSchedule({ warmupSteps: 0, stableSteps: 2, cooldownSteps: 0, minScale: 0 });
    if (noCool(1) !== 1 || noCool(2) !== 0) ok = false;
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} WSD schedule shape (warmup/stable/cooldown)`);
  }

  // MuonClip / QK-logit clip (pure host math, no backend): capping the per-layer
  // logit-scale proxy at tau by rescaling qNorm/kNorm. Verifies the proxy math,
  // that clipping lands exactly on tau, symmetric q/k scaling, and no-op below.
  {
    const cfg: Gemma3Config = {
      arch: "gemma3",
      vocabSize: 13,
      hiddenSize: 8,
      nLayers: 2,
      nHeads: 2,
      nKVHeads: 1,
      headDim: 4,
      ffnDim: 16,
      ropeBase: 1_000_000,
      ropeBaseLocal: 10_000,
      rmsEps: 1e-6,
      maxSeq: 16,
      tieEmbeddings: true,
      slidingWindow: 16,
      swaPattern: 2,
    };
    const model = new Gemma3Model(cfg, mulberry32(99));
    let ok = true;
    // At init qNorm=kNorm=ones -> proxy = (1/sqrt(hd))*sqrt(hd) = 1. tau=0.5 clips.
    if (
      Math.abs(qkLogitScale(model.layers[0].qNorm.data, model.layers[0].kNorm.data, 4) - 1) > 1e-6
    ) {
      ok = false;
    }
    // Inflate layer 0's norms so its proxy is well above tau; leave layer 1 at 1.
    for (let d = 0; d < 4; d++) {
      model.layers[0].qNorm.data[d] = 3;
      model.layers[0].kNorm.data[d] = 2;
    }
    const before = qkLogitScale(model.layers[0].qNorm.data, model.layers[0].kNorm.data, 4); // 6
    const tau = 0.5;
    const qBefore = model.layers[0].qNorm.data.slice();
    const kBefore = model.layers[0].kNorm.data.slice();
    const clipped = applyQKClip(model, tau);
    if (clipped !== 2) ok = false; // both layers exceed 0.5 (layer1 proxy=1)
    const after = qkLogitScale(model.layers[0].qNorm.data, model.layers[0].kNorm.data, 4);
    if (Math.abs(after - tau) > 1e-6) ok = false; // lands exactly on tau
    const f = Math.sqrt(tau / before);
    for (let d = 0; d < 4; d++) {
      if (Math.abs(model.layers[0].qNorm.data[d] - qBefore[d] * f) > 1e-6) ok = false;
      if (Math.abs(model.layers[0].kNorm.data[d] - kBefore[d] * f) > 1e-6) ok = false;
    }
    // Re-clipping is now a no-op (already at tau, within fp): proxy stays <= tau.
    applyQKClip(model, tau);
    if (qkLogitScale(model.layers[0].qNorm.data, model.layers[0].kNorm.data, 4) > tau + 1e-6) {
      ok = false;
    }
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} MuonClip / QK-logit clip (proxy, cap-at-tau, symmetric)`);
  }

  // GGUF checkpoint round-trip: export a model+tokenizer, load it back with
  // loadModelFromGGUF, and confirm config, tokenizer, weights, and the actual
  // forward logits all survive. This is the resume path the curriculum stages
  // chain through. f32 is bit-exact; q8_0 is lossy so its weights (and logits)
  // are checked within quant tolerance. Inner dims are multiples of 32 so q8_0
  // stores without the f16 fallback: exercising the loader's dequant path.
  {
    const tok = new BPETokenizer();
    tok.train("the cat sat on the mat. the dog ran to the cat and the ball.".repeat(6), 300);
    const cfg: Gemma3Config = {
      arch: "gemma3",
      vocabSize: tok.vocabSize,
      hiddenSize: 32,
      nLayers: 2,
      nHeads: 1,
      nKVHeads: 1,
      headDim: 32,
      ffnDim: 64,
      ropeBase: 1_000_000,
      ropeBaseLocal: 10_000,
      rmsEps: 1e-6,
      maxSeq: 32,
      tieEmbeddings: true,
      slidingWindow: 16,
      swaPattern: 2,
    };
    const model = new Gemma3Model(cfg, mulberry32(77));
    const ids = tok.encode("the cat sat").slice(0, 6);
    const refLogits = model.forward(ids).data.slice();
    const refParams = model.params().map((p) => p.data.slice());

    let ok = true;
    for (const [quant, wtol, ltol] of [["f32", 0, 0], ["q8_0", 0.05, 0.05]] as const) {
      const bytes = gemma3.exportGGUF(model, tok.export(), cfg, { quant }).build();
      const { model: m2, cfg: loaded, tokenizer: tok2 } = loadModelFromGGUF(bytes);
      const cfg2 = loaded as Gemma3Config;

      // Config round-trips: integer/bool fields exactly; rmsEps and the two RoPE
      // bases are stored as f32 metadata, so they match only to f32 precision.
      const floatKeys = new Set<keyof Gemma3Config>(["rmsEps", "ropeBase", "ropeBaseLocal"]);
      for (const k of Object.keys(cfg) as (keyof Gemma3Config)[]) {
        const a: unknown = cfg2[k], b: unknown = cfg[k];
        const bad = floatKeys.has(k)
          ? Math.abs(Number(a) - Number(b)) > 1e-6 * Math.abs(Number(b))
          : a !== b;
        if (bad) {
          console.log(`    cfg mismatch ${k}: ${a} != ${b}`);
          ok = false;
        }
      }
      // Tokenizer round-trips (same ids, decode inverts).
      const s = "the dog ran";
      if (tok2.encode(s).join(",") !== tok.encode(s).join(",")) ok = false;
      if (tok2.decode(tok2.encode(s)) !== s) ok = false;
      // Weights within tolerance for the quant.
      const p2 = m2.params();
      for (let i = 0; i < refParams.length; i++) {
        for (let j = 0; j < refParams[i].length; j++) {
          const a = p2[i].data[j], b = refParams[i][j];
          if (Math.abs(a - b) > wtol + wtol * Math.abs(b) + (quant === "f32" ? 0 : 1e-6)) {
            ok = false;
          }
        }
      }
      // The forward pass reproduces (bit-exact for f32, within tol for q8_0).
      const l2 = m2.forward(ids).data;
      for (let i = 0; i < refLogits.length; i++) {
        if (Math.abs(l2[i] - refLogits[i]) > ltol + ltol * Math.abs(refLogits[i]) + 1e-6) {
          ok = false;
        }
      }
    }
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} GGUF checkpoint round-trip (config+tokenizer+weights+forward)`,
    );
  }

  // Resumed chat model + dequantizer guards: atomic specials must survive the
  // GGUF round-trip (buildGemma3GGUF writes token_type; tokenizerFromGGUF
  // recovers them) so a resumed chat model still tokenizes ChatML + reasoning
  // tags atomically. The token_type SPLIT matters: `<|...|>` turn tokens export
  // as CONTROL (3), visible `<...>` tags (<think>) as USER_DEFINED (4) so
  // llama.cpp keeps them in output, so both must recover as specials. The
  // dequantizer must also decode BF16 and reject unsupported (k-quant) types.
  {
    const tok = new BPETokenizer();
    tok.train(
      "the cat sat on the mat. the dog ran to the cat.".repeat(8),
      320,
      ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    );
    const cfg: Gemma3Config = {
      arch: "gemma3",
      vocabSize: tok.vocabSize,
      hiddenSize: 32,
      nLayers: 1,
      nHeads: 1,
      nKVHeads: 1,
      headDim: 32,
      ffnDim: 64,
      ropeBase: 1_000_000,
      ropeBaseLocal: 10_000,
      rmsEps: 1e-6,
      maxSeq: 32,
      tieEmbeddings: true,
      slidingWindow: 16,
      swaPattern: 2,
    };
    const model = new Gemma3Model(cfg, mulberry32(9));
    const chat = "<|im_start|>assistant\n<think>ok</think>the cat<|im_end|>\n";
    const before = tok.encode(chat);
    const bytes = gemma3.exportGGUF(model, tok.export(), cfg, { quant: "f16" }).build();

    // token_type split: <|im_end|> is CONTROL (3), <think> is USER_DEFINED (4).
    const g = readGGUF(bytes);
    const gToks = g.metadata.get("tokenizer.ggml.tokens") as string[];
    const gTypes = g.metadata.get("tokenizer.ggml.token_type") as number[];
    let ok = gTypes[gToks.indexOf("<|im_end|>")] === 3 &&
      gTypes[gToks.indexOf("<|endoftext|>")] === 3 &&
      gTypes[gToks.indexOf("<think>")] === 4 &&
      gTypes[gToks.indexOf("</think>")] === 4;

    const { tokenizer: tok2 } = loadModelFromGGUF(bytes);
    const imStart = tok2.idOf("<|im_start|>");
    const imEnd = tok2.idOf("<|im_end|>");
    const think = tok2.idOf("<think>");
    if (imStart === undefined || imEnd === undefined || think === undefined) ok = false;
    const after = tok2.encode(chat);
    if (after.join(",") !== before.join(",")) ok = false; // specials still atomic post-load
    // <|im_start|> x1, <|im_end|> x1, <think> x1, </think> x1 => 4 atomic special ids.
    const closeThink = tok2.idOf("</think>");
    if (after.filter((id) => [imStart, imEnd, think, closeThink].includes(id)).length !== 4) {
      ok = false;
    }
    // BF16 dequant path: the high-16-bits float format. These values are exactly
    // bf16-representable, so dequant is exact.
    const bfVals = [1.5, -2.25, 0, 3];
    const bf = new Uint8Array(bfVals.length * 2);
    const bfdv = new DataView(bf.buffer);
    const conv = new DataView(new ArrayBuffer(4));
    for (let i = 0; i < bfVals.length; i++) {
      conv.setFloat32(0, bfVals[i], true);
      bfdv.setUint16(i * 2, conv.getUint32(0, true) >>> 16, true);
    }
    const bfOut = dequantize(30 as never, bf, bfVals.length); // 30 = BF16
    for (let i = 0; i < bfVals.length; i++) if (bfOut[i] !== bfVals[i]) ok = false;
    // Unsupported quant type -> loud throw, not a silent zero tensor, AND with
    // the message someone wrote for it. bytesFor runs first and returns null for
    // an unknown type precisely so this one survives.
    let threw = false;
    try {
      dequantize(12 as never, new Uint8Array(64), 32); // 12 = Q4_K (k-quant)
    } catch (e) {
      threw = /Unsupported GGUF tensor type Q4_K/.test((e as Error).message);
    }
    if (!threw) ok = false;
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} resume specials + dequant guards (atomic + BF16 + k-quant reject)`,
    );
  }

  // Special-token encoding: ChatML control tokens must encode atomically (one id
  // each), not shred into bytes, so a chat model learns real turn boundaries.
  // Ordinary text (no specials) must be unaffected, and export()/fromData() must
  // preserve the behavior.
  {
    const tok = new BPETokenizer();
    tok.train(
      "the cat sat on the mat. the dog ran to the cat and the ball.".repeat(6),
      320,
      ["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    );
    const imStart = tok.idOf("<|im_start|>");
    const imEnd = tok.idOf("<|im_end|>");
    let ok = imStart !== undefined && imEnd !== undefined;
    const chat = "<|im_start|>user\nthe cat<|im_end|>\n<|im_start|>assistant\nthe dog<|im_end|>\n";
    const ids = tok.encode(chat);
    if (ids.filter((id) => id === imStart || id === imEnd).length !== 4) ok = false;
    if (ids[0] !== imStart) ok = false; // leading special is one id, not bytes
    // Ordinary text round-trips and matches the special-free path.
    const plain = "the dog ran";
    if (tok.decode(tok.encode(plain)) !== plain) ok = false;
    // export/fromData preserves the special encoding exactly.
    const rebuilt = BPETokenizer.fromData(JSON.parse(JSON.stringify(tok.export())));
    if (rebuilt.encode(chat).join(",") !== ids.join(",")) ok = false;
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} special-token encoding (ChatML atomic + roundtrip)`);
  }

  // Assistant-only loss mask: over a rendered ChatML conversation, supervise the
  // assistant turn's content + its terminating <|im_end|>, and nothing else.
  {
    const tok = new BPETokenizer();
    tok.train(
      "the cat sat on the mat. the dog ran to the cat and the ball.".repeat(6),
      320,
      ["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
    );
    const imStart = tok.idOf("<|im_start|>")!;
    const imEnd = tok.idOf("<|im_end|>")!;
    const chat = "<|im_start|>user\nthe cat<|im_end|>\n<|im_start|>assistant\nthe dog<|im_end|>\n";
    const ids = tok.encode(chat);
    const mask = assistantLossMask(ids, imStart, imEnd, (x) => tok.decode(x));
    let ok = mask.length === ids.length;
    const supText = tok.decode(ids.filter((_, k) => mask[k] === 1));
    if (!supText.includes("the dog")) ok = false; // assistant content supervised
    if (supText.includes("cat")) ok = false; // user content NOT supervised
    if (supText.includes("assistant")) ok = false; // "assistant\n" header excluded
    // The assistant turn's <|im_end|> is supervised (learn to stop); the user
    // turn's <|im_end|> is not.
    const ends = ids.map((id, k) => (id === imEnd ? k : -1)).filter((k) => k >= 0);
    if (mask[ends[0]] !== 0 || mask[ends[1]] !== 1) ok = false;
    // maskedTargets turns every mask-0 position into ignore-index -1.
    const ignores = maskedTargets(ids, mask).filter((t) => t === -1).length;
    if (ignores !== mask.filter((m) => m === 0).length) ok = false;
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} assistant-only loss mask (assistant span + stop token)`);
  }

  // muP coordinate check: the standard muP diagnostic. Sweep width at fixed
  // base width and measure the readout logit RMS at init. Standard init grows
  // ~sqrt(width) (the blow-up that breaks LR transfer); muP init pins it flat.
  // Then a few Muon+AdamW steps at CONSTANT lr must keep it bounded across
  // widths (evidence Muon transfers without width-LR scaling: see mup.ts).
  {
    const baseWidth = 32, headDim = 8, vocab = 96;
    const widths = [32, 64, 128, 256];
    const cfgFor = (h: number): Gemma3Config => ({
      arch: "gemma3",
      vocabSize: vocab,
      hiddenSize: h,
      nLayers: 2,
      nHeads: h / headDim,
      nKVHeads: Math.max(1, h / headDim / 2),
      headDim,
      ffnDim: 4 * h,
      ropeBase: 1_000_000,
      ropeBaseLocal: 10_000,
      rmsEps: 1e-6,
      maxSeq: 32,
      tieEmbeddings: true,
      slidingWindow: 16,
      swaPattern: 2,
    });
    const rms = (a: Float32Array) => {
      let s = 0;
      for (const v of a) s += v * v;
      return Math.sqrt(s / a.length);
    };
    const ids = Array.from({ length: 16 }, (_, i) => (i * 7 + 3) % vocab);

    const stdRms: number[] = [], mupRms: number[] = [];
    for (const h of widths) {
      const cfg = cfgFor(h);
      stdRms.push(rms(new Gemma3Model(cfg, mulberry32(1)).forward(ids).data));
      mupRms.push(rms(new Gemma3Model(cfg, mulberry32(1), { baseWidth }).forward(ids).data));
    }
    const ratio = (xs: number[]) => Math.max(...xs) / Math.min(...xs);
    let ok = true;
    // muP init flat across an 8x width range; standard init clearly grows.
    if (ratio(mupRms) > 1.5) ok = false;
    if (ratio(stdRms) < 2) ok = false;

    // Post-step boundedness at constant lr with muP init (no width-driven
    // blow-up). Two widths (4x apart) keep the reference cost low; the init sweep
    // above is the primary gate.
    const rngTok = mulberry32(9);
    const tokens = Array.from({ length: 400 }, () => Math.floor(rngTok() * vocab));
    for (const h of [32, 128]) {
      const cfg = cfgFor(h);
      const model = new Gemma3Model(cfg, mulberry32(1), { baseWidth });
      const g = model.paramGroups();
      trainLM(model, {
        tokens,
        seqLen: 16,
        steps: 4,
        batchPerStep: 1,
        optimizer: new Muon(g.muon, g.aux, {
          lr: 0.02,
          momentum: 0.95,
          aux: { lr: 3e-3, clip: 1.0 },
        }),
        logEvery: 100,
        seed: 3,
      });
      const r = rms(model.forward(ids).data);
      if (!(r > 0.01 && r < 2)) ok = false; // bounded, no explosion/collapse
    }
    if (!ok) failures++;
    console.log(
      `  ${ok ? "ok " : "FAIL"} muP coordinate check (init logit RMS: std ${
        ratio(stdRms).toFixed(1)
      }x ` +
        `vs muP ${ratio(mupRms).toFixed(2)}x across 8x width)`,
    );
  }

  // Streaming token source: a disk-backed source must return byte-for-byte the
  // same windows as an in-memory one, including at the corpus tail, for both the
  // u16 and u32 widths. Round-trips through writeTokenFile -> diskTokenSource.
  {
    const os = await import("node:os");
    const { join } = await import("node:path");
    const fs = await import("node:fs");
    let ok = true;
    for (const [vocab, bpt] of [[300, 2], [70000, 4]] as const) {
      if (tokenBytes(vocab) !== bpt) ok = false;
      const rngT = mulberry32(vocab);
      const toks = Array.from({ length: 500 }, () => Math.floor(rngT() * vocab));
      const path = join(os.tmpdir(), `gguf-trainer-tokens-${bpt}.bin`);
      await writeTokenFile(path, toks, bpt);
      const disk = await diskTokenSource(path, bpt);
      const mem = memTokenSource(toks);
      if (disk.length !== toks.length) ok = false;
      // Several windows incl. one ending exactly at the tail.
      for (const [start, len] of [[0, 16], [123, 40], [toks.length - 32, 32]] as const) {
        const a = disk.window(start, len), b = mem.window(start, len);
        for (let i = 0; i < len; i++) if (a[i] !== b[i]) ok = false;
      }
      disk.close();
      fs.unlinkSync(path);
    }
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} streaming token source (disk vs memory, u16 + u32)`);
  }

  {
    // f16 <-> f32 conversion (GGUF f16 weight quantization on export).
    let ok = true;
    const exact: [number, number][] = [[1, 0x3c00], [0.5, 0x3800], [2, 0x4000], [-1, 0xbc00], [
      0,
      0,
    ]];
    for (const [v, bits] of exact) if (f32ToF16Bits(v) !== bits) ok = false;
    if (f16BitsToF32(0x3c00) !== 1) ok = false;
    if (f32ToF16Bits(70000) !== 0x7c00) ok = false; // overflow -> +inf
    if (f16BitsToF32(f32ToF16Bits(65504)) !== 65504) ok = false; // max normal, exact
    if (!Number.isNaN(f16BitsToF32(f32ToF16Bits(NaN)))) ok = false;
    const rng = mulberry32(11);
    for (let i = 0; i < 3000; i++) {
      const v = (rng() * 2 - 1) * 10;
      const back = f16BitsToF32(f32ToF16Bits(v));
      if (Math.abs(back - v) > Math.abs(v) / 1024 + 1e-3) ok = false; // within f16 precision
      if (f16BitsToF32(f32ToF16Bits(-v)) !== -back) ok = false; // sign-symmetric RNE
    }
    if (!ok) failures++;
    console.log(`  ${ok ? "ok " : "FAIL"} f16 <-> f32 conversion (exact + round-trip + inf/nan)`);
  }

  console.log(
    failures === 0 ? "\n=== all gradient checks passed ===" : `\n=== ${failures} FAILURES ===`,
  );
  if (failures > 0) process.exit(1);
}

main().catch((e) => {
  console.error("GRADCHECK FAILED:", e);
  process.exit(1);
});
