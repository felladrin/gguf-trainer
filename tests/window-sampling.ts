// Standalone check for window-start sampling (src/train/trainer.ts), the
// draw both training loops use. A window reads inputs
// `start .. start+seqLen-1` and targets `start+1 .. start+seqLen`, so the valid
// starts are `0 .. length-seqLen-1`, inclusive: the last one covers the
// corpus's final token as a target.
//
// Each step's windows are a pure function of the seed and the global step
// (stepWindows), so a run resumed at step K trains on the windows the
// uninterrupted run would have (issue #135).
//
// Run:  bun tests/window-sampling.ts
import { gemma3 } from "../src/arch/gemma3.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { Muon } from "../src/train/muon.ts";
import type { TokenSource } from "../src/data/tokens.ts";
import { residentWindowOpts } from "../src/backend/train-gpu.ts";
import {
  hash32,
  sampleWindowStart,
  stepWindows,
  trainLM,
  windowMaxStart,
} from "../src/train/trainer.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

function eq(got: number, want: number, msg: string): void {
  if (got !== want) throw new Error(`${msg}: got ${got}, want ${want}`);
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

// The last valid start is inclusive: length - seqLen - 1.
eq(windowMaxStart(9, 4), 4, "maxStart for 9 tokens, seqLen 4");
eq(windowMaxStart(5, 4), 0, "maxStart for exactly one window");

// A corpus with exactly one window (length == seqLen + 1) is usable, and the
// only draw is start 0, whatever the rng returns.
eq(sampleWindowStart(5, 4, () => 0), 0, "single window, rng 0");
eq(sampleWindowStart(5, 4, () => 0.999999), 0, "single window, rng near 1");

// Below one window there is nothing to draw.
throws(() => sampleWindowStart(4, 4, () => 0), "length == seqLen");
throws(() => sampleWindowStart(3, 4, () => 0), "length < seqLen");

// The rng's extremes land on the two ends of the inclusive range.
eq(sampleWindowStart(12, 4, () => 0), 0, "rng 0 draws start 0");
eq(sampleWindowStart(12, 4, () => 0.999999), 7, "rng near 1 draws the last valid start");

// Over enough draws on a small source, every valid start appears, including
// the last one (the bug this guards dropped exactly that one).
const seen = new Set<number>();
const rng = mulberry32(7);
for (let i = 0; i < 2000; i++) {
  const start = sampleWindowStart(12, 4, rng);
  ok(start >= 0 && start <= 7, `draw ${i} out of range: ${start}`);
  seen.add(start);
}
eq(seen.size, 8, "every valid start 0..7 drawn");
ok(seen.has(7), "the last valid start is drawn");

// The training loop's own guard, not only the helper: a corpus of exactly
// seqLen + 1 tokens trains (on the host reference path, no GPU).
{
  const cfg = gemma3.tinyConfig(16);
  const model = gemma3.build(cfg, mulberry32(1));
  const g = model.paramGroups();
  const seqLen = 4;
  const history = trainLM(model, {
    tokens: Array.from({ length: seqLen + 1 }, (_, i) => i % 16),
    seqLen,
    steps: 1,
    batchPerStep: 1,
    optimizer: new Muon(g.muon, g.aux, { lr: 0.01, momentum: 0.95, aux: { lr: 1e-3 } }),
    logEvery: 100,
    seed: 3,
  });
  ok(
    history.length === 1 && Number.isFinite(history[0].loss),
    "trainLM trains on a one-window corpus",
  );
}

// --- Resume draws the same windows (issue #135) ---
const same = (a: unknown[], b: unknown[]) => JSON.stringify(a) === JSON.stringify(b);
{
  const base = { seed: 7, batch: 3, seqLen: 8, length: 5000 };
  const inject = { length: 700, frac: 0.4, fromStep: 60 };
  for (const [label, extra] of [["without --inject", {}], ["with --inject", { inject }]] as const) {
    const draw = (from: number, to: number) =>
      Array.from(
        { length: to - from },
        (_, i) => stepWindows({ ...base, ...extra, step: from + i }),
      );
    const whole = draw(0, 100);
    const split = [...draw(0, 50), ...draw(50, 100)];
    ok(same(whole, split), `steps 0-99 in one pass equal 0-49 plus a resume at 50, ${label}`);
  }
  const withInject = Array.from(
    { length: 100 },
    (_, s) => stepWindows({ ...base, inject, step: s }),
  );
  ok(
    withInject.slice(0, 60).flat().every((d) => !d.inject) &&
      withInject.slice(60).flat().some((d) => d.inject),
    "injection starts at its global step and not before",
  );
  ok(
    withInject.flat().every((d) =>
      d.start >= 0 && d.start <= windowMaxStart(d.inject ? 700 : 5000, 8)
    ),
    "every injected or main window is in range",
  );
  ok(
    same(
      withInject.slice(0, 60),
      Array.from({ length: 60 }, (_, s) => stepWindows({ ...base, step: s })),
    ),
    "steps before injection draw the windows a run without --inject draws",
  );
  // An inject stream shorter than one window is an error, not injection turned off: at
  // seq-len 8 a window needs 9 tokens. pretrain refuses it first (tests/preflight.ts).
  throws(
    () => stepWindows({ ...base, inject: { ...inject, length: 8 }, step: 0 }),
    "an 8-token inject stream at seq-len 8, even before its first step",
  );
  ok(
    stepWindows({ ...base, inject: { length: 9, frac: 1, fromStep: 0 }, step: 0 })
      .every((d) => d.inject && d.start === 0),
    "a 9-token inject stream at seq-len 8 is drawn, at its only start",
  );
  // Neighboring steps get unrelated generators, not shifted copies of one.
  const seeds = new Set(Array.from({ length: 10000 }, (_, s) => hash32(7, s)));
  eq(seeds.size, 10000, "hash32 gives 10000 steps 10000 different seeds");
  const firsts = Array.from({ length: 2000 }, (_, s) => stepWindows({ ...base, step: s })[0].start);
  const repeats = firsts.slice(1).filter((x, i) => x === firsts[i]).length;
  ok(repeats < 5, `neighboring steps rarely share a first window (${repeats} of 1999)`);
  // With `seed + step` as the generator seed, (7, s) and (8, s - 1) would be
  // the same stream: two runs with neighboring seeds would train on shifted
  // copies of each other's batches.
  const swapped =
    Array.from({ length: 200 }, (_, i) => i + 1).filter((st) =>
      same(stepWindows({ ...base, step: st }), stepWindows({ ...base, seed: 8, step: st - 1 }))
    ).length;
  eq(swapped, 0, "a seed and a step cannot stand in for each other");
  // Avalanche: consecutive steps' seeds differ in about half their 32 bits.
  let bits = 0;
  for (let st = 0; st < 1000; st++) {
    let x = hash32(7, st) ^ hash32(7, st + 1);
    for (; x; x &= x - 1) bits++;
  }
  ok(bits / 1000 > 12 && bits / 1000 < 20, `hash32 flips ${bits / 1000} of 32 bits per step`);
}

// The same through the training loop: a 100-step run against 50 steps plus a
// run resumed at step 50.
{
  const tokens = Array.from({ length: 4000 }, (_, i) => (i * 7) % 16);
  const starts = (steps: number, startStep: number): number[] => {
    const seen: number[] = [];
    const src: TokenSource = {
      length: tokens.length,
      close() {},
      window(start, n) {
        seen.push(start);
        return tokens.slice(start, start + n);
      },
    };
    const model = gemma3.build(gemma3.tinyConfig(16), mulberry32(1));
    const g = model.paramGroups();
    trainLM(model, {
      tokens: src,
      seqLen: 8,
      steps,
      batchPerStep: 2,
      logEvery: 1000,
      optimizer: new Muon(g.muon, g.aux, { lr: 0.01, momentum: 0.95, aux: { lr: 1e-3 } }),
      seed: 7,
      startStep,
    });
    return seen.filter((_, i) => i % 2 === 0); // the input window; the target is start + 1
  };
  const whole = starts(100, 0);
  const split = [...starts(50, 0), ...starts(50, 50)];
  eq(whole.length, 200, "two windows per step for 100 steps");
  ok(same(whole, split), "trainLM resumed at step 50 draws the uninterrupted run's windows");
}

// The resident GPU trainer, the only one pretrain and finetune run, builds its
// stepWindows arguments through residentWindowOpts. A call resumed at step 50
// must ask for the windows the uninterrupted call asks for at the same global
// step, with its local inject start (cooldown) moved to global too.
{
  const inj = { length: 700 } as TokenSource;
  const base = {
    seed: 7,
    batchPerStep: 3,
    seqLen: 16,
    injectSource: inj,
    injectFrac: 0.4,
  };
  const whole = Array.from(
    { length: 100 },
    (_, s) => stepWindows(residentWindowOpts({ ...base, injectFromStep: 60 }, 5000, s)),
  );
  const resumed = [
    ...Array.from(
      { length: 50 },
      (_, s) => stepWindows(residentWindowOpts({ ...base, injectFromStep: 60 }, 5000, s)),
    ),
    ...Array.from(
      { length: 50 },
      (_, s) =>
        stepWindows(
          residentWindowOpts({ ...base, startStep: 50, injectFromStep: 10 }, 5000, s),
        ),
    ),
  ];
  ok(
    same(whole, resumed),
    "the resident trainer resumed at step 50 draws the uninterrupted windows",
  );
  const o = residentWindowOpts({ ...base, startStep: 50, injectFromStep: 10 }, 5000, 3);
  ok(
    o.step === 53 && o.inject?.fromStep === 60,
    `local step 3 of a resume at 50 is global 53: ${JSON.stringify(o)}`,
  );
  ok(
    residentWindowOpts({ seed: 7, batchPerStep: 3, seqLen: 16 }, 5000, 3).inject === undefined,
    "no inject source, no injection",
  );
}

console.log("window-sampling: all assertions passed");
