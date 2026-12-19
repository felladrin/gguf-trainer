// Standalone check for window-start sampling (src/train/trainer.ts), the
// draw both training loops use. A window reads inputs
// `start .. start+seqLen-1` and targets `start+1 .. start+seqLen`, so the valid
// starts are `0 .. length-seqLen-1`, inclusive: the last one covers the
// corpus's final token as a target. Run:  bun tests/window-sampling.ts
import { gemma3 } from "../src/arch/gemma3.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { Muon } from "../src/train/muon.ts";
import { sampleWindowStart, trainLM, windowMaxStart } from "../src/train/trainer.ts";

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
    rng: mulberry32(3),
  });
  ok(
    history.length === 1 && Number.isFinite(history[0].loss),
    "trainLM trains on a one-window corpus",
  );
}

console.log("window-sampling: all assertions passed");
