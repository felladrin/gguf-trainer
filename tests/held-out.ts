// eval-loss's fixed held-out windows, shared with the baseline a resumed run
// scores before step 1 (issue #146): the last `holdout` of the stream, drawn
// from mulberry32(seed), the same on every call, so a baseline and a later
// eval-loss on the run's output measure the same windows. No GPU: only the
// window choice is checked here; tests/pretrain-sigint.ts scores a real run.
//
// Run:  bun --no-install tests/held-out.ts
import { mulberry32 } from "../src/model/autograd.ts";
import { HELD_OUT_DEFAULTS, heldOutStarts, holdoutKind } from "../src/eval/held-out.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

check(
  "the defaults are eval-loss's",
  same(HELD_OUT_DEFAULTS, { windows: 64, seqLen: 512, holdout: 0.01, seed: 1234 }),
);
const w = { ...HELD_OUT_DEFAULTS, seqLen: 64 };
// 100_003 * 0.99 is not whole, so the rounding of the region start is checked too.
const N = 100_003;
const starts = heldOutStarts(N, w);
check("64 windows by default", Array.isArray(starts) && starts.length === 64);
// The formula eval-loss used inline before it moved here.
const rng = mulberry32(1234);
const lo = Math.floor(N * (1 - 0.01)), hi = N - 64 - 1;
const want = Array.from({ length: 64 }, () => lo + Math.floor(rng() * (hi - lo)));
check("the windows eval-loss has always drawn", same(starts, want));
check("the same windows on every call", same(heldOutStarts(N, w), starts));
check(
  "every window sits in the tail, with room for its target",
  Array.isArray(starts) && starts.every((s) => s >= lo && s + 64 + 1 <= N),
);
const small = heldOutStarts(6000, w);
check(
  "a tail shorter than one window is refused, with the numbers",
  small === "holdout region too small: need > 65 tokens, have 60",
  String(small),
);
check("holdout 1 is the held-out file", holdoutKind(1) === "held-out file");
check("a fraction is the tail", holdoutKind(0.01) === "in-distribution tail 1.0%");

console.log(
  failures === 0 ? "\n=== held-out window checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} held-out window failures`);
