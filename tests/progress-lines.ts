// The step and `[ckpt @ N]` lines: format, parse, compare.
//
// Two claims, both needed. The round trip proves the parsers read what the
// formatters write. The oracle proves the formatters write what pretrain wrote
// before they were moved out of it: the old inline template literals are
// copied here verbatim, so a byte of drift in the printed text fails this even
// when the parser is changed to match it.
//
// Run:  bun tests/progress-lines.ts
import { fmtEta } from "../src/eta.ts";
import {
  formatCkptLine,
  formatEvalLine,
  formatGrpoLine,
  formatMem,
  formatScore,
  formatStepLine,
  parseCkptLine,
  parseEvalLine,
  parseGrpoLine,
  parseStepLine,
  progressObject,
} from "../src/train/progress.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

// The pre-move text, verbatim from src/commands/pretrain.ts.
function oldStep(step: number, loss: number, rate: number, el: number, etaSec: number) {
  return `  step ${String(step).padStart(7)}  loss ${loss.toFixed(4)}  (${rate.toFixed(3)} st/s, ${
    (el / 60).toFixed(1)
  }min, eta ${fmtEta(etaSec)})`;
}
function oldCkpt(
  step: number,
  file: string,
  bytes: number,
  lora: boolean,
  optBytes: number,
  lastLoss: number,
  rate: number,
  etaSec: number,
  r: { pool: number; state: number; total: number },
) {
  const mem = `${(r.total / 1e6).toFixed(0)}MB gpu (pool ${(r.pool / 1e6).toFixed(0)} + state ${
    (r.state / 1e6).toFixed(0)
  })`;
  return `  [ckpt @ ${step}] ${file} ${(bytes / 1e6).toFixed(0)}MB ` +
    `${lora ? "(no optstate: lora)" : `+ optstate ${(optBytes / 1e6).toFixed(0)}MB`}, ` +
    `loss ${lastLoss.toFixed(3)}, ${rate.toFixed(3)} st/s, eta ${fmtEta(etaSec)}, mem ${mem}`;
}

const stepCases: [number, number, number, number, number][] = [
  [1, 10.37421, 0, 3.2, Infinity], // first step of a resume: no rate yet
  [500, 3.21987, 0.214, 2336.4, 405000],
  [88000, 2.5, 0.2777, 316800, 0],
  [12345678, NaN, 1.5, 61, 12], // wider than the pad, and a diverged loss
];
for (const [step, loss, rate, el, eta] of stepCases) {
  const line = formatStepLine(step, loss, rate, el, eta);
  check(`step ${step}: bytes unchanged`, line === oldStep(step, loss, rate, el, eta), line);
  const p = parseStepLine(line);
  const want = {
    step,
    loss: Number(loss.toFixed(4)),
    rate: Number(rate.toFixed(3)),
    minutes: Number((el / 60).toFixed(1)),
    eta: fmtEta(eta),
  };
  check(`step ${step}: parses back`, same(p, want), JSON.stringify(p));
  // JSON turns NaN into null on both sides, so the comparison above cannot see it.
  if (Number.isNaN(loss)) check(`step ${step}: a NaN loss parses as NaN`, Number.isNaN(p?.loss));
}

const mem = { pool: 39_123_456_789, state: 1_204_000_000, total: 40_327_456_789 };

// Since #147 pretrain adds tok/s, the aux group's grad norm and resident GPU
// bytes. Without them the line is the old one byte for byte (above), so logs
// written before the change, and demo's lines, still parse.
check(
  "a step line with the run fields reads as written",
  formatStepLine(500, 3.21987, 0.214, 2336.4, 405000, {
    tokPerSec: 1753.3,
    gradNorm: 0.812345,
    mem,
  }) ===
    `${
      oldStep(500, 3.21987, 0.214, 2336.4, 405000)
    }  (1753 tok/s, aux grad norm 0.8123, 40327MB gpu)`,
);
const runCases: [string, number | null, number | null][] = [
  ["a healthy norm", 0.812345, 0.8123],
  ["a large norm", 123456.7, 123500],
  ["a tiny norm", 0.0000123456, 0.00001235],
  ["no norm (clip off)", null, null],
  ["a NaN norm", NaN, NaN],
];
for (const [label, gradNorm, want] of runCases) {
  const line = formatStepLine(88000, 2.5, 0.2777, 316800, 0, { tokPerSec: 4549.6, gradNorm, mem });
  const p = parseStepLine(line);
  check(
    `run fields, ${label}: parse back`,
    p !== null && p.step === 88000 && p.loss === 2.5 && p.tokPerSec === 4550 &&
      p.memMB === 40327 &&
      (want === null
        ? p.auxGradNorm === null
        : Number.isNaN(want)
        ? Number.isNaN(p.auxGradNorm)
        : p.auxGradNorm === want),
    line,
  );
}
{
  const p = parseStepLine(oldStep(500, 3.21987, 0.214, 2336.4, 405000));
  check(
    "an old step line parses, without the run fields",
    p !== null && p.step === 500 && !("tokPerSec" in p) && !("auxGradNorm" in p) &&
      !("memMB" in p),
    JSON.stringify(p),
  );
}
const ckptCases = [
  { step: 500, file: "base.gguf", bytes: 378_901_234, opt: 1_504_000_000, lora: false },
  { step: 88000, file: "my model v2.gguf", bytes: 1_000, opt: 0, lora: true },
];
for (const c of ckptCases) {
  const line = formatCkptLine({
    step: c.step,
    file: c.file,
    bytes: c.bytes,
    optBytes: c.lora ? "lora" : c.opt,
    loss: 2.71828,
    rate: 0.25,
    etaSec: 3600,
    mem,
  });
  const old = oldCkpt(c.step, c.file, c.bytes, c.lora, c.opt, 2.71828, 0.25, 3600, mem);
  check(`ckpt ${c.step}: bytes unchanged`, line === old, line);
  const p = parseCkptLine(line);
  const want = {
    step: c.step,
    file: c.file,
    sizeMB: Number((c.bytes / 1e6).toFixed(0)),
    optstateMB: c.lora ? null : Number((c.opt / 1e6).toFixed(0)),
    loss: 2.718,
    rate: 0.25,
    eta: fmtEta(3600),
    memMB: 40327,
    poolMB: 39123,
    stateMB: 1204,
  };
  check(`ckpt ${c.step}: parses back`, same(p, want), JSON.stringify(p));
}
// A --grad-rank run also writes no sidecar, and the line names that reason
// rather than "lora".
const gradRankLine = formatCkptLine({
  step: 40,
  file: "grad.gguf",
  bytes: 14_000_000,
  optBytes: "grad-rank",
  loss: 2.71828,
  rate: 0.25,
  etaSec: 3600,
  mem,
});
check(
  "grad-rank ckpt: names its own reason",
  gradRankLine.startsWith("  [ckpt @ 40] grad.gguf 14MB (no optstate: grad-rank), "),
  gradRankLine,
);
const gradRankParsed = parseCkptLine(gradRankLine);
check(
  "grad-rank ckpt: parses back with no optstate",
  gradRankParsed !== null && gradRankParsed.optstateMB === null && gradRankParsed.step === 40 &&
    gradRankParsed.stateMB === 1204,
  JSON.stringify(gradRankParsed),
);
check(
  "formatMem matches the ckpt line's mem field",
  formatMem(mem) === "40327MB gpu (pool 39123 + state 1204)",
);

// Each parser refuses the other's line and anything else a run prints, so a
// caller can try both on every line without a false match.
const stepLine = formatStepLine(1, 1, 1, 1, 1);
const ckptLine = formatCkptLine({
  step: 1,
  file: "a.gguf",
  bytes: 1,
  optBytes: 1,
  loss: 1,
  rate: 1,
  etaSec: 1,
  mem,
});
check("parseStepLine refuses a ckpt line", parseStepLine(ckptLine) === null);
check("parseCkptLine refuses a step line", parseCkptLine(stepLine) === null);
check("parseStepLine refuses other output", parseStepLine("Training: 100 steps") === null);
check("parseCkptLine refuses other output", parseCkptLine("Wrote out/base.gguf") === null);

// The [eval @ N] line (issue #146): a resumed run's baseline score, in the
// shape eval-loss prints, so the two are read the same way.
{
  const e = {
    step: 2500,
    baseline: true,
    loss: 3.45678,
    windows: 64,
    seqLen: 512,
    kind: "in-distribution tail 1.0%",
    seed: 1234,
    file: "out/base gguf.gguf",
    data: "data/my data.tokens",
    holdout: 0.01,
    regionTokens: 300,
  };
  const line = formatEvalLine(e);
  check(
    "eval line text",
    line ===
      "  [eval @ 2500, baseline] val loss 3.4568  ppl 31.71  (64 x 512 tok, in-distribution " +
        "tail 1.0%, seed 1234)  out/base gguf.gguf  data data/my data.tokens, holdout 0.01, " +
        "region 300 tok",
    line,
  );
  check("eval line parses back", same(parseEvalLine(line), { ...e, loss: 3.4568 }));
  const plain = formatEvalLine({ ...e, baseline: false, kind: "held-out file" });
  check(
    "a non-baseline eval line parses back without the tag",
    same(parseEvalLine(plain), { ...e, baseline: false, kind: "held-out file", loss: 3.4568 }),
    plain,
  );
  // eval-loss's own result line, verbatim from before it shared formatScore.
  const old = `val loss ${(3.45678).toFixed(4)}  ppl ${Math.exp(3.45678).toFixed(2)}  ` +
    `(64 x 512 tok, in-distribution tail 1.0%, seed 1234)  base.gguf`;
  check("formatScore is eval-loss's result line", formatScore({ ...e, file: "base.gguf" }) === old);
  const nan = formatEvalLine({ ...e, loss: NaN });
  check("a NaN score still parses", Number.isNaN(parseEvalLine(nan)?.loss), nan);
  check("parseEvalLine refuses a step line", parseEvalLine(formatStepLine(1, 1, 1, 1, 1)) === null);
  check("parseStepLine refuses an eval line", parseStepLine(line) === null);
  check("parseCkptLine refuses an eval line", parseCkptLine(line) === null);
}
const grpo = {
  update: 12,
  rewardMean: 0.25,
  rewardStd: 0.5,
  equalFraction: 0.125,
  meanCompletionLength: 7.5,
  gradNorm: 1.25,
  parityMean: 0.01,
  parityP95: 0.02,
  seconds: 3.25,
};
const grpoLine = formatGrpoLine(grpo);
const grpoParsed = parseGrpoLine(grpoLine);
check(
  "grpo line parses back",
  same(grpoParsed, {
    ...grpo,
    rewardMean: 0.25,
    rewardStd: 0.5,
    equalFraction: 0.125,
    meanCompletionLength: 7.5,
    gradNorm: 1.25,
    parityMean: 0.01,
    parityP95: 0.02,
    seconds: 3.3,
  }),
  grpoLine,
);
check("grpo parser refuses a pretrain line", parseGrpoLine(stepLine) === null);
check(
  "pretrain parsers refuse a grpo line",
  parseStepLine(grpoLine) === null && parseCkptLine(grpoLine) === null,
);

// A --json run's stdout objects are the parsers' fields with a type tag, so a
// caller of --json and the app's parse of the text lines read the same values.
check(
  "progressObject: a step line is its parsed fields, typed step",
  JSON.stringify(progressObject(stepLine)) ===
    JSON.stringify({ type: "step", ...parseStepLine(stepLine) }),
  JSON.stringify(progressObject(stepLine)),
);
check(
  "progressObject: a ckpt line is its parsed fields, typed ckpt",
  JSON.stringify(progressObject(ckptLine)) ===
    JSON.stringify({ type: "ckpt", ...parseCkptLine(ckptLine) }),
  JSON.stringify(progressObject(ckptLine)),
);
check(
  "progressObject: other output is not progress",
  progressObject("Wrote out/base.gguf") === null,
);
{
  const evalLine = formatEvalLine({
    step: 4,
    baseline: false,
    loss: 3.45678,
    windows: 64,
    seqLen: 512,
    kind: "held-out file",
    seed: 1234,
    file: "out/m.gguf",
    data: "data/c.holdout.tokens",
    holdout: 1,
    regionTokens: 300,
  });
  check(
    "progressObject: an eval line is its parsed fields, typed eval",
    JSON.stringify(progressObject(evalLine)) ===
      JSON.stringify({ type: "eval", ...parseEvalLine(evalLine) }),
    JSON.stringify(progressObject(evalLine)),
  );
}

// The [eval @ N] line (issue #146): a resumed run's baseline score, in the
// shape eval-loss prints, so the two are read the same way.
{
  const e = {
    step: 2500,
    baseline: true,
    loss: 3.45678,
    windows: 64,
    seqLen: 512,
    kind: "in-distribution tail 1.0%",
    seed: 1234,
    file: "out/base gguf.gguf",
    data: "data/my data.tokens",
    holdout: 0.01,
    regionTokens: 300,
  };
  const line = formatEvalLine(e);
  check(
    "eval line text",
    line ===
      "  [eval @ 2500, baseline] val loss 3.4568  ppl 31.71  (64 x 512 tok, in-distribution " +
        "tail 1.0%, seed 1234)  out/base gguf.gguf  data data/my data.tokens, holdout 0.01, " +
        "region 300 tok",
    line,
  );
  check("eval line parses back", same(parseEvalLine(line), { ...e, loss: 3.4568 }));
  const plain = formatEvalLine({ ...e, baseline: false, kind: "held-out file" });
  check(
    "a non-baseline eval line parses back without the tag",
    same(parseEvalLine(plain), { ...e, baseline: false, kind: "held-out file", loss: 3.4568 }),
    plain,
  );
  // eval-loss's own result line, verbatim from before it shared formatScore.
  const old = `val loss ${(3.45678).toFixed(4)}  ppl ${Math.exp(3.45678).toFixed(2)}  ` +
    `(64 x 512 tok, in-distribution tail 1.0%, seed 1234)  base.gguf`;
  check("formatScore is eval-loss's result line", formatScore({ ...e, file: "base.gguf" }) === old);
  const nan = formatEvalLine({ ...e, loss: NaN });
  check("a NaN score still parses", Number.isNaN(parseEvalLine(nan)?.loss), nan);
  check("parseEvalLine refuses a step line", parseEvalLine(formatStepLine(1, 1, 1, 1, 1)) === null);
  check("parseStepLine refuses an eval line", parseStepLine(line) === null);
  check("parseCkptLine refuses an eval line", parseCkptLine(line) === null);
  check(
    "progressObject: an eval line is its parsed fields, typed eval",
    JSON.stringify(progressObject(line)) ===
      JSON.stringify({ type: "eval", ...parseEvalLine(line) }),
    JSON.stringify(progressObject(line)),
  );
}

console.log(
  failures === 0 ? "\n=== progress line checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} progress line failures`);
