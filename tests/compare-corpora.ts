// compare-corpora: two candidate corpora, one short Tiny run on each with the same flags except
// --data and --out, every kept checkpoint scored on the same windows of a separate held-out
// file. The refusals run before any training; the runs need a GPU and SKIP without one.
//
// Run:  bun --no-install tests/compare-corpora.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  AB_MAX_TOKENS,
  type AbPoint,
  type AbResult,
  abSteps,
  formatCompare,
  lowerAtCap,
  pretrainArgv,
} from "../src/commands/compare-corpora.ts";
import { stampTokenFile } from "../src/data/tokens.ts";
import { readGGUFFileHeader } from "../src/gguf/gguf.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { readRunRecord } from "../src/train/run-record.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const thrown = (f: () => unknown) => {
  try {
    f();
    return "";
  } catch (e) {
    return (e as Error).message;
  }
};
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function cli(...args: string[]) {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
}
const last = (s: string) => s.trim().split("\n").at(-1) ?? "";

console.log("=== the token cap and the two argvs ===");
check("10 steps of batch 2 x seq-len 128 cover 2560 tokens", abSteps(2560, 4) === 10);
check("a partial step rounds up", abSteps(2561, 4) === 11);
check(
  "over the cap is refused, naming it",
  thrown(() => abSteps(AB_MAX_TOKENS + 1, 10)).includes(`over the cap of ${AB_MAX_TOKENS}`),
);
check(
  "fewer steps than --points is refused",
  thrown(() => abSteps(256, 4)).includes("fewer than --points 4"),
);
check("a fractional token count is refused", thrown(() => abSteps(1.5, 1)).includes("integer"));
const argA = pretrainArgv("/c/a.tokens", "/o/a.gguf", 40, 10);
const argB = pretrainArgv("/c/b.tokens", "/o/b.gguf", 40, 10);
const differ = argA.flatMap((x, i) => (x === argB[i] ? [] : [argA[i - 1]]));
check(
  "the two runs differ only in --data and --out",
  argA.length === argB.length && JSON.stringify(differ) === '["--data","--out"]',
  JSON.stringify(differ),
);
check(
  "both keep every checkpoint, so each run is a curve",
  argA.includes("--keep-checkpoints") && argA[argA.indexOf("--checkpoint-every") + 1] === "10",
);

console.log("=== which is lower at the cap ===");
const pts = (...losses: number[]): AbPoint[] =>
  losses.map((loss, i) => ({ step: (i + 1) * 10, path: `p${i}`, loss }));
check(
  "the last point decides, not the best one",
  lowerAtCap(pts(3, 5), pts(4, 4.5)) === "b" && lowerAtCap(pts(5, 4), pts(4, 4)) === "tie",
);
const result: AbResult = {
  tokens: 5120,
  steps: 20,
  shape: { hidden: 128, layers: 2, headDim: 32, seqLen: 128, batch: 2 },
  eval: { path: "/e/held.tokens", windows: 8, seqLen: 128, seed: 1234 },
  tokenizer: "f",
  candidates: [
    { name: "a", data: "/c/a.tokens", out: "/o/a.gguf", points: pts(6, 5.25) },
    { name: "b", data: "/c/b.tokens", out: "/o/b.gguf", points: pts(6.5, 5.5) },
  ],
  lower: "a",
};
const text = formatCompare(result);
check(
  "the table puts both curves on one row per step",
  text.includes("      10    6.0000    6.5000") && text.includes("      20    5.2500    5.5000"),
  text,
);
check(
  "and names the lower one at the cap",
  text.endsWith("at the cap (20 steps, 5120 tokens each): a is lower, 5.2500 against 5.5000"),
);

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-compare-"));
try {
  const english = "the quick brown fox jumps over the lazy dog. a cat sat on the mat. ".repeat(400);
  const tok = new BPETokenizer();
  tok.train(english, 300);
  const other = new BPETokenizer();
  other.train(english, 280);
  // A token file the way `tokenize` writes one: ids, its .id stamp, its tokenizer beside it.
  const tokens = async (name: string, ids: ArrayLike<number>, t: BPETokenizer, stamp = true) => {
    const p = path.join(dir, `${name}.tokens`);
    fs.writeFileSync(p, Uint16Array.from(ids));
    fs.writeFileSync(path.join(dir, `${name}.tokenizer.json`), JSON.stringify(t.export()));
    if (stamp) await stampTokenFile(p, t.export(), t.vocabSize, 2);
    return p;
  };
  const prose = tok.encode(english);
  // B is noise: uniform ids, nothing to learn that the held-out prose rewards.
  let s = 7;
  const noise = Array.from(
    { length: prose.length },
    () => (s = (s * 48271) % 2147483647) % tok.vocabSize,
  );
  const a = await tokens("a", prose, tok);
  const b = await tokens("b", noise, tok);
  const held = await tokens("held", tok.encode(english.slice(0, 6000)), tok);
  const foreign = await tokens("foreign", other.encode(english), other);
  const bare = await tokens("bare", prose, tok, false);
  const out = path.join(dir, "ab");
  const ab = (...over: string[]) => {
    const flags: Record<string, string> = {
      "--a": a,
      "--b": b,
      "--eval": held,
      "--tokens": String(40 * 256),
      "--out-dir": out,
      "--points": "4",
      "--windows": "8",
    };
    for (let i = 0; i < over.length; i += 2) flags[over[i]] = over[i + 1];
    return cli("compare-corpora", ...Object.entries(flags).flat());
  };

  console.log("=== refusals, before any training ===");
  const refused = (name: string, r: ReturnType<typeof cli>, says: string) =>
    check(
      name,
      r.code === 1 && r.err.includes(says) && !r.out.includes("training") && !fs.existsSync(out),
      `code ${r.code}: ${last(r.err)}`,
    );
  refused(
    "candidates from two tokenizers",
    ab("--b", foreign),
    "were tokenized with different tokenizers",
  );
  refused("a held-out file from another tokenizer", ab("--eval", foreign), "different tokenizer");
  refused("a held-out file with no stamp to check", ab("--eval", bare), "has no .id stamp");
  refused("the same file twice", ab("--b", a), "are the same file");
  // Scored on its own training data, A would look better than it is.
  refused("--eval that is candidate a", ab("--eval", a), "is also --a");
  refused(
    "--eval that is candidate b, by another path",
    ab("--eval", `${dir}/./b.tokens`),
    "is also --b",
  );
  // A link has another path and is the same file: compared by device and inode.
  // With its stamp and tokenizer beside it, so only the link itself is under test.
  const linked = (to: string, name: string, how: (from: string, at: string) => void) => {
    const at = path.join(dir, `${name}.tokens`);
    for (const ext of ["", ".id"]) how(`${to}${ext}`, `${at}${ext}`);
    how(to.replace(/\.tokens$/, ".tokenizer.json"), at.replace(/\.tokens$/, ".tokenizer.json"));
    return at;
  };
  const linkA = linked(a, "link-a", fs.symlinkSync);
  const hardB = linked(b, "hard-b", fs.linkSync);
  refused("--eval that is a symlink to candidate a", ab("--eval", linkA), "is also --a");
  refused("--eval that is a hard link to candidate b", ab("--eval", hardB), "is also --b");
  refused("--b that is a symlink to --a", ab("--b", linkA), "are the same file");
  refused("a token count over the cap", ab("--tokens", String(AB_MAX_TOKENS + 1)), "over the cap");
  fs.mkdirSync(out);
  fs.writeFileSync(path.join(out, "a-step10.gguf"), "");
  const stale = ab();
  check(
    "an out-dir holding an earlier comparison's checkpoints",
    stale.code === 1 && stale.err.includes("already holds a-step10.gguf"),
    last(stale.err),
  );
  fs.rmSync(out, { recursive: true });

  console.log("=== an A/B run ===");
  const run = ab();
  if (/no GPU adapter found/.test(run.err + run.out)) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("  SKIP compare-corpora runs: no GPU adapter found");
  } else {
    check("exits 0", run.code === 0, `code ${run.code}: ${last(run.err)}`);
    const r = JSON.parse(fs.readFileSync(path.join(out, "compare.json"), "utf8")) as AbResult;
    const [ra, rb] = r.candidates;
    const steps = (c: AbResult["candidates"][number]) => c.points.map((p) => p.step).join();
    check(
      "both runs are scored at the same steps, ending at the cap",
      r.steps === 40 && steps(ra) === steps(rb) && ra.points.length >= 4 &&
        ra.points.at(-1)!.step === 40,
      `${steps(ra)} | ${steps(rb)}`,
    );
    const records = await Promise.all(
      [ra.out, rb.out].map(async (p) => readRunRecord(await readGGUFFileHeader(p))),
    );
    const [recA, recB] = records.map((x) => (x.kind === "record" ? x.record : null));
    check(
      "the two final checkpoints record the same run except the data",
      !!recA && !!recB && recA.steps === recB.steps && recA.batch === recB.batch &&
        recA.seqLen === recB.seqLen && recA.lr === recB.lr && recA.auxLr === recB.auxLr &&
        recA.tokenizer === recB.tokenizer && recA.data === "a.tokens" && recB.data === "b.tokens",
      JSON.stringify([recA?.data, recB?.data]),
    );
    check(
      "prose beats noise on held-out prose at the cap",
      r.lower === "a" && ra.points.at(-1)!.loss < rb.points.at(-1)!.loss &&
        run.out.includes("a is lower"),
      last(run.out),
    );
    // The same measurement as eval-loss on the same file, window for window.
    const evalLoss = cli(
      "eval-loss",
      "--model",
      rb.out,
      "--data",
      held,
      "--holdout",
      "1",
      "--windows",
      "8",
      "--seq-len",
      "128",
    );
    const printed = /val loss (\d+\.\d+)/.exec(evalLoss.out)?.[1];
    check(
      "a point is the loss eval-loss --holdout 1 prints for that checkpoint",
      printed === rb.points.at(-1)!.loss.toFixed(4),
      `${printed} vs ${rb.points.at(-1)!.loss.toFixed(4)}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} compare-corpora checks failed`);
console.log("compare-corpora: all checks passed");
