// `battery`: a fixed prompt list over checkpoints, side by side (src/commands/battery.ts).
//
// The parsing, the tokenizer check and the refusals need no GPU. The completions do: without
// an adapter that part prints SKIP, and GGUF_TRAINER_REQUIRE_GPU=1 makes it a FAIL. There it
// checks the JSON shape, that greedy and seeded runs reproduce, and that a battery completion
// is exactly what `generate` writes for the same prompt and flags.
//
// Run:  bun --no-install tests/battery.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { batteryHeadings, parseBatteryReport } from "../app/src/shared/battery.ts";
import { gemma3 } from "../src/arch/gemma3.ts";
import {
  type BatteryResult,
  DEFAULT_BATTERY,
  formatBattery,
  parseBattery,
  sameTokenizer,
} from "../src/commands/battery.ts";
import { tokenizerFingerprint } from "../src/data/tokens.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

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

console.log("=== the prompt file ===");
check(
  "prompts split on a line holding only ---, keeping their own lines",
  JSON.stringify(parseBattery("a\nb\n---\nc --- d\n---\ne:\n")) ===
    JSON.stringify(["a\nb", "c --- d", "e:"]),
);
check(
  "CRLF files read the same",
  JSON.stringify(parseBattery("a\r\n---\r\nb\r\n")) === '["a","b"]',
);
check(
  "an empty prompt is refused, by number",
  thrown(() => parseBattery("a\n---\n \n---\nc")) === "prompt 2 of the battery is empty",
);
// The default is the list the published runs were judged with: the script's PROMPTS array,
// re-emitted by dump-rp-prompts.sh. This fails when one changes without the other.
const dumped = Bun.spawnSync(["bash", path.join(root, "scripts/dump-rp-prompts.sh")], { cwd: root })
  .stdout.toString().split("\0").slice(0, -1);
const shipped = parseBattery(fs.readFileSync(DEFAULT_BATTERY, "utf8"));
check(
  "the default battery is scripts/eval-rp-completions.sh's PROMPTS, in order",
  dumped.length === 9 && JSON.stringify(shipped) === JSON.stringify(dumped),
  `${shipped.length} shipped, ${dumped.length} in the script`,
);

console.log("=== the tokenizer check ===");
const t = (p: string, f: string) => ({ path: p, vocab: 300, fingerprint: f });
check("one shared tokenizer passes", sameTokenizer([t("a", "f1"), t("b", "f1")]) === "f1");
const differ = thrown(() => sameTokenizer([t("a.gguf", "f1aaaaaaaaaaaaaa"), t("b.gguf", "f2")]));
check(
  "a different one names both checkpoints",
  differ.startsWith("the checkpoints do not share one tokenizer") &&
    differ.includes("a.gguf (vocab 300, f1aaaaaaaaaa)") &&
    differ.includes("b.gguf (vocab 300, f2)"),
  differ,
);

console.log("=== the text output ===");
const result = (sampler: Partial<BatteryResult["sampler"]>): BatteryResult => ({
  prompts: ["P1", "P2"],
  maxTokens: 8,
  sampler: {
    temperature: 0,
    topP: 1,
    topK: 0,
    repeatPenalty: 1.15,
    repeatLastN: 128,
    seed: 42,
    ...sampler,
  },
  tokenizer: "f",
  checkpoints: [
    { path: "a.gguf", step: 2000, bytes: 1, modifiedAt: 1, completions: ["a1", "a2"] },
    { path: "b.gguf", step: null, bytes: 1, modifiedAt: 1, completions: ["b1", "b2"] },
  ],
});
const greedy = formatBattery(result({}));
check(
  "greedy says so, and each prompt is followed by every checkpoint in order",
  greedy.startsWith(
    "battery: 2 prompts x 2 checkpoints, greedy, repeat-penalty 1.15 over 128, 8 tokens",
  ) && greedy.includes("P2\n=== a.gguf (step 2000)\na2\n=== b.gguf\nb2"),
  greedy,
);
check(
  "sampling records its settings and the seed",
  formatBattery(result({ temperature: 0.8, seed: 7 })).includes(
    "temperature 0.8, top-p 1, top-k 0, seed 7",
  ),
);

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-battery-"));
try {
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const tokA = new BPETokenizer();
  tokA.train(text, 300);
  const tokB = new BPETokenizer();
  tokB.train(text, 280);
  const write = (name: string, tok: BPETokenizer, seed: number, step?: number) => {
    const cfg = gemma3.tinyConfig(tok.vocabSize);
    const p = path.join(dir, name);
    const run = step === undefined ? undefined : {
      mode: "pretrain" as const,
      step,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.001,
      batch: 2,
      seqLen: 16,
      loraRank: 0,
      data: "c.tokens",
      dataBytes: 1,
      tokenizer: "recorded",
      holdout: 0,
    };
    fs.writeFileSync(
      p,
      gemma3.exportGGUF(gemma3.build(cfg, mulberry32(seed)), tok.export(), cfg, {
        quant: "f32",
        run,
      })
        .build(),
    );
    return p;
  };
  const a = write("a.gguf", tokA, 1, 1234);
  const b = write("b.gguf", tokA, 2);
  const other = write("other.gguf", tokB, 3);
  const prompts = path.join(dir, "p.txt");
  fs.writeFileSync(prompts, "the quick\n---\nThe lazy dog\nand the fox\n");

  console.log("=== refusals, before any GPU work ===");
  const mixed = cli("battery", "--models", `${a},${other}`, "--prompts", prompts);
  check(
    "checkpoints with different tokenizers: exit 1, nothing generated",
    mixed.code === 1 && mixed.err.includes("do not share one tokenizer") &&
      !mixed.err.includes("battery: checkpoint"),
    `code ${mixed.code}: ${last(mixed.err)}`,
  );
  const twice = cli("battery", "--models", `${a},${a}`, "--prompts", prompts);
  check(
    "the same checkpoint twice is refused",
    twice.code === 1 && twice.err.includes(`--models lists ${a} twice`),
    last(twice.err),
  );
  const seeded = cli("battery", "--models", a, "--prompts", prompts, "--seed", "7");
  check(
    "--seed without --temperature is refused, as in generate",
    seeded.code === 1 && seeded.err.includes("--seed only applies when sampling"),
    last(seeded.err),
  );

  console.log("=== a battery over two checkpoints ===");
  const run = (...extra: string[]) =>
    cli(
      "battery",
      "--models",
      `${a},${b}`,
      "--prompts",
      prompts,
      "--max-tokens",
      "8",
      "--json",
      ...extra,
    );
  const first = run();
  if (/no GPU adapter found/.test(first.err)) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("  SKIP battery completions: no GPU adapter found");
  } else {
    check("exits 0", first.code === 0, `code ${first.code}: ${last(first.err)}`);
    const r = JSON.parse(first.out) as BatteryResult;
    check(
      "the JSON holds the prompts, the greedy sampler and both checkpoints in --models order",
      JSON.stringify(r.prompts) === JSON.stringify(["the quick", "The lazy dog\nand the fox"]) &&
        r.maxTokens === 8 && r.sampler.temperature === 0 && r.sampler.repeatPenalty === 1.15 &&
        r.checkpoints.map((c) => c.path).join() === `${a},${b}` &&
        r.checkpoints.every((c) => c.completions.length === 2),
    );
    check(
      "each checkpoint carries its recorded step (null without a record), bytes and time",
      r.checkpoints[0].step === 1234 && r.checkpoints[1].step === null &&
        r.checkpoints[0].bytes === fs.statSync(a).size &&
        r.checkpoints[0].modifiedAt === fs.statSync(a).mtimeMs,
      JSON.stringify(r.checkpoints.map((c) => c.step)),
    );
    check(
      "the tokenizer is fingerprinted the way pretrain records it",
      r.tokenizer === await tokenizerFingerprint(tokA.export()),
    );
    check(
      "the two checkpoints differ (different weights)",
      r.checkpoints[0].completions.join() !== r.checkpoints[1].completions.join(),
    );
    // The app's run view reads this exact output.
    const headings = thrown(() => {
      throw new Error(batteryHeadings(parseBatteryReport(first.out)).join("|"));
    });
    check("the app reads the output", headings === "a.gguf (step 1234)|b.gguf", headings);
    check("greedy reproduces exactly", run().out === first.out);
    const s1 = run("--temperature", "0.8", "--seed", "7");
    const s2 = run("--temperature", "0.8", "--seed", "7");
    const sampled = JSON.parse(s1.out) as BatteryResult;
    check(
      "a seeded sample reproduces exactly and records its seed",
      s1.code === 0 && s1.out === s2.out && sampled.sampler.seed === 7 &&
        sampled.sampler.temperature === 0.8,
    );
    const gen = cli(
      "generate",
      "--model",
      b,
      "--prompt",
      "The lazy dog\nand the fox",
      "--max-tokens",
      "8",
      "--repeat-penalty",
      "1.15",
      "--completion-only",
    );
    check(
      "a completion is exactly what generate writes for the same prompt and flags",
      gen.code === 0 && gen.out === `${r.checkpoints[1].completions[1]}\n`,
      JSON.stringify([gen.out, r.checkpoints[1].completions[1]]),
    );

    console.log("=== a checkpoint replaced while the battery runs ===");
    // pretrain saves --out by writing a temp file and renaming it over the old one. A battery
    // over --out reads every header first and loads each checkpoint only when its turn comes,
    // so the file it loads can be a later save than the one it checked.
    const step200 = write("step200.gguf", tokA, 4, 200);
    const step999 = write("step999.gguf", tokA, 5, 999);
    const otherTok = write("other-tok.gguf", tokB, 6, 200);
    const swapped = async (replacement: string) => {
      const live = path.join(dir, "live.gguf");
      fs.copyFileSync(step200, live);
      // The default battery (9 prompts x 80 tokens) keeps checkpoint 1 busy for seconds.
      const child = Bun.spawn(
        [
          process.execPath,
          "--no-install",
          path.join(root, "cli.ts"),
          "battery",
          "--models",
          `${a},${live}`,
          "--json",
        ],
        { stdout: "pipe", stderr: "pipe" },
      );
      let err = "";
      let replaced = false;
      for await (const chunk of child.stderr) {
        err += new TextDecoder().decode(chunk);
        if (!replaced && err.includes("battery: checkpoint 1/2")) {
          fs.copyFileSync(replacement, `${live}.tmp`);
          fs.renameSync(`${live}.tmp`, live);
          replaced = true;
        }
      }
      const out = await new Response(child.stdout).text();
      return { code: await child.exited, out, err, replaced, live };
    };
    const later = await swapped(step999);
    check(
      "a later save swapped in after the header pass: exit 1, naming the file and both steps",
      later.replaced && later.code === 1 && later.out === "" &&
        later.err.includes(later.live) && later.err.includes("step 200") &&
        later.err.includes("step 999"),
      `replaced ${later.replaced}, code ${later.code}: ${last(later.err)}`,
    );
    const foreign = await swapped(otherTok);
    check(
      "a file with another tokenizer swapped in: exit 1, naming the file",
      foreign.replaced && foreign.code === 1 && foreign.out === "" &&
        foreign.err.includes(foreign.live) && foreign.err.includes("tokenizer"),
      `replaced ${foreign.replaced}, code ${foreign.code}: ${last(foreign.err)}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} battery checks failed`);
console.log("battery: all checks passed");
