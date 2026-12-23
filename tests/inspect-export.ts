// `inspect --json` against `inspect`'s own text, and `export --copy-optstate`.
//
// The desktop app's model page reads `inspect --json` and never the prose, so
// the two must say the same thing: the resume flags above all, which the app
// passes to `pretrain --resume` without letting anyone edit them. Both are
// spawned the way the app spawns them, as CLI children.
//
// Run:  bun tests/inspect-export.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { CURRICULUM_SPECIALS } from "../src/data/chat.ts";
import { GGUFWriter, readGGUF } from "../src/gguf/gguf.ts";
import { serializeF32 } from "../src/gguf/quantize.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { readRunRecord, RUN_KEYS, type RunRecord } from "../src/train/run-record.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function cli(...args: string[]) {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
}

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-inspect-"));
try {
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const write = (name: string, specials?: string[], run?: RunRecord) => {
    const tok = new BPETokenizer();
    tok.train(text, 300, specials);
    const cfg = gemma3.tinyConfig(tok.vocabSize);
    const p = path.join(dir, name);
    fs.writeFileSync(
      p,
      gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, {
        quant: "f32",
        run,
      }).build(),
    );
    return p;
  };
  const RUN: RunRecord = {
    mode: "pretrain",
    step: 2500,
    steps: 5000,
    lr: Math.fround(0.01),
    auxLr: Math.fround(0.003),
    batch: 8,
    seqLen: 2048,
    loraRank: 0,
    data: "corpus.tokens",
    dataBytes: 123456789,
    tokenizer: "d".repeat(64),
    holdout: 0,
  };
  const plain = write("plain.gguf");
  const chat = write("chat.gguf", CURRICULUM_SPECIALS);
  const unfinished = write("unfinished.gguf", undefined, RUN);
  const finished = write("finished.gguf", undefined, { ...RUN, step: 5000 });

  console.log("=== inspect --json against the text ===");
  for (const [label, p, wantChatml] of [["plain", plain, false], ["chatml", chat, true]] as const) {
    const t = cli("inspect", "--model", p);
    const j = cli("inspect", "--model", p, "--json");
    check(
      `${label}: both forms exit 0`,
      t.code === 0 && j.code === 0,
      `${t.code}/${j.code} ${t.err}${j.err}`,
    );
    const json = JSON.parse(j.out);
    const resumeLine = t.out.match(/Resume with:\n {2}(.+)/)?.[1];
    check(
      `${label}: resume is the text's "Resume with:" line`,
      !!resumeLine && json.resume === resumeLine,
      json.resume,
    );
    check(
      `${label}: summary is the text's architecture line`,
      t.out.includes(`\n${json.summary}\n`),
      json.summary,
    );
    check(
      `${label}: parameter count matches the text (to 0.1M)`,
      t.out.includes(`${(json.parameterCount / 1e6).toFixed(1)}M parameters`),
    );
    check(
      `${label}: architecture, context and vocab match the metadata`,
      json.architecture === "gemma3" &&
        json.contextLength === json.metadata["gemma3.context_length"] &&
        json.metadata["tokenizer.ggml.tokens"] === `[${json.vocabSize} entries, omitted]`,
    );
    check(`${label}: chatml is ${wantChatml}`, json.chatml === wantChatml);
  }

  console.log("\n=== inspect prints the run record and continuation schedule ===");
  {
    const t = cli("inspect", "--model", unfinished);
    const j = cli("inspect", "--model", unfinished, "--json");
    const json = JSON.parse(j.out);
    check(
      "both forms exit 0 and print every run key",
      t.code === 0 && j.code === 0 &&
        Object.values(RUN_KEYS).every((k) =>
          t.out.includes(`${k} =`) && json.metadata[k] !== undefined
        ),
      t.err || j.err,
    );
    check(
      "the run values match the record",
      json.metadata["gguf_trainer.run.mode"] === "pretrain" &&
        json.metadata["gguf_trainer.run.step"] === 2500 &&
        json.metadata["gguf_trainer.run.steps"] === 5000 &&
        json.metadata["gguf_trainer.run.data"] === "corpus.tokens" &&
        json.metadata["gguf_trainer.run.data_bytes"] === 123456789 &&
        json.metadata["gguf_trainer.run.tokenizer"] === RUN.tokenizer,
    );
    const resumeLine = t.out.match(/Resume with:\n {2}(.+)/)?.[1];
    check(
      "an unfinished run's resume carries the recorded schedule flags",
      !!resumeLine && resumeLine.includes(
        "--steps 5000 --start-step 2500 --lr 0.01 --aux-lr 0.003 --batch 8 --seq-len 2048 --lora-rank 0",
      ) && json.resume === resumeLine,
      resumeLine,
    );
    const f = cli("inspect", "--model", finished, "--json");
    const fj = JSON.parse(f.out);
    check(
      "a finished run's resume does not append schedule flags",
      f.code === 0 && !fj.resume.includes("--steps") && !fj.resume.includes("--start-step"),
      fj.resume,
    );
  }

  console.log("\n=== export carries the run record ===");
  {
    const outRec = path.join(dir, "out-rec");
    fs.mkdirSync(outRec);
    const r = cli(
      "export",
      "--model",
      unfinished,
      "--name",
      "Rec",
      "--quants",
      "f32,q8_0",
      "--out-dir",
      outRec,
    );
    check("export exits 0", r.code === 0, r.err.trim());
    for (const quant of ["F32", "Q8_0"]) {
      const p = path.join(outRec, `Rec.${quant}.gguf`);
      const g = fs.existsSync(p) ? readGGUF(fs.readFileSync(p)) : null;
      const rec = g ? readRunRecord(g) : null;
      check(
        `${quant}: every run key is copied`,
        g !== null && rec !== null && rec.kind === "record" &&
          Object.values(RUN_KEYS).every((k) => g.metadata.has(k)) &&
          rec.record.step === RUN.step && rec.record.steps === RUN.steps &&
          Math.fround(rec.record.lr) === RUN.lr &&
          Math.fround(rec.record.auxLr) === RUN.auxLr && rec.record.data === RUN.data &&
          rec.record.dataBytes === RUN.dataBytes && rec.record.tokenizer === RUN.tokenizer,
      );
    }
  }

  console.log("\n=== inspect --card: every value from the file, its record or a measured file ===");
  {
    const rec = path.join(dir, "out-rec", "Rec.F32.gguf");
    const json = JSON.parse(cli("inspect", "--model", rec, "--json").out);
    const row = (card: string, label: string) =>
      card.match(new RegExp(`^\\| ${label} \\| (.*) \\|$`, "m"))?.[1];
    const section = (card: string, heading: string) =>
      card.split(`\n## ${heading}\n`)[1]?.split("\n## ")[0] ?? "";
    const n = (x: number) => x.toLocaleString("en-US");
    const dataCard = path.join(dir, "corpus.tokens.card.json");
    const textCard = {
      format: 1,
      kind: "text",
      file: "c.txt",
      bytes: 200000000,
      date: "2026-12-01T00:00:00.000Z",
      sha256: "e".repeat(64),
      docs: 1000,
      corpus: {
        sources: [{
          id: "org/stories",
          config: null,
          split: "train",
          field: "text",
          weight: 1,
          license: "apache-2.0",
          hubMainSha: "abc123",
        }],
        sizeMb: 200,
        parts: 1,
        part: 1,
        seed: 1,
        smoke: false,
      },
    };
    const tokensCard = {
      format: 1,
      kind: "tokens",
      file: "corpus.tokens",
      bytes: RUN.dataBytes,
      date: "2026-12-01T00:00:00.000Z",
      tokens: 61728394,
      docs: 1000,
      vocabSize: json.vocabSize,
      bytesPerToken: 2,
      tokenizer: RUN.tokenizer,
      sample: "Once upon a time",
      inputs: [{ path: "c.txt", bytes: 200000000, sha256: "e".repeat(64), card: textCard }],
    };
    fs.writeFileSync(dataCard, JSON.stringify(tokensCard));
    const evalLoss = path.join(dir, "loss.json");
    fs.writeFileSync(
      evalLoss,
      JSON.stringify({
        model: rec,
        data: "held.tokens",
        windows: 8,
        seqLen: 512,
        holdout: 0.05,
        seed: 1,
        lossChunk: 0,
        region: "tail",
        regionTokens: 9602,
        scoredTokens: 8 * 512,
        losses: [3.2, 3.22],
        loss: 3.21094,
        perplexity: 24.8003,
      }),
    );
    const evalChoice = path.join(dir, "piqa.json");
    const choice = {
      model: "Rec.F32.gguf",
      task: "piqa",
      shots: 0,
      limit: 200,
      chance: 0.5,
      items: 200,
      correct: 110,
      correctNorm: 115,
      acc: 0.55,
      accNorm: 0.575,
      seconds: 12,
    };
    fs.writeFileSync(evalChoice, JSON.stringify(choice));
    const cardPath = path.join(dir, "Rec.card.md");
    const r = cli(
      "inspect",
      "--model",
      rec,
      "--card",
      cardPath,
      "--data-card",
      dataCard,
      "--evals",
      `${evalLoss},${evalChoice}`,
    );
    const card = fs.existsSync(cardPath) ? fs.readFileSync(cardPath, "utf8") : "";
    check(
      "the card is written, and inspect says so",
      r.code === 0 && card !== "" &&
        r.out.includes(`Wrote card ${cardPath}`),
      r.err.trim(),
    );
    check(
      "its title is the file's general.name",
      card.startsWith(`# ${json.metadata["general.name"]}\n`),
    );
    check(
      "the model rows are inspect --json's facts",
      row(card, "Architecture") === json.architecture && row(card, "Shape") === json.summary &&
        row(card, "Parameters") === n(json.parameterCount) &&
        row(card, "Context length") === `${n(json.contextLength)} tokens` &&
        row(card, "Vocabulary") === `${n(json.vocabSize)} tokens` &&
        row(card, "ChatML specials") === (json.chatml ? "yes" : "no") &&
        row(card, "EOS token id") === String(json.metadata["tokenizer.ggml.eos_token_id"]),
      JSON.stringify([
        row(card, "Architecture"),
        row(card, "Parameters"),
        row(card, "Context length"),
      ]),
    );
    check(
      "the training rows are the run record's",
      row(card, "Mode") === "pretrain" && row(card, "Step") === "2,500 of 5,000 (unfinished)" &&
        // The checkpoint after step 2,500 holds 2,501 steps.
        row(card, "Tokens seen") ===
          `${n(2501 * 8 * 2048)} (steps trained x batch x sequence length)` &&
        row(card, "Batch") === "8" && row(card, "Sequence length") === "2,048" &&
        row(card, "Learning rate") === "0.01 (aux 0.003)" &&
        row(card, "LoRA rank") === "0 (all weights trained)" &&
        row(card, "Data") === `\`corpus.tokens\`, ${n(RUN.dataBytes)} bytes` &&
        row(card, "Tokenizer fingerprint") === `\`${RUN.tokenizer}\``,
      section(card, "Training"),
    );
    const data = section(card, "Data");
    check(
      "the data rows come from the data card, and its sources from the text card inside it",
      data.includes("`corpus.tokens.card.json`") && row(data, "Tokens") === n(61728394) &&
        row(data, "Vocabulary") === `${n(json.vocabSize)} tokens` &&
        row(data, "Bytes") === n(RUN.dataBytes) && row(data, "Kind") === "tokens" &&
        data.includes("| org/stories | apache-2.0 | `abc123` |"),
      data,
    );
    const evals = section(card, "Evaluation");
    check(
      "each eval result is a row, from its own file",
      evals.includes(
        "| eval-loss | `held.tokens` (tail, 9,602 tokens), 4,096 positions scored | loss 3.2109, perplexity 24.80 | `loss.json` |",
      ) &&
        evals.includes(
          "| eval-choice | piqa, 0-shot, 200 items | acc 55.0%, acc_norm 57.5% (chance 50.0%) | `piqa.json` |",
        ),
      evals,
    );
    const files = section(card, "Files");
    const size = (f: string) => n(fs.statSync(path.join(dir, "out-rec", f)).size);
    check(
      "the files are the exports beside it, with their measured sizes",
      files.includes(`| \`Rec.F32.gguf\` | ${size("Rec.F32.gguf")} bytes |`) &&
        files.includes(`| \`Rec.Q8_0.gguf\` | ${size("Rec.Q8_0.gguf")} bytes |`) &&
        !files.includes("F16"),
      files,
    );
    const j = cli("inspect", "--model", rec, "--json", "--card", path.join(dir, "j.card.md"));
    check(
      "with --json, stdout stays one JSON document",
      j.code === 0 && JSON.parse(j.out).parameterCount === json.parameterCount &&
        fs.existsSync(path.join(dir, "j.card.md")),
      j.err.trim(),
    );

    // Before #160 named regionTokens, scoredTokens held the region size: such a
    // file gets no count at all rather than the region size shown as scored.
    const oldLoss = path.join(dir, "old-loss.json");
    const { regionTokens: _, ...lossDoc } = JSON.parse(fs.readFileSync(evalLoss, "utf8"));
    fs.writeFileSync(oldLoss, JSON.stringify({ ...lossDoc, scoredTokens: 9602 }));
    const oldCard = path.join(dir, "old.card.md");
    const o = cli("inspect", "--model", rec, "--card", oldCard, "--evals", oldLoss);
    const oc = fs.existsSync(oldCard)
      ? section(fs.readFileSync(oldCard, "utf8"), "Evaluation")
      : "";
    check(
      "an eval-loss result without regionTokens shows no token count",
      o.code === 0 &&
        oc.includes(
          "| eval-loss | `held.tokens` (tail) | loss 3.2109, perplexity 24.80 | `old-loss.json` |",
        ) &&
        !oc.includes("9,602"),
      o.err.trim() || oc,
    );

    const plainCard = path.join(dir, "plain.card.md");
    const p = cli("inspect", "--model", plain, "--card", plainCard);
    const pc = fs.existsSync(plainCard) ? fs.readFileSync(plainCard, "utf8") : "";
    check(
      "a file without a run record marks training, data and evals as not recorded",
      p.code === 0 && section(pc, "Training").includes("Not recorded") &&
        section(pc, "Data").includes("Not recorded") &&
        section(pc, "Evaluation").includes("Not recorded") && row(pc, "Mode") === undefined &&
        row(pc, "Architecture") === "gemma3",
      p.err.trim() || pc,
    );

    const foreign = path.join(dir, "foreign.gguf");
    fs.writeFileSync(
      foreign,
      new GGUFWriter().meta_string("general.architecture", "mystery")
        .addTensor("w", [4, 3], serializeF32(new Float32Array(12))).build(),
    );
    const fj = JSON.parse(cli("inspect", "--model", foreign, "--json").out);
    const foreignCard = path.join(dir, "foreign.card.md");
    const f = cli("inspect", "--model", foreign, "--card", foreignCard);
    const fc = fs.existsSync(foreignCard) ? fs.readFileSync(foreignCard, "utf8") : "";
    check(
      'a foreign GGUF gets its measured facts and "unknown" for the rest',
      f.code === 0 && fc.startsWith("# foreign.gguf\n") &&
        row(fc, "Parameters") === n(fj.parameterCount) && fj.parameterCount === 12 &&
        row(fc, "Architecture") === "unknown" && row(fc, "Context length") === "unknown" &&
        row(fc, "Vocabulary") === "unknown" && row(fc, "EOS token id") === "unknown" &&
        section(fc, "Training").includes("Not recorded"),
      f.err.trim() || fc,
    );

    const refused = (label: string, want: string, ...extra: string[]) => {
      const out = path.join(dir, "refused.card.md");
      // A case that wrongly writes the card must not fail the cases after it.
      fs.rmSync(out, { force: true });
      const x = cli("inspect", "--model", rec, ...extra);
      check(
        `refused: ${label}`,
        x.code === 1 && x.err.includes(want) && !fs.existsSync(out),
        x.err.trim(),
      );
      return out;
    };
    const out = path.join(dir, "refused.card.md");
    refused("--evals without --card", "--evals and --data-card need --card", "--evals", evalLoss);
    const wrote = (name: string, doc: unknown) => {
      const f = path.join(dir, name);
      fs.writeFileSync(f, JSON.stringify(doc));
      return f;
    };
    refused(
      "a data card for other bytes",
      "does not match the run record",
      "--card",
      out,
      "--data-card",
      wrote("other.card.json", { ...tokensCard, bytes: RUN.dataBytes + 1 }),
    );
    refused(
      "a data card from another tokenizer",
      "tokenizer",
      "--card",
      out,
      "--data-card",
      wrote("tok.card.json", { ...tokensCard, tokenizer: "f".repeat(64) }),
    );
    refused(
      "a data card format this version does not read",
      "format",
      "--card",
      out,
      "--data-card",
      wrote("fmt.card.json", { ...tokensCard, format: 2 }),
    );
    refused(
      "an eval of another model",
      "scored other.gguf",
      "--card",
      out,
      "--evals",
      wrote("other-eval.json", { ...choice, model: "other.gguf" }),
    );
    refused(
      "an eval of another checkpoint step",
      "step 2000",
      "--card",
      out,
      "--evals",
      wrote("step-eval.json", { ...choice, step: 2000 }),
    );
    refused(
      "an eval of a file with no run step, for a checkpoint that has one",
      "no recorded step",
      "--card",
      out,
      "--evals",
      wrote("null-step-eval.json", { ...choice, step: null }),
    );
    refused(
      "a JSON file that is neither eval result",
      "is not an eval-loss or eval-choice --json result",
      "--card",
      out,
      "--evals",
      wrote("junk.json", { hello: 1 }),
    );
    fs.rmSync(out, { force: true });
    const noRecord = cli(
      "inspect",
      "--model",
      plain,
      "--card",
      out,
      "--data-card",
      dataCard,
    );
    check(
      "refused: a data card for a file with no run record to check it against",
      noRecord.code === 1 && noRecord.err.includes("no run record") && !fs.existsSync(out),
      noRecord.err.trim(),
    );
  }

  console.log("\n=== export --copy-optstate ===");
  const out = path.join(dir, "release");
  fs.mkdirSync(out);
  const optBytes = Uint8Array.from({ length: 1000 }, (_, i) => (i * 7) & 0xff);
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "Rel",
      "--quants",
      "f32",
      "--out-dir",
      out,
      "--copy-optstate",
    );
    check(
      "a missing sidecar is a usage error with a plain message",
      r.code === 1 && r.err.includes("there is no optimizer state at") &&
        !fs.existsSync(path.join(out, "Rel.F32.gguf")),
      r.err.trim(),
    );
  }
  fs.writeFileSync(`${plain}.optstate`, optBytes);
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "Rel",
      "--quants",
      "q8_0",
      "--out-dir",
      out,
      "--copy-optstate",
    );
    check(
      "without f32 in --quants it is a usage error, before any export",
      r.code === 1 && r.err.includes("needs f32 in --quants") &&
        !fs.existsSync(path.join(out, "Rel.Q8_0.gguf")),
      r.err.trim(),
    );
  }
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "Rel",
      "--quants",
      "f32,q8_0",
      "--out-dir",
      out,
      "--copy-optstate",
    );
    const target = path.join(out, "Rel.F32.gguf.optstate");
    check(
      "with the sidecar and f32, it is copied byte for byte beside the F32 file",
      r.code === 0 && fs.existsSync(target) &&
        Buffer.compare(fs.readFileSync(target), Buffer.from(optBytes)) === 0,
      r.err.trim(),
    );
    check("and the copy leaves no temp file behind", !fs.existsSync(`${target}.tmp`));
    check("and says what it did", r.out.includes("optimizer state copied from"));
  }
  {
    const r = cli(
      "export",
      "--model",
      plain,
      "--name",
      "NoCopy",
      "--quants",
      "f32",
      "--out-dir",
      out,
    );
    check(
      "without the flag, nothing is copied",
      r.code === 0 && !fs.existsSync(path.join(out, "NoCopy.F32.gguf.optstate")),
    );
  }
  {
    // Rel.F32.gguf.optstate is still there from the --copy-optstate export above.
    const r = cli("export", "--model", chat, "--name", "Rel", "--quants", "f32", "--out-dir", out);
    check(
      "re-exporting the F32 without the flag removes the sidecar an earlier export left",
      r.code === 0 && !fs.existsSync(path.join(out, "Rel.F32.gguf.optstate")),
      r.err.trim(),
    );
    check("and says so", r.out.includes("Removed Rel.F32.gguf.optstate"), r.out.trim());
  }
  {
    // A downloaded release, re-exported in place for its quants: the default
    // --quants include f32 and --out-dir defaults to the input's folder, so the
    // F32 output IS the input, and its sidecar belongs to it.
    const base = path.join(dir, "base");
    fs.mkdirSync(base);
    const model = path.join(base, "X.F32.gguf");
    fs.copyFileSync(plain, model);
    fs.writeFileSync(`${model}.optstate`, optBytes);
    const r = cli("export", "--model", model, "--name", "X");
    check(
      "re-exporting a release in place keeps its own sidecar, byte for byte",
      r.code === 0 && fs.existsSync(`${model}.optstate`) &&
        Buffer.compare(fs.readFileSync(`${model}.optstate`), Buffer.from(optBytes)) === 0,
      r.err.trim() || r.out.trim().split("\n").at(-1),
    );
    check(
      "and does not call it stale",
      !/Removed|stale/.test(r.out),
      r.out.trim().split("\n").at(-1),
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== inspect and export checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} inspect/export failures`);
