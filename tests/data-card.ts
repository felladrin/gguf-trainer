// Data cards: `corpus` writes <part>.card.json beside each text part and
// `tokenize` writes <prefix>.tokens.card.json, so a corpus can say what it is
// after the download. Every number on a card is read from the files, and the
// license comes from the dataset's Hub metadata, "unknown" where it has none.
//
// `corpus` runs in-process with fetch replaced, so no network is used.
//
// Run: bun --no-install tests/data-card.ts

import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { homedir, tmpdir } from "node:os";
import { basename, join } from "node:path";
import { parse } from "../src/cli/args.ts";
import { corpusCommand } from "../src/commands/corpus.ts";
import { cardPath, fileSha256 } from "../src/data/card.ts";
import { licenseOf } from "../src/data/hf.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { tokenBytes } from "../src/data/tokens.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const sha = (path: string) =>
  new Bun.CryptoHasher("sha256").update(readFileSync(path)).digest("hex");
const readJSON = (path: string) => JSON.parse(readFileSync(path, "utf8"));

async function cli(args: string[]): Promise<{ code: number; out: string; err: string }> {
  const proc = Bun.spawn(["bun", "--no-install", "cli.ts", ...args], {
    cwd: import.meta.dir + "/..",
    stdout: "pipe",
    stderr: "pipe",
  });
  const [code, out, err] = await Promise.all([
    proc.exited,
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
  ]);
  return { code, out, err };
}

// 1. License from the Hub's dataset metadata: a string, a list, or nothing.
ok(licenseOf({ cardData: { license: "apache-2.0" } }) === "apache-2.0", "a string license");
ok(licenseOf({ cardData: { license: ["odc-by", "mit"] } }) === "odc-by, mit", "a list license");
for (const meta of [{ cardData: {} }, {}, { cardData: { license: [] } }, { cardData: null }]) {
  ok(licenseOf(meta) === "unknown", `no license must read "unknown": ${JSON.stringify(meta)}`);
}

const dir = await mkdtemp(join(tmpdir(), "gguf-data-card-"));
const realFetch = globalThis.fetch;
const realLog = console.log;
try {
  // 2. The file hash, against a known digest and across read chunks.
  const abc = join(dir, "abc.bin");
  writeFileSync(abc, "abc");
  ok(
    (await fileSha256(abc)) ===
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    "sha256 of abc",
  );
  const big = join(dir, "big.bin");
  // Past the 8 MiB read chunk, so a hash of the first chunk alone differs.
  writeFileSync(big, new Uint8Array((9 << 20) + 123).map((_, i) => (i * 2654435761) >>> 24));
  ok((await fileSha256(big)) === sha(big), "sha256 of a file larger than one read chunk");

  // 3. `corpus` with --source, against a fake Hub.
  const doc = (i: number) => `Document ${i} ` + "is long enough to keep. ".repeat(6);
  const rows = Array.from({ length: 60 }, (_, i) => JSON.stringify({ text: doc(i) })).join("\n");
  const meta: Record<string, unknown> = {
    "o/lic": { cardData: { license: ["odc-by"] }, sha: "rev123" },
    "o/nolic": { cardData: {}, sha: "rev456" },
  };
  const fetched: string[] = [];
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input instanceof Request ? input.url : input);
    fetched.push(url);
    const api = url.match(/^https:\/\/huggingface\.co\/api\/datasets\/(.+)$/);
    if (api) {
      const m = meta[api[1]];
      return m ? Response.json(m) : new Response("not found", { status: 404 });
    }
    const pq = url.match(/^https:\/\/datasets-server\.huggingface\.co\/parquet\?dataset=(.+)$/);
    if (pq) {
      const id = decodeURIComponent(pq[1]);
      return Response.json({
        parquet_files: [{
          config: "default",
          split: "train",
          url: `https://files.test/${id}.jsonl`,
        }],
      });
    }
    if (url.startsWith("https://files.test/")) return new Response(rows);
    throw new Error(`unexpected fetch in test: ${url}`);
  }) as typeof fetch;
  console.log = () => {};
  const corpus = async (argv: string[]) => {
    await corpusCommand.run(parse(corpusCommand, argv));
  };

  const out = join(dir, "blend.txt");
  const t0 = Date.now();
  await corpus([
    "--source",
    "o/lic:default:text",
    "--size-mb",
    "0.002",
    "--parts",
    "2",
    "--seed",
    "7",
    "--out",
    out,
  ]);
  const parts = [join(dir, "blend-p1.txt"), join(dir, "blend-p2.txt")];
  const partCards = parts.map((p) => readJSON(cardPath(p)));
  for (let i = 0; i < parts.length; i++) {
    const c = partCards[i], p = parts[i];
    const text = readFileSync(p, "utf8");
    const want = {
      format: 1,
      kind: "text",
      file: basename(p),
      bytes: statSync(p).size,
      sha256: sha(p),
      docs: text.split("<|endoftext|>").length - 1,
      corpus: {
        sources: [{
          id: "o/lic",
          config: "default",
          split: "train",
          field: "text",
          weight: 1,
          license: "odc-by",
          hubMainSha: "rev123",
        }],
        sizeMb: 0.002,
        parts: 2,
        part: i + 1,
        seed: 7,
        smoke: false,
      },
    };
    const { date, ...rest } = c;
    ok(
      same(rest, want),
      `part ${i + 1} card:\n${JSON.stringify(rest)}\nwant\n${JSON.stringify(want)}`,
    );
    const when = Date.parse(date);
    ok(when >= t0 - 1000 && when <= Date.now(), `the card's date must be this run's: ${date}`);
    ok(want.docs > 0, "the fixture must have produced documents");
  }

  const one = join(dir, "one.txt");
  await corpus(["--source", "o/nolic:default:text", "--size-mb", "0.002", "--out", one]);
  ok(
    readJSON(cardPath(one)).corpus.sources[0].license === "unknown" &&
      readJSON(cardPath(one)).corpus.sources[0].hubMainSha === "rev456",
    `a dataset with no license must say "unknown": ${readFileSync(cardPath(one), "utf8")}`,
  );

  // A dataset whose metadata cannot be read stops before anything is downloaded.
  fetched.length = 0;
  let refused = "";
  await corpus([
    "--source",
    "o/missing:default:text",
    "--size-mb",
    "0.002",
    "--out",
    join(dir, "m.txt"),
  ])
    .catch((e) => (refused = String(e)));
  ok(
    refused.includes("o/missing") && !existsSync(join(dir, "m.txt")) &&
      !fetched.some((u) => u.startsWith("https://files.test/")),
    `unreadable metadata must stop the run before the download: ${refused}`,
  );
  // The old card goes before the part is touched: when writing the part fails
  // (here the path is a directory), no card is left claiming the old contents.
  const dirPart = join(dir, "dirpart.txt");
  mkdirSync(dirPart);
  writeFileSync(cardPath(dirPart), '{"format":1,"kind":"text"}');
  let writeFailed = false;
  await corpus(["--source", "o/lic:default:text", "--size-mb", "0.002", "--out", dirPart])
    .catch(() => (writeFailed = true));
  ok(
    writeFailed && !existsSync(cardPath(dirPart)),
    "a failed part write must not keep the old card",
  );
  globalThis.fetch = realFetch;
  console.log = realLog;

  // 4. `tokenize` over the two parts: the token card, with each part's card inside.
  const tok = new BPETokenizer();
  tok.train(readFileSync(parts[0], "utf8"), 300);
  const tokJson = join(dir, "base.tokenizer.json");
  writeFileSync(tokJson, JSON.stringify(tok.export()));
  const prefix = join(dir, "data");
  const t = await cli([
    "tokenize",
    "--text",
    parts.join(","),
    "--out",
    prefix,
    "--tokenizer",
    tokJson,
  ]);
  ok(t.code === 0, `tokenize failed: ${t.err || t.out}`);
  const tokensPath = `${prefix}.tokens`;
  const tc = readJSON(cardPath(tokensPath));
  const bpt = tokenBytes(tok.vocabSize);
  const firstDoc = readFileSync(parts[0], "utf8").split("<|endoftext|>")[0].trim();
  const docTexts = parts.flatMap((p) =>
    readFileSync(p, "utf8").split("<|endoftext|>").map((d) => d.trim()).filter((d) => d)
  );
  const idBytes = readFileSync(tokensPath);
  const fileIds = Array.from(
    { length: idBytes.length / bpt },
    (_, i) => bpt === 2 ? idBytes.readUInt16LE(2 * i) : idBytes.readUInt32LE(4 * i),
  );
  const want = {
    format: 1,
    kind: "tokens",
    file: "data.tokens",
    bytes: statSync(tokensPath).size,
    tokens: statSync(tokensPath).size / bpt,
    docs: partCards[0].docs + partCards[1].docs,
    vocabSize: tok.vocabSize,
    bytesPerToken: bpt,
    tokenizer: readJSON(`${tokensPath}.id`).tokenizer,
    sample: firstDoc.slice(0, 500),
    // The diagnostics, worked out again from the parts and the token file.
    textBytesPerToken: docTexts.reduce((a, d) => a + Buffer.byteLength(d), 0) /
      (statSync(tokensPath).size / bpt),
    vocabCoverage: new Set(fileIds).size / tok.vocabSize,
    specialCounts: { "<|endoftext|>": docTexts.length },
    duplicateDocs: docTexts.length - new Set(docTexts).size,
    // Beside the token card, so each is named relative to it.
    inputs: parts.map((p, i) => ({
      path: basename(p),
      bytes: statSync(p).size,
      sha256: sha(p),
      card: partCards[i],
    })),
  };
  const { date: tdate, ...trest } = tc;
  ok(same(trest, want), `token card:\n${JSON.stringify(trest)}\nwant\n${JSON.stringify(want)}`);
  ok(!Number.isNaN(Date.parse(tdate)), `the token card needs a date: ${tdate}`);

  // The card is meant to be shared, so it names its inputs the way the run
  // manifest does: relative through a shareable folder, else by name alone.
  // Inputs in the home folder and a card in the OS temp folder share only the
  // filesystem root, so each input is stored by name, and neither folder shows.
  const home = await mkdtemp(join(homedir(), ".gguf-data-card-"));
  try {
    const homePart = join(home, "home-part.txt");
    writeFileSync(homePart, readFileSync(parts[0]));
    const sub = join(dir, "sub");
    mkdirSync(sub);
    const priv = await cli([
      "tokenize",
      "--text",
      `${homePart},${parts[1]}`,
      "--out",
      join(sub, "priv"),
      "--tokenizer",
      tokJson,
    ]);
    const text = existsSync(cardPath(join(sub, "priv.tokens")))
      ? readFileSync(cardPath(join(sub, "priv.tokens")), "utf8")
      : "";
    const stored = text === "" ? [] : JSON.parse(text).inputs.map((i: { path: string }) => i.path);
    ok(
      priv.code === 0 && same(stored, ["home-part.txt", "../blend-p2.txt"]) &&
        !text.includes(homedir()) && !text.includes(dir),
      `the token card names no home or temp folder: ${JSON.stringify(stored)} ${priv.err}`,
    );
  } finally {
    await rm(home, { recursive: true, force: true });
  }

  // A text file nobody wrote a card for still gets a token card; its input says so.
  const plain = join(dir, "plain.txt");
  writeFileSync(plain, "A hand-written corpus line.<|endoftext|>Another one.");
  const p2 = await cli([
    "tokenize",
    "--text",
    plain,
    "--out",
    join(dir, "plain"),
    "--tokenizer",
    tokJson,
  ]);
  ok(p2.code === 0, `tokenize of a card-less text failed: ${p2.err || p2.out}`);
  const pc = readJSON(cardPath(join(dir, "plain.tokens")));
  ok(
    pc.inputs[0].card === null && pc.sample === "A hand-written corpus line.",
    `a card-less input must read card: null: ${JSON.stringify(pc.inputs)}`,
  );

  // A rewrite that dies before its checks pass leaves the previous token file,
  // its stamp and its card exactly as they were (#199): the card still
  // describes the file beside it. No .part file is left either.
  const plainTokens = join(dir, "plain.tokens");
  const kept = [plainTokens, `${plainTokens}.id`, cardPath(plainTokens)].map((p) =>
    readFileSync(p)
  );
  const empty = join(dir, "empty.txt");
  writeFileSync(empty, "");
  const failed = await cli([
    "tokenize",
    "--text",
    `${plain},${empty}`,
    "--out",
    join(dir, "plain"),
    "--tokenizer",
    tokJson,
  ]);
  ok(failed.code !== 0, "tokenize with an empty part must fail");
  ok(
    [plainTokens, `${plainTokens}.id`, cardPath(plainTokens)].every((p, i) =>
      readFileSync(p).equals(kept[i])
    ) && !existsSync(`${plainTokens}.part`),
    "a failed rewrite leaves the previous tokens, stamp and card as they were",
  );

  // A part changed after `corpus` wrote its card no longer is what the card
  // describes: tokenize refuses it, naming both hashes, before encoding.
  const edited = join(dir, "edited.txt");
  writeFileSync(edited, readFileSync(parts[0]));
  writeFileSync(cardPath(edited), readFileSync(cardPath(parts[0])));
  writeFileSync(edited, "A completely different text now.<|endoftext|>");
  const stalePart = await cli([
    "tokenize",
    "--text",
    edited,
    "--out",
    join(dir, "ed"),
    "--tokenizer",
    tokJson,
  ]);
  ok(
    stalePart.code === 1 && stalePart.err.includes(cardPath(edited)) &&
      stalePart.err.includes(partCards[0].sha256) && stalePart.err.includes(sha(edited)) &&
      !existsSync(join(dir, "ed.tokens")),
    `a part that no longer matches its card must exit 1 naming both hashes, before writing: ${stalePart.err}`,
  );

  // A broken input card is refused, by name, before anything is encoded.
  writeFileSync(cardPath(plain), "{ not json");
  const broken = await cli([
    "tokenize",
    "--text",
    plain,
    "--out",
    join(dir, "br"),
    "--tokenizer",
    tokJson,
  ]);
  ok(
    broken.code === 1 && broken.err.includes(cardPath(plain)) &&
      !existsSync(join(dir, "br.tokens")),
    `a broken input card must exit 1 naming it, before writing tokens: ${broken.err}`,
  );

  console.log("data-card: all assertions passed");
} finally {
  globalThis.fetch = realFetch;
  console.log = realLog;
  await rm(dir, { recursive: true, force: true });
}
