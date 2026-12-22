// `corpus --source` takes a comma-separated, weighted list of datasets, so a
// custom blend goes through the same weighted download, one shuffle and one
// data card as the built-in blend. A malformed entry is refused before any
// download. Parsing and budgets are pure; the fake Hub below covers the run.
//
// Run: bun --no-install tests/corpus-sources.ts

import { existsSync, readFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parse, UsageError } from "../src/cli/args.ts";
import { corpusCommand, parseSources, sourceBudgets } from "../src/commands/corpus.ts";
import { cardPath } from "../src/data/card.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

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

// 1. Parsing: weights are relative, a weightless entry is weight 1 (as a single
//    --source was), and split stays "train".
const two = parseSources("a/x:default:text:0.7,b/y:python:content:0.3");
ok(
  same(two, [
    { id: "a/x", config: "default", split: "train", field: "text", weight: 0.7 },
    { id: "b/y", config: "python", split: "train", field: "content", weight: 0.3 },
  ]),
  `a weighted list parses to sources: ${JSON.stringify(two)}`,
);
ok(
  same(parseSources("a/x:default:text"), [
    { id: "a/x", config: "default", split: "train", field: "text", weight: 1 },
  ]),
  "a single weightless entry keeps today's meaning",
);
ok(
  same(parseSources("a/x:default:text,b/y:python:content"), [
    { id: "a/x", config: "default", split: "train", field: "text", weight: 1 },
    { id: "b/y", config: "python", split: "train", field: "content", weight: 1 },
  ]),
  "weightless entries in a list are weight 1 each",
);
ok(
  parseSources("a/x:default:text:2,b/y:python:content:1").length === 2,
  "integer weights parse",
);

// 2. Per-source budgets: weight over the sum of the weights, of the part size.
const budgets = sourceBudgets(two, 100);
ok(
  same(budgets, [70e6, 30e6]),
  `budgets split by weight share: ${JSON.stringify(budgets)}`,
);
ok(
  same(sourceBudgets(parseSources("a/x:default:text:3,b/y:python:content:1"), 40), [30e6, 10e6]),
  "budgets use the weight sum, not the weights as fractions",
);
ok(
  same(sourceBudgets(parseSources("a/x:default:text"), 10), [10e6]),
  "a single source gets the whole budget",
);
let hugeSumRefused = "";
try {
  sourceBudgets(
    parseSources("a/x:default:text:1e308,b/y:python:content:1e308"),
    1,
  );
} catch (e) {
  ok(e instanceof UsageError, "a non-finite weight sum must throw UsageError");
  hugeSumRefused = (e as Error).message;
}
ok(
  hugeSumRefused.includes("finite"),
  `a non-finite weight sum is refused: ${hugeSumRefused}`,
);

// 3. Malformed entries are refused, naming the entry, before any download.
for (
  const bad of [
    "a/x:default", // missing field
    "a/x", // missing config and field
    "a/x:default:text:0", // zero weight
    "a/x:default:text:-0.5", // negative weight
    "a/x:default:text:heavy", // weight not a number
    "a/x:default:text:0.5:extra", // too many parts
    "a/x:default:text,", // empty entry
    "", // empty --source
  ]
) {
  let refused = "";
  try {
    parseSources(bad);
  } catch (e) {
    ok(e instanceof UsageError, `parseSources(${JSON.stringify(bad)}) must throw UsageError`);
    refused = (e as Error).message;
  }
  ok(refused.length > 0, `parseSources must refuse ${JSON.stringify(bad)}`);
  ok(
    refused.includes(bad.split(",")[0] ?? "") || refused.includes(bad),
    `the refusal must name the entry ${JSON.stringify(bad)}: ${refused}`,
  );
}
for (
  const dup of ["a/x:default:text:0.5,a/x:default:other:0.5", "a/x:default:text,a/x:default:text"]
) {
  let refused = "";
  try {
    parseSources(dup);
  } catch (e) {
    refused = (e as Error).message;
  }
  ok(refused.includes("a/x"), `a repeated dataset and config is refused, naming it: ${refused}`);
}
ok(
  parseSources("a/x:default:text,b/y:python:content").length === 2,
  "different datasets are not duplicates",
);

// 4. The CLI refuses a bad --source with exit 1 and writes nothing.
const dir = await mkdtemp(join(tmpdir(), "gguf-corpus-sources-"));
const realFetch = globalThis.fetch;
const realLog = console.log;
try {
  const badOut = join(dir, "bad.txt");
  const bad = await cli([
    "corpus",
    "--source",
    "a/x:default:text:0",
    "--size-mb",
    "1",
    "--out",
    badOut,
  ]);
  ok(
    bad.code === 1 && bad.err.includes("a/x:default:text:0") && !existsSync(badOut),
    `a bad weight exits 1 naming the entry and writes nothing: ${JSON.stringify(bad)}`,
  );
  const emptyOut = join(dir, "empty.txt");
  const empty = await cli([
    "corpus",
    "--source",
    "",
    "--size-mb",
    "0",
    "--out",
    emptyOut,
  ]);
  ok(
    empty.code === 1 && empty.err.includes("--source must be") && !existsSync(emptyOut),
    `an explicitly empty --source is refused before other validation: ${JSON.stringify(empty)}`,
  );

  // 5. A weighted list against a fake Hub: both sources download, each with
  //    its own field, and the card lists both with their weights.
  const docsFor = (tag: string) =>
    Array.from(
      { length: 80 },
      (_, i) => JSON.stringify({ text: `${tag} ${i} ` + "is long enough to keep. ".repeat(6) }),
    ).join("\n");
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input instanceof Request ? input.url : input);
    const api = url.match(/^https:\/\/huggingface\.co\/api\/datasets\/(.+)$/);
    if (api) return Response.json({ cardData: { license: "mit" }, sha: "rev1" });
    const pq = url.match(/^https:\/\/datasets-server\.huggingface\.co\/parquet\?dataset=(.+)$/);
    if (pq) {
      const id = decodeURIComponent(pq[1]);
      return Response.json({
        parquet_files: ["default", "python"].map((config) => ({
          config,
          split: "train",
          url: `https://files.test/${id}/${config}`,
        })),
      });
    }
    if (url === "https://files.test/a/x/default") return new Response(docsFor("stories"));
    if (url === "https://files.test/b/y/python") return new Response(docsFor("code"));
    throw new Error(`unexpected fetch in test: ${url}`);
  }) as typeof fetch;
  console.log = () => {};
  // 0.004 MB = 4000 chars per part; each doc is ~200 chars, so ~14 docs per
  // source at these weights: enough for the tail check below to be stable.
  const out = join(dir, "blend.txt");
  await corpusCommand.run(
    parse(corpusCommand, [
      "--source",
      "a/x:default:text:0.7,b/y:python:content:0.3",
      "--size-mb",
      "0.004",
      "--seed",
      "2",
      "--out",
      out,
    ]),
  );
  const text = readFileSync(out, "utf8");
  const docs = text.split("<|endoftext|>").map((d) => d.trim()).filter(Boolean);
  const stories = docs.filter((d) => d.startsWith("stories")).length;
  const code = docs.filter((d) => d.startsWith("code")).length;
  ok(stories > 0 && code > 0, `both sources appear in the blend: ${stories} stories, ${code} code`);
  ok(
    stories > code,
    `the heavier source must get the larger share: ${stories} stories vs ${code} code`,
  );
  // A fixed seed makes the two-document tail deterministic. The shuffle is over
  // the whole file, so the tail holds both sources rather than only the last download.
  const tail = docs.slice(-Math.max(2, Math.ceil(docs.length * 0.01)));
  ok(
    tail.some((d) => d.startsWith("stories")) && tail.some((d) => d.startsWith("code")),
    `the tail must contain both sources: ${JSON.stringify(tail)}`,
  );
  const card = JSON.parse(readFileSync(cardPath(out), "utf8"));
  ok(
    same(card.corpus.sources, [
      {
        id: "a/x",
        config: "default",
        split: "train",
        field: "text",
        weight: 0.7,
        license: "mit",
        hubMainSha: "rev1",
      },
      {
        id: "b/y",
        config: "python",
        split: "train",
        field: "content",
        weight: 0.3,
        license: "mit",
        hubMainSha: "rev1",
      },
    ]),
    `the card lists every source with its weight: ${JSON.stringify(card.corpus.sources)}`,
  );
  console.log = realLog;
  console.log("corpus-sources: all assertions passed");
} finally {
  globalThis.fetch = realFetch;
  console.log = realLog;
  await rm(dir, { recursive: true, force: true });
}
