// `corpus` with no --source runs the built-in blend, so its sources must be
// well formed and weighted as the code expects. And a source that cannot be
// read must stop the run before the first download: a dataset the Datasets
// Server will not serve once made the default blend fetch its web and
// textbook shares and then fail on the code share.
//
// Run: bun --no-install tests/corpus-blend.ts

import { existsSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parse, UsageError } from "../src/cli/args.ts";
import { BLEND, corpusCommand, parseSources, SMOKE, type Source } from "../src/commands/corpus.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

// 1. Every built-in source is a valid --source entry (so it parses back to
//    itself, and no dataset and config repeats), names a Hub "owner/name"
//    dataset, and each list's weights sum to 1.
for (const [name, list] of [["BLEND", BLEND], ["SMOKE", SMOKE]] as [string, Source[]][]) {
  const spec = list.map((s) => `${s.id}:${s.config}:${s.field}:${s.weight}`).join(",");
  ok(same(parseSources(spec), list), `${name} must round-trip through parseSources: ${spec}`);
  for (const s of list) {
    ok(/^[^/\s]+\/[^/\s]+$/.test(s.id), `${name} source id ${s.id} must be "owner/name"`);
    ok(s.split === "train", `${name} source ${s.id} must read the train split`);
  }
  const sum = list.reduce((a, s) => a + s.weight, 0);
  ok(Math.abs(sum - 1) < 1e-9, `${name} weights must sum to 1, got ${sum}`);
}

// 2. A source that cannot be read stops the default blend before any download.
//    The fake Hub answers every metadata request, lists data files for every
//    source but the LAST one, and records every data file fetched. The last
//    source is the one a lazy listing would reach only after the others had
//    downloaded.
const last = BLEND[BLEND.length - 1];
const docs = Array.from(
  { length: 40 },
  (_, i) => JSON.stringify({ text: `doc ${i} ` + "long enough to keep. ".repeat(8) }),
).join("\n");
const realFetch = globalThis.fetch;
const realLog = console.log;
const dir = await mkdtemp(join(tmpdir(), "gguf-corpus-blend-"));

async function runBlendWith(
  lastListing: () => Response,
  lastTree: () => Response,
): Promise<{ error: Error | null; downloads: string[]; out: string }> {
  const downloads: string[] = [];
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = String(input instanceof Request ? input.url : input);
    const tree = url.match(/^https:\/\/huggingface\.co\/api\/datasets\/(.+)\/tree\/main/);
    if (tree) {
      if (tree[1] === last.id) return lastTree();
      throw new Error(`unexpected tree listing in test: ${url}`);
    }
    if (/^https:\/\/huggingface\.co\/api\/datasets\//.test(url)) {
      return Response.json({ cardData: { license: "mit" }, sha: "rev1" });
    }
    const pq = url.match(/^https:\/\/datasets-server\.huggingface\.co\/parquet\?dataset=(.+)$/);
    if (pq) {
      const id = decodeURIComponent(pq[1]);
      if (id === last.id) return lastListing();
      const src = BLEND.find((s) => s.id === id)!;
      return Response.json({
        parquet_files: [{
          config: src.config,
          split: src.split,
          url: `https://files.test/${id}/data.jsonl`,
        }],
      });
    }
    if (url.startsWith("https://files.test/")) {
      downloads.push(url);
      return new Response(docs);
    }
    throw new Error(`unexpected fetch in test: ${url}`);
  }) as typeof fetch;
  const out = join(dir, `blend-${Math.random().toString(36).slice(2)}.txt`);
  console.log = () => {};
  try {
    await corpusCommand.run(parse(corpusCommand, ["--size-mb", "0.004", "--out", out]));
    return { error: null, downloads, out };
  } catch (e) {
    return { error: e as Error, downloads, out };
  } finally {
    console.log = realLog;
    globalThis.fetch = realFetch;
  }
}

try {
  // 2a. The Datasets Server refuses the listing, as it does for a dataset that
  //     ships a loading script: the run fails naming the source, having
  //     downloaded nothing and written nothing.
  const refused = await runBlendWith(
    () =>
      new Response(
        JSON.stringify({
          error: "Cannot get the config names for the dataset.",
          cause_message: "Dataset scripts are no longer supported, but found x.py",
        }),
        { status: 501, statusText: "Not Implemented" },
      ),
    () => {
      throw new Error("a refused listing must not fall back to the repo tree");
    },
  );
  ok(
    refused.downloads.length === 0,
    `nothing may be downloaded before every source is listed: ${JSON.stringify(refused.downloads)}`,
  );
  ok(refused.error !== null, "a source whose listing is refused must fail the run");
  ok(
    refused.error!.message.includes(`cannot list the data files of ${last.id}`) &&
      refused.error!.message.includes("501"),
    `the error must name the source and the refusal: ${refused.error!.message}`,
  );
  ok(!existsSync(refused.out), "a refused source must leave no output file");

  // 2b. A source with no Parquet and no data files in its repo is refused as
  //     a usage error, also before any download.
  const empty = await runBlendWith(
    () => Response.json({ parquet_files: [] }),
    () => Response.json([]),
  );
  ok(
    empty.downloads.length === 0,
    `nothing may be downloaded for an empty source either: ${JSON.stringify(empty.downloads)}`,
  );
  ok(
    empty.error instanceof UsageError &&
      empty.error.message.includes(`no data files for ${last.id}`),
    `a source with no data files is a usage error naming it: ${empty.error?.message}`,
  );
  ok(!existsSync(empty.out), "an empty source must leave no output file");

  console.log("corpus-blend: all assertions passed");
} finally {
  globalThis.fetch = realFetch;
  console.log = realLog;
  await rm(dir, { recursive: true, force: true });
}
