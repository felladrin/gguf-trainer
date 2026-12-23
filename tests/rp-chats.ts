// Standalone assert check for the dual-format corpus builder: the two arms a
// PIPPA row can become, the identity scrubbing, and the Hub reads against a fake
// fetch (which files, in which order, and that a source that cannot be read stops
// the build). Nothing is downloaded; importing the module must not run main.
//
// Run:  bun tests/rp-chats.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import {
  type ChatRow,
  fromHub,
  main,
  mulberry32,
  parsePippa,
  pippaToChatML,
  pippaToTranscript,
  scrubSystem,
  toChatRow,
  usefulExamples,
  USER_LABELS,
} from "../scripts/build-rp-chats.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

const ROW = {
  bot_name: "Iris",
  bot_description: "A cartographer who has never left {{char}}'s island.",
  bot_definitions: "{{char}}: The map is not the shore.\nEND_OF_DIALOG\n{{user}}: Show me.",
  conversation: [
    {
      message: "The tide chart says you are late, and the tide does not keep notes for anyone.",
      is_human: false,
    },
    {
      message: "I brought the ink you asked for, all four jars of it, wrapped in oilcloth.",
      is_human: true,
    },
    {
      message: "Set it by the window where the light is even, and do not spill a drop of it.",
      is_human: false,
    },
    { message: "What are you drawing there, at the edge of the big sheet?", is_human: true },
    { message: "The reef, before it moves again. It always moves again.", is_human: false },
  ],
};

const parsed = parsePippa(ROW)!;
ok(parsed !== null, "a well-formed PIPPA row must parse");
ok(parsed.character === "Iris", "the character name comes from bot_name");
ok(
  parsed.persona === "A cartographer who has never left Iris's island.",
  `placeholders must resolve: ${parsed.persona}`,
);
ok(!parsed.examples.includes("END_OF_DIALOG"), "example separators must be normalized away");
ok(parsed.turns.length === 5, `expected 5 turns, got ${parsed.turns.length}`);

// --- Rejections -------------------------------------------------------------

ok(parsePippa({ ...ROW, bot_name: "" }) === null, "a nameless card must reject");
ok(
  parsePippa({ ...ROW, conversation: ROW.conversation.slice(0, 2) }) === null,
  "a two-turn log is below the floor",
);

// --- The ChatML arm ---------------------------------------------------------

const chat = pippaToChatML(parsed)!;
ok(chat.format === undefined, "the ChatML arm carries no format tag");
ok(chat.messages[0].role === "system", "the persona goes in a system turn");
ok(chat.messages[0].content.startsWith("You are Iris."), "the system turn addresses the model");
ok(chat.messages[1].role === "user", "a chat exchange opens on the human");
ok(
  chat.messages[chat.messages.length - 1].role === "assistant",
  "it must close on the character, or there is nothing to supervise",
);
for (let i = 2; i < chat.messages.length; i++) {
  ok(chat.messages[i].role !== chat.messages[i - 1].role, `roles repeat at ${i}`);
}

// Consecutive same-side turns merge rather than rendering as two blocks in a row.
const doubled = parsePippa({
  ...ROW,
  conversation: [
    {
      message: "First half of a thought that got sent before it was finished, as they do.",
      is_human: true,
    },
    {
      message: "Second half, same speaker, arriving a moment later on its own line.",
      is_human: true,
    },
    {
      message: "A reply that waited for both halves before saying anything at all.",
      is_human: false,
    },
  ],
})!;
const merged = pippaToChatML(doubled)!;
ok(merged.messages.length === 3, `expected system+user+assistant, got ${merged.messages.length}`);
ok(merged.messages[1].content.includes("First half"), "the merged turn keeps the first half");
ok(merged.messages[1].content.includes("Second half"), "the merged turn keeps the second half");

// --- The transcript arm -----------------------------------------------------

const tx = pippaToTranscript(parsed, 0.99, "Marcus")!;
ok(tx.format === "transcript", "the transcript arm is tagged");
ok(tx.user_label === "Marcus", "the human label is the caller's");
ok(tx.character === "Iris", "the character name carries through");
ok(
  tx.messages[tx.messages.length - 1].role === "assistant",
  "the document must end on the target reply",
);

// The cut point actually moves: an early cut must not carry the late turns.
const early = pippaToTranscript(parsed, 0, "You")!;
const lateText = early.messages.map((m) => m.content).join(" ");
ok(!lateText.includes("The reef, before it moves again."), "an early cut must stop early");
ok(
  tx.messages.map((m) => m.content).join(" ").includes("The reef, before it moves again."),
  "a late cut must reach the last turn",
);

ok(
  USER_LABELS.filter((l) => l === "You").length * 2 > USER_LABELS.length,
  "You stays the majority",
);
ok(new Set(USER_LABELS).size > 1, "one literal label is what taught the old models to say You:");

// --- Foreign identity -------------------------------------------------------

ok(
  scrubSystem("You are an AI assistant named Claude created by Anthropic.") === null,
  "a system prompt claiming another product's identity must be dropped",
);
ok(scrubSystem("You are a helpful assistant.") === "You are a helpful assistant.", "plain kept");

const scrubbed = toChatRow({
  conversations: [
    { from: "system", value: "You are Claude, made by Anthropic." },
    { from: "human", value: "Hi." },
    { from: "gpt", value: "Hello." },
  ],
})!;
ok(scrubbed.messages.length === 2, "the scrubbed system turn leaves the exchange intact");
ok(scrubbed.messages[0].role === "user", "the exchange still opens on the human");

// --- Row shapes -------------------------------------------------------------

const pairs = toChatRow({ prompt: "Write a chapter.", chosen: "It was a dark night." })!;
ok(pairs.messages.length === 2, "prompt/chosen pairs become a two-turn exchange");
ok(pairs.messages[1].content === "It was a dark night.", "the chosen side is the target");
ok(toChatRow({ prompt: "x", rejected: "y" }) === null, "a row with no chosen side is unusable");
ok(
  toChatRow({ messages: [{ role: "user", content: "unanswered" }] }) === null,
  "a row that never reaches an assistant turn has nothing to supervise",
);

// --- Determinism ------------------------------------------------------------

const draw = (seed: number) => {
  const r = mulberry32(seed);
  return [r(), r(), r()].join(",");
};
ok(draw(11) === draw(11), "the corpus must rebuild byte-identically");
ok(draw(11) !== draw(12), "different seeds must actually differ");

const rows: ChatRow[] = [chat, tx];
ok(rows.filter((r) => r.format === "transcript").length === 1, "both arms are represented");

// --- Degenerate example blocks ----------------------------------------------

ok(
  usefulExamples("Iris: The map is not the shore, and never was.", "Iris") !== "",
  "a real example line must survive",
);
ok(usefulExamples(":\n\nexample.com", "Iris") === "", "a bare colon and a URL are not dialogue");
ok(usefulExamples("Iris: hi", "Iris") === "", "a two-word stub is not an example");
ok(usefulExamples("Personality: brave, tall, quiet", "Iris") === "", "a W++ dump is not dialogue");

// --- The Hub sources, against a fake fetch ------------------------------------
// Gryphe/Opus-WritingPrompts turned its dataset viewer off, so the Datasets
// Server answers 501 for it. Its rows come from the two ShareGPT files its card
// names as the default config, in that order. A source that cannot be read stops
// the build: a skipped source would change the corpus without a word.

const OPUS = "Gryphe/Opus-WritingPrompts";
const asked: string[] = [];
// `listing`: what the Datasets Server answers for a dataset not read by file.
function fakeHub(fileStatus: number, listing: "refused" | "empty" = "refused"): void {
  asked.length = 0;
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = input instanceof Request ? input.url : String(input);
    asked.push(url);
    if (url.includes("datasets-server")) {
      if (listing === "empty") return Response.json({ parquet_files: [] });
      return new Response('{"error":"The dataset viewer is disabled."}', {
        status: 501,
        statusText: "Not Implemented",
      });
    }
    const n = url.match(/opus-writing-prompts-(\d)-sharegpt\.jsonl$/)?.[1];
    if (!n || fileStatus !== 200) {
      return new Response("Entry not found", { status: 404, statusText: "Not Found" });
    }
    const story = (i: number) =>
      JSON.stringify({
        conversations: [
          { from: "system", value: "You are an amazing writer." },
          { from: "human", value: `Write story ${n}.${i}.` },
          { from: "gpt", value: `Story ${n}.${i}.` },
        ],
      });
    return new Response(`${story(1)}\n${story(2)}\n`);
  }) as typeof fetch;
}

const realFetch = globalThis.fetch;
const realLog = console.log;
console.log = () => {};
try {
  fakeHub(200);
  const rows = await fromHub(OPUS, 3);
  const base = `https://huggingface.co/datasets/${OPUS}/resolve/main`;
  ok(
    JSON.stringify(asked) ===
      JSON.stringify([
        `${base}/opus-writing-prompts-1-sharegpt.jsonl`,
        `${base}/opus-writing-prompts-2-sharegpt.jsonl`,
      ]),
    `Opus-WritingPrompts must be read from its two files, in order: ${JSON.stringify(asked)}`,
  );
  ok(
    JSON.stringify(rows.map((r) => r.messages.at(-1)!.content)) ===
      JSON.stringify(["Story 1.1.", "Story 1.2.", "Story 2.1."]),
    `the limit must take rows in file order: ${JSON.stringify(rows)}`,
  );

  fakeHub(404);
  const err = await fromHub(OPUS, 3).then(() => null, (e: Error) => e);
  ok(
    err !== null && err.message.includes("404") &&
      err.message.includes("opus-writing-prompts-1-sharegpt.jsonl"),
    `a file that does not download must stop the source: ${err?.message}`,
  );

  // A Parquet listing with no default/train files, as after a source renames its
  // config, would otherwise be a source of zero rows.
  fakeHub(200, "empty");
  const none = await fromHub("kalomaze/Opus_Instruct_3k", 3).then(() => null, (e: Error) => e);
  ok(
    none?.message.includes("no train files") === true,
    `a listing with no train files must stop the source: ${none?.message}`,
  );

  // The whole build, from a PIPPA cache of four rows: a Hub source that cannot be
  // read (the first one's files answer 404, or the second one's listing is empty)
  // must fail the build and write nothing.
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "rp-chats-"));
  const cwd = process.cwd();
  const argv = process.argv;
  try {
    fs.mkdirSync(path.join(dir, "corpus/cache"), { recursive: true });
    fs.writeFileSync(
      path.join(dir, "corpus/cache/pippa_deduped.jsonl"),
      `${JSON.stringify(ROW)}\n`.repeat(4),
    );
    process.chdir(dir);
    process.argv = [argv[0], "build-rp-chats.ts", "--out", "rpx", "--pippa-chat", "1"];
    process.argv.push("--pippa-transcript", "1");
    for (const [status, listing] of [[404, "refused"], [200, "empty"]] as const) {
      fakeHub(status, listing);
      const built = await main().then(() => null, (e: Error) => e);
      ok(
        built !== null,
        `a Hub source that cannot be read must fail the build, not be skipped (${listing})`,
      );
      ok(!fs.existsSync("rpx.jsonl"), `a failed build must write no corpus (${listing})`);
    }
  } finally {
    process.chdir(cwd);
    process.argv = argv;
    fs.rmSync(dir, { recursive: true, force: true });
  }
} finally {
  globalThis.fetch = realFetch;
  console.log = realLog;
}

console.log("=== rp chat corpus checks passed ===");
