// Standalone assert check for `generate --chat`: conversation parsing, template
// selection and rendering (default, checkpoint and --template), the CLI's
// validation path, and an optional GPU end-to-end run on a tiny checkpoint.
// Run:  bun --no-install tests/generate-chat.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { UsageError } from "../src/cli/args.ts";
import { CURRICULUM_SPECIALS, DEFAULT_CHAT_TEMPLATE } from "../src/data/chat.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

function ok(cond: boolean, msg: string): void {
  if (!cond) throw new Error(msg);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const gen = await import("../src/commands/generate.ts");
const functionExport = (name: string) => {
  const value = (gen as Record<string, unknown>)[name];
  ok(typeof value === "function", `generate exports ${name}`);
  return value as (...args: unknown[]) => unknown;
};

const parseChatMessages = functionExport("parseChatMessages") as (
  raw: string,
) => { role: string; content: string }[];
const chooseChatTemplate = functionExport("chooseChatTemplate") as (
  opts: { explicit?: string; checkpoint?: string },
) => { template: string; source: string };
const renderChatPrompt = functionExport("renderChatPrompt") as (
  messages: { role: string; content: string }[],
  template: string,
) => string;

const conversation = [
  { role: "user", content: "My name is Ana." },
  { role: "assistant", content: "Noted, Ana." },
  { role: "user", content: "What did I say?" },
];

const rejects = (raw: string, want: string): boolean => {
  try {
    parseChatMessages(raw);
  } catch (e) {
    return e instanceof UsageError && (e as Error).message.includes(want);
  }
  return false;
};

console.log("=== conversation input ===");
ok(
  JSON.stringify(parseChatMessages(JSON.stringify(conversation))) ===
    JSON.stringify(conversation),
  "a JSON array of role/content turns parses unchanged",
);
ok(rejects("not json", "not valid JSON"), "invalid JSON is a usage error");
ok(rejects("{}", "JSON array"), "a non-array is refused");
ok(rejects("[]", "at least one message"), "an empty conversation is refused");
ok(
  rejects('[{"role":"user"}]', "content must be a string"),
  "a message with no string content is refused",
);
ok(
  rejects('[{"role":"","content":"hi"}]', "role must be a non-empty string"),
  "a message with an empty role is refused",
);
ok(
  rejects(JSON.stringify(conversation.slice(0, 2)), "end with a user message"),
  "a conversation ending on the assistant is refused",
);
ok(
  rejects(
    JSON.stringify([...conversation.slice(0, 2), { role: "user", content: "   " }]),
    "non-empty user message",
  ),
  "an empty final user turn is refused",
);

console.log("\n=== template selection and rendering ===");
const custom = "{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}" +
  "{% if add_generation_prompt %}[assistant] {% endif %}";

{
  const explicit = chooseChatTemplate({ explicit: custom, checkpoint: "checkpoint" });
  ok(
    explicit.source === "flag" && explicit.template === custom,
    `an explicit template wins over the checkpoint: ${JSON.stringify(explicit)}`,
  );
  const checkpoint = chooseChatTemplate({ checkpoint: custom });
  ok(
    checkpoint.source === "checkpoint" && checkpoint.template === custom,
    `the checkpoint template is used when no explicit one is given: ${JSON.stringify(checkpoint)}`,
  );
  const fallback = chooseChatTemplate({ checkpoint: "   " });
  ok(
    fallback.source === "default" && fallback.template === DEFAULT_CHAT_TEMPLATE,
    "a missing or blank checkpoint template falls back to the default ChatML template",
  );
}

const expectedDefault = "<|im_start|>user\nMy name is Ana.<|im_end|>\n" +
  "<|im_start|>assistant\nNoted, Ana.<|im_end|>\n" +
  "<|im_start|>user\nWhat did I say?<|im_end|>\n" +
  "<|im_start|>assistant\n";
const renderedDefault = renderChatPrompt(conversation, DEFAULT_CHAT_TEMPLATE);
ok(
  renderedDefault === expectedDefault,
  `the default template renders every turn and opens the assistant turn: ${
    JSON.stringify(renderedDefault)
  }`,
);
ok(
  renderedDefault.includes("My name is Ana.") && renderedDefault.includes("Noted, Ana.") &&
    renderedDefault.includes("What did I say?"),
  "all earlier turns reach the rendered prompt",
);

const expectedCustom = "[user] My name is Ana.\n[assistant] Noted, Ana.\n" +
  "[user] What did I say?\n[assistant] ";
const renderedCustom = renderChatPrompt(conversation, custom);
ok(
  renderedCustom === expectedCustom,
  `a checkpoint/custom template renders the conversation as written: ${
    JSON.stringify(renderedCustom)
  }`,
);

for (
  const [template, want] of [
    ["{% for m in messages %}", "chat template"],
    ["", "empty prompt"],
  ] as const
) {
  let message = "";
  try {
    renderChatPrompt(conversation, template);
  } catch (e) {
    message = (e as Error).message;
  }
  ok(
    message.includes(want),
    `template ${JSON.stringify(template)} fails with "${want}": ${message}`,
  );
}

console.log("\n=== CLI path ===");
const generate = (...args: string[]) => {
  const r = Bun.spawnSync([
    process.execPath,
    "--no-install",
    path.join(root, "cli.ts"),
    "generate",
    "--model",
    path.join(root, "package.json"),
    ...args,
  ]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
};
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-generate-chat-"));
try {
  for (
    const [args, want] of [
      [["--chat"], "--chat needs --messages or --prompt"],
      [["--messages", "[]"], "--messages only applies with --chat"],
      [
        ["--template", path.join(root, "readme.md")],
        "--template only applies with --chat",
      ],
      [["--prompt", "hi", "--messages", "x"], "--chat"],
      [
        ["--chat", "--messages", "[not json"],
        "--messages is not valid JSON",
      ],
      [
        ["--chat", "--messages", '{"role":"user","content":"hi"}'],
        "--messages must be a JSON array",
      ],
      [
        ["--chat", "--messages", '[{"role":"assistant","content":"x"}]'],
        "--messages must end with a user message",
      ],
      [
        ["--chat", "--prompt", "hi", "--messages", JSON.stringify(conversation)],
        "--chat takes --messages or --prompt, not both",
      ],
      [
        ["--chat", "--prompt", "hi", "--template", path.join(dir, "missing.txt")],
        "cannot read --template",
      ],
      [
        ["--chat", "--messages", path.join(dir, "missing.json")],
        "cannot read --messages",
      ],
    ] as const
  ) {
    const r = generate(...args);
    ok(
      r.code === 1 && r.err.includes(want),
      `generate ${args.join(" ")} exits 1 with "${want}", got ${r.code}: ${r.err.trim()}`,
    );
  }
  {
    const r = generate();
    ok(
      r.code === 1 && r.err.includes("--prompt is required"),
      `generate without --chat still needs --prompt, got ${r.code}: ${r.err.trim()}`,
    );
  }

  console.log("\n=== GPU end-to-end ===");
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const tok = new BPETokenizer();
  tok.train(text, 300, CURRICULUM_SPECIALS);
  const writeModel = (name: string, chatTemplate?: string): string => {
    const cfg = gemma3.tinyConfig(tok.vocabSize);
    const p = path.join(dir, name);
    fs.writeFileSync(
      p,
      gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, {
        quant: "f32",
        chatTemplate,
      }).build(),
    );
    return p;
  };
  const templated = writeModel("templated.gguf", custom);
  const plain = writeModel("plain.gguf");
  const runGenerate = (args: string[]) => {
    const r = Bun.spawnSync([
      process.execPath,
      "--no-install",
      path.join(root, "cli.ts"),
      "generate",
      ...args,
    ]);
    return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
  };

  const r1 = runGenerate([
    "--model",
    templated,
    "--chat",
    "--messages",
    JSON.stringify(conversation),
    "--max-tokens",
    "1",
  ]);
  if (r1.err.includes("could not load the WebGPU runtime")) {
    throw new Error(`generate --chat could not load the WebGPU runtime: ${r1.err.trim()}`);
  }
  if (r1.code === 2 && r1.err.includes("no GPU adapter found")) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("  SKIP generate --chat GPU end-to-end: no GPU adapter found");
  } else {
    ok(
      r1.code === 0,
      `generate --chat exits 0 on a templated checkpoint: ${r1.code} ${r1.err.trim()}`,
    );
    ok(
      r1.err.includes("chat template from the checkpoint"),
      `stderr names the checkpoint template: ${r1.err.trim()}`,
    );
    ok(
      r1.out.startsWith(expectedCustom),
      `stdout starts with the checkpoint template's render: ${
        JSON.stringify(r1.out.slice(0, 120))
      }`,
    );

    const r2 = runGenerate([
      "--model",
      plain,
      "--chat",
      "--prompt",
      "Hi",
      "--max-tokens",
      "1",
    ]);
    ok(
      r2.code === 0,
      `generate --chat falls back on a checkpoint with no template: ${r2.code} ${r2.err.trim()}`,
    );
    ok(
      r2.err.includes("default ChatML template") && r2.err.includes("no chat template"),
      `stderr names the default fallback: ${r2.err.trim()}`,
    );
    const expectedFallback = renderChatPrompt(
      [{ role: "user", content: "Hi" }],
      DEFAULT_CHAT_TEMPLATE,
    );
    ok(
      r2.out.startsWith(expectedFallback),
      `stdout starts with the default ChatML render: ${JSON.stringify(r2.out.slice(0, 120))}`,
    );

    const customPath = path.join(dir, "custom.template.txt");
    fs.writeFileSync(customPath, custom);
    const messagesPath = path.join(dir, "conversation.json");
    fs.writeFileSync(messagesPath, JSON.stringify(conversation));
    const r3 = runGenerate([
      "--model",
      templated,
      "--chat",
      "--messages",
      messagesPath,
      "--template",
      customPath,
      "--max-tokens",
      "1",
    ]);
    ok(r3.code === 0, `generate --chat --template exits 0: ${r3.code} ${r3.err.trim()}`);
    ok(
      r3.err.includes(`chat template from --template ${customPath}`),
      `stderr names the explicit template file: ${r3.err.trim()}`,
    );
    ok(r3.out.startsWith(expectedCustom), "the explicit .template.txt renders the conversation");
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log("generate-chat: all checks passed");
