// `generate`: complete a prompt or a rendered chat conversation with the
// trainer's own forward pass.
//
// This exists to answer "did the training actually produce a model" without
// leaving the repo. It is greedy by default, with optional host-side sampling,
// and has no KV cache, so it re-forwards the whole window per token: fine for a
// 60-token smoke test, useless for serving. Real generation is llama.cpp's job,
// on an exported GGUF.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { Template } from "@huggingface/jinja";
import { loadModelFromGGUFFile } from "../export/load-gguf.ts";
import { greedyComplete, SAMPLE_PRESET } from "../eval/generate.ts";
import { freezeForScoring } from "../train/loss.ts";
import { requireGPU } from "../backend/webgpu.ts";
import { type ChatMessage, DEFAULT_CHAT_TEMPLATE } from "../data/chat.ts";
import { readGGUFFileHeader } from "../gguf/gguf.ts";
import { readFileText } from "../io.ts";
import { STOP_FILE_ENV } from "../train/progress.ts";
import type { Command, Flag, Values } from "../cli/args.ts";
import { unreadable, UsageError } from "../cli/args.ts";

export type ChatTemplateSource = "flag" | "checkpoint" | "default";

export interface ChatTemplateChoice {
  template: string;
  source: ChatTemplateSource;
}

/** Parse the conversation input accepted by --messages: a JSON array of turns. */
export function parseChatMessages(raw: string): ChatMessage[] {
  let data: unknown;
  try {
    data = JSON.parse(raw);
  } catch (e) {
    throw new UsageError(`--messages is not valid JSON: ${(e as Error).message}`);
  }
  if (!Array.isArray(data)) {
    throw new UsageError("--messages must be a JSON array of {role, content} objects");
  }
  const messages = data.map((item, i) => {
    if (typeof item !== "object" || item === null || Array.isArray(item)) {
      throw new UsageError(`--messages[${i}] must be an object with role and content`);
    }
    const { role, content } = item as Record<string, unknown>;
    if (typeof role !== "string" || !role.trim()) {
      throw new UsageError(`--messages[${i}].role must be a non-empty string`);
    }
    if (typeof content !== "string") {
      throw new UsageError(`--messages[${i}].content must be a string`);
    }
    return { role, content };
  });
  if (!messages.length) throw new UsageError("--messages must contain at least one message");
  const last = messages[messages.length - 1];
  if (last.role !== "user") {
    throw new UsageError(`--messages must end with a user message, got "${last.role}"`);
  }
  if (!last.content.trim()) {
    throw new UsageError("--messages must end with a non-empty user message");
  }
  return messages;
}

/** Pick the Jinja source: explicit file, checkpoint metadata, or the default ChatML. */
export function chooseChatTemplate(
  opts: { explicit?: string; checkpoint?: string },
): ChatTemplateChoice {
  if (opts.explicit !== undefined) {
    if (!opts.explicit.trim()) throw new UsageError("--template is empty");
    return { template: opts.explicit, source: "flag" };
  }
  if (opts.checkpoint !== undefined && opts.checkpoint.trim()) {
    return { template: opts.checkpoint, source: "checkpoint" };
  }
  return { template: DEFAULT_CHAT_TEMPLATE, source: "default" };
}

export function chatTemplateNotice(choice: ChatTemplateChoice, templatePath?: string): string {
  if (choice.source === "flag") return `chat template from --template ${templatePath}`;
  if (choice.source === "checkpoint") return "chat template from the checkpoint";
  return "no chat template in the checkpoint; using the default ChatML template";
}

/** Render the whole conversation and open the assistant turn for generation. */
export function renderChatPrompt(messages: ChatMessage[], template: string): string {
  let rendered: string;
  try {
    rendered = new Template(template).render({ messages, add_generation_prompt: true });
  } catch (e) {
    throw new Error(`chat template failed to render the conversation: ${(e as Error).message}`);
  }
  if (!rendered.trim()) throw new Error("the chat template rendered an empty prompt");
  return rendered;
}

/** One turn file of a session: the whole conversation so far, and its own --max-tokens if set. */
export function parseTurn(
  raw: string,
  name: string,
): { messages: ChatMessage[]; maxTokens: number | null } {
  let doc: unknown;
  try {
    doc = JSON.parse(raw);
  } catch (e) {
    throw new UsageError(`${name} is not valid JSON: ${(e as Error).message}`);
  }
  if (typeof doc !== "object" || doc === null || Array.isArray(doc)) {
    throw new UsageError(`${name} must be an object: {"messages": [...], "maxTokens": N}`);
  }
  const { messages, maxTokens } = doc as Record<string, unknown>;
  if (maxTokens !== undefined && !(Number.isInteger(maxTokens) && (maxTokens as number) >= 1)) {
    throw new UsageError(`${name}: maxTokens must be a whole number, 1 or more`);
  }
  try {
    return {
      messages: parseChatMessages(JSON.stringify(messages ?? null)),
      maxTokens: (maxTokens as number | undefined) ?? null,
    };
  } catch (e) {
    throw new UsageError(`${name}: ${(e as Error).message}`);
  }
}

/** How often a session looks for its next turn file and for its stop file. */
const SESSION_POLL_MS = 50;

/**
 * Written into a session's folder when the session starts. A new session in a folder
 * that has one would answer the old turn files again and never read a new turn-1.json,
 * so it is refused. The turn files cannot tell it: the app writes turn-1.json before
 * the session starts.
 */
const ANSWERER = "answerer.json";

function usedFolderError(dir: string): UsageError {
  return new UsageError(
    `--session ${dir} was used by an earlier session (${ANSWERER} is there), so its turn ` +
      "files are answered already: give a new folder",
  );
}

/** Mark `dir` as this session's, or refuse it when an earlier session marked it. */
function claimFolder(dir: string): void {
  mkdirSync(dir, { recursive: true });
  try {
    writeFileSync(
      join(dir, ANSWERER),
      JSON.stringify({ pid: process.pid, startedAt: new Date().toISOString() }) + "\n",
      { flag: "wx" },
    );
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === "EEXIST") throw usedFolderError(dir);
    throw e;
  }
}

/**
 * Answer `turn-1.json`, `turn-2.json`, ... in `dir` as they appear, one JSON
 * line on stdout each, with the model loaded once. A turn file that is not a
 * conversation gets an `error` line, and the session goes on. The session ends
 * (exit 0) after `idleSeconds` without a new turn, or once the stop file
 * exists and every turn already written is answered.
 */
export async function answerTurns(
  dir: string,
  idleSeconds: number,
  maxNew: number,
  answer: (messages: ChatMessage[], maxNew: number) => Promise<string>,
  exists: (path: string) => boolean = existsSync,
) {
  const stopFile = process.env[STOP_FILE_ENV] || undefined;
  console.error(
    `generate: session in ${dir}: waiting for turn-1.json. It ends after ${idleSeconds} s ` +
      `without a turn${stopFile ? `, or when ${stopFile} exists` : ""}`,
  );
  let last = Date.now();
  for (let n = 1;;) {
    const name = `turn-${n}.json`;
    const path = join(dir, name);
    // The stop file first: the app writes it after its last turn, never before, so a
    // turn written before the stop file was seen is found by the look that follows.
    const stopped = stopFile !== undefined && exists(stopFile);
    if (exists(path)) {
      let line: { turn: number; reply: string } | { turn: number; error: string };
      try {
        const turn = parseTurn(readFileSync(path, "utf8"), name);
        line = { turn: n, reply: await answer(turn.messages, turn.maxTokens ?? maxNew) };
      } catch (e) {
        if (!(e instanceof UsageError)) throw e;
        line = { turn: n, error: e.message };
      }
      console.log(JSON.stringify(line));
      n++;
      last = Date.now();
      continue;
    }
    if (stopped) {
      console.error(`generate: ${stopFile} exists: the session ends`);
      return;
    }
    if (Date.now() - last >= idleSeconds * 1000) {
      console.error(`generate: no turn for ${idleSeconds} s: the session ends`);
      return;
    }
    await new Promise((resolve) => setTimeout(resolve, SESSION_POLL_MS));
  }
}

async function loadChatMessages(arg: string): Promise<ChatMessage[]> {
  const trimmed = arg.trim();
  const text = trimmed.startsWith("[") || trimmed.startsWith("{")
    ? arg
    : await readFileText(arg).catch(unreadable(`cannot read --messages ${arg}`));
  return parseChatMessages(text);
}

/** The sampler flags, shared with `battery` so both read a sample the same way. */
export const SAMPLER_FLAGS: Flag[] = [
  {
    name: "temperature",
    type: "number",
    default: 0,
    describe: "sampling temperature; 0 keeps greedy decoding",
  },
  {
    name: "top-p",
    type: "number",
    default: 1,
    describe:
      "nucleus probability mass to sample from, taken after the temperature; 1 disables top-p; needs --temperature above 0",
  },
  {
    name: "top-k",
    type: "number",
    default: 0,
    describe:
      "number of highest-logit tokens to sample from; 0 disables top-k; needs --temperature above 0",
  },
  {
    name: "repeat-penalty",
    type: "number",
    default: 1,
    describe:
      "repetition penalty over the last 128 tokens; 1.15 matches SAMPLE_PRESET (1 = disabled)",
  },
  {
    name: "seed",
    type: "number",
    default: 42,
    describe:
      "host-side sampling seed; the same model, prompt and flags reproduce output; needs --temperature above 0",
  },
];

export interface Sampler {
  temperature: number;
  topP: number;
  topK: number;
  repeatPenalty: number;
  repeatLastN: number;
  seed: number;
}

/** Read and check the sampler flags. */
export function samplerFromFlags(v: Values): Sampler {
  const temperature = v.num("temperature");
  const topP = v.num("top-p");
  const topK = v.num("top-k");
  const repeatPenalty = v.num("repeat-penalty");
  const seed = v.num("seed");
  if (temperature < 0) throw new UsageError(`--temperature must be >= 0, got ${temperature}`);
  if (topP <= 0 || topP > 1) {
    throw new UsageError(`--top-p must be in (0, 1], got ${topP}`);
  }
  if (topK < 0 || !Number.isInteger(topK)) {
    throw new UsageError(`--top-k must be a non-negative integer, got ${topK}`);
  }
  if (repeatPenalty <= 0) {
    throw new UsageError(`--repeat-penalty must be greater than zero, got ${repeatPenalty}`);
  }
  if (!Number.isInteger(seed)) throw new UsageError(`--seed must be an integer, got ${seed}`);
  // Greedy decoding draws nothing, so these would be accepted and ignored.
  for (const name of ["top-p", "top-k", "seed"]) {
    if (temperature === 0 && v.given(name)) {
      throw new UsageError(`--${name} only applies when sampling: pass --temperature above 0`);
    }
  }
  return { temperature, topP, topK, repeatPenalty, repeatLastN: SAMPLE_PRESET.repeatLastN, seed };
}

async function run(v: Values) {
  const path = v.str("model");
  const chat = v.bool("chat");
  const prompt = v.opt("prompt");
  const messagesArg = v.opt("messages");
  const templatePath = v.opt("template");
  const session = v.opt("session");
  const idleSeconds = v.num("idle-seconds");
  const maxNew = v.num("max-tokens");
  const sampler = samplerFromFlags(v);
  const { temperature, topP, topK, repeatPenalty, seed } = sampler;
  if (session === undefined && v.given("idle-seconds")) {
    throw new UsageError("--idle-seconds only applies with --session");
  }
  if (!(idleSeconds > 0)) {
    throw new UsageError(`--idle-seconds must be above 0, got ${idleSeconds}`);
  }
  if (session !== undefined) {
    if (!chat) throw new UsageError("--session only applies with --chat");
    if (prompt !== undefined || messagesArg !== undefined) {
      throw new UsageError("--session takes its turns from files, not from --messages or --prompt");
    }
    if (v.bool("completion-only")) {
      throw new UsageError(
        "--completion-only does not apply to --session, which prints only replies",
      );
    }
    // Before the model loads; claimFolder refuses it again when the session starts.
    if (existsSync(join(session, ANSWERER))) throw usedFolderError(session);
  } else if (!chat) {
    if (messagesArg !== undefined) throw new UsageError("--messages only applies with --chat");
    if (templatePath !== undefined) throw new UsageError("--template only applies with --chat");
    if (prompt === undefined) {
      throw new UsageError("--prompt is required: the text to continue");
    }
  } else {
    if (prompt !== undefined && messagesArg !== undefined) {
      throw new UsageError("--chat takes --messages or --prompt, not both");
    }
    if (prompt === undefined && messagesArg === undefined) {
      throw new UsageError("--chat needs --messages or --prompt");
    }
    if (prompt !== undefined && !prompt.trim()) {
      throw new UsageError("--prompt must not be empty");
    }
  }

  let chatMessages: ChatMessage[] | undefined;
  let explicitTemplate: string | undefined;
  if (chat && session === undefined) {
    chatMessages = messagesArg !== undefined
      ? await loadChatMessages(messagesArg)
      : [{ role: "user", content: prompt! }];
  }
  if (chat && templatePath !== undefined) {
    explicitTemplate = await readFileText(templatePath).catch(
      unreadable(`cannot read --template ${templatePath}`),
    );
  }
  let checkpointTemplate: string | undefined;
  if (chat && explicitTemplate === undefined) {
    const header = await readGGUFFileHeader(path).catch(unreadable(`cannot read ${path}`));
    const raw = header.metadata.get("tokenizer.chat_template");
    if (typeof raw === "string" && raw.trim()) checkpointTemplate = raw;
  }
  const chatChoice = chat
    ? chooseChatTemplate({ explicit: explicitTemplate, checkpoint: checkpointTemplate })
    : undefined;
  const chatPrompt = chatMessages
    ? renderChatPrompt(chatMessages, chatChoice!.template)
    : undefined;
  const { model, tokenizer } = await loadModelFromGGUFFile(path).catch(
    unreadable(`cannot read ${path}`),
  );
  // Generation never runs backward, and greedyComplete syncs once per token, so
  // an unfrozen parameter is a gradient buffer copied back on every one of them.
  // Here rather than inside greedyComplete: that helper is shared, and pretrain
  // hands it the model it just trained, on the backend it trained through. An
  // irreversible mutation of a caller-owned model does not belong in a forward
  // helper, whether or not it would happen to be safe for today's callers.
  freezeForScoring(model);
  if (chatChoice) console.error(`generate: ${chatTemplateNotice(chatChoice, templatePath)}`);

  const gpu = await requireGPU("generate");
  gpu.install();
  gpu.uploadParams(model.params());
  try {
    const stop = [tokenizer.eosId];
    const samplingRequested = ["temperature", "top-p", "top-k", "repeat-penalty", "seed"]
      .some((name) => v.given(name));
    if (samplingRequested) {
      // The sampler settings and the seed only when something is drawn.
      const drawn = temperature > 0 ? ` top-p=${topP} top-k=${topK} seed=${seed}` : "";
      console.error(
        `generate: temperature=${temperature}${drawn} repeat-penalty=${repeatPenalty} ` +
          `repeat-last-n=${SAMPLE_PRESET.repeatLastN}`,
      );
    }
    if (session !== undefined) {
      claimFolder(session);
      // Each turn exactly as a one-shot `generate --chat --completion-only`
      // would answer that conversation: the same render, the same stop, the
      // same sampler and seed.
      await answerTurns(session, idleSeconds, maxNew, async (messages, n) => {
        const turnIds = tokenizer.encode(renderChatPrompt(messages, chatChoice!.template));
        const out = await greedyComplete(model, gpu, turnIds, n, stop, sampler);
        return tokenizer.decode(out.slice(turnIds.length));
      });
      return;
    }
    const sourceText = chatPrompt ?? prompt!;
    const promptIds = tokenizer.encode(sourceText);
    const ids = await greedyComplete(model, gpu, promptIds, maxNew, stop, sampler);
    const completion = tokenizer.decode(ids.slice(promptIds.length));
    console.log(v.bool("completion-only") ? completion : sourceText + completion);
  } finally {
    gpu.uninstall();
  }
}

export const generateCommand: Command = {
  name: "generate",
  group: "ship a model",
  gpu: true,
  summary: "Complete a prompt or a chat conversation with a checkpoint, without llama.cpp.",
  details: `Default decoding is greedy and reproducible: same model, same prompt, same output,
every time. That is what you want from a smoke test.

With --chat the conversation is rendered through the checkpoint's chat template (the
tokenizer.chat_template metadata) or the default ChatML template from src/data/chat.ts when the
checkpoint carries none; then the assistant reply is generated. --messages takes a JSON array of
{role, content} turns or a path to one and must end with a user turn; --prompt is a single-user-turn
shorthand. --template PATH overrides the template with a .template.txt file such as chat-corpus
writes. The template in use is echoed on stderr.

For a quality read, pass --repeat-penalty 1.15 (the SAMPLE_PRESET used by
scripts/eval-completions.sh); add --temperature, --top-p, --top-k and --seed for host-side
sampling. When any of these is passed, the settings are echoed on stderr, with the seed when
sampling, so a sample can be reproduced. A small base model can still loop without a repetition penalty.
There is no KV cache: every token re-forwards the trailing window.

--chat --session DIR keeps the model loaded and answers turn files instead: write the whole
conversation so far to DIR/turn-1.json, then turn-2.json and so on, each as
{"messages": [...], "maxTokens": N} (maxTokens optional, --max-tokens otherwise), and write each
file whole (a temp file, then a rename). Each answer is one JSON line on stdout,
{"turn": N, "reply": "..."}, the same text a one-shot --completion-only run gives for that
conversation, or {"turn": N, "error": "..."} for a file that is not one. The session ends with
exit 0 after --idle-seconds without a new turn, or when the GGUF_TRAINER_STOP_FILE file exists
and the turns already written are answered. A session writes DIR/answerer.json when it starts,
and a folder that has one is refused: give each session a new folder. The desktop app's Chat page
runs one per model.`,
  examples: [
    'generate --model model.gguf --prompt "Once upon a time, there was a little"',
    'generate --model model.gguf --prompt "The capital of France is" --max-tokens 40',
    'generate --model instruct.gguf --chat --prompt "Who are you?"',
    "generate --model instruct.gguf --chat --messages conversation.json --max-tokens 80",
    "generate --model instruct.gguf --chat --session chat-session --idle-seconds 600",
    'generate --model model.gguf --prompt "Once upon a time" --temperature 0.7 --top-p 0.9 ' +
    "--top-k 40 --repeat-penalty 1.15 --seed 42",
  ],
  flags: [
    {
      name: "model",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      required: true,
      describe: "the GGUF to run",
    },
    {
      name: "prompt",
      type: "string",
      placeholder: "TEXT",
      describe: "the text to continue without --chat, or the only user turn with --chat",
    },
    {
      name: "chat",
      type: "boolean",
      describe:
        "render the conversation with the checkpoint's chat template (or the default ChatML template) and generate the assistant reply",
    },
    {
      name: "messages",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe:
        "the conversation as a JSON array of {role, content} objects, or a path to one; must end with a user turn; needs --chat",
    },
    {
      name: "template",
      type: "string",
      placeholder: "PATH",
      path: "file-in",
      describe:
        "a chat template file (the .template.txt chat-corpus wrote) to use instead of the checkpoint's; needs --chat",
    },
    {
      name: "session",
      type: "string",
      placeholder: "DIR",
      path: "dir-out",
      describe:
        "keep the model loaded and answer each turn-N.json written into DIR, one JSON line per reply; needs --chat",
    },
    {
      name: "idle-seconds",
      type: "number",
      default: 300,
      describe: "end a --session after this many seconds without a new turn",
    },
    {
      name: "max-tokens",
      type: "number",
      default: 60,
      describe: "how many tokens to generate before stopping",
    },
    ...SAMPLER_FLAGS,
    {
      name: "completion-only",
      type: "boolean",
      describe: "print only the generated text, without the prompt or rendered chat",
    },
  ],
  run: run,
};
