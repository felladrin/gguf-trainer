// App-level chat regressions: path resolution, session history, duplicate submits,
// and bounded transport for a large conversation. The view is driven with a
// small fake DOM and mocked RPC; the job runner is driven with a fake spawn.
//
// Run:  bun --no-install tests/app-chat.ts
import { mock } from "bun:test";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { type Child, JobRunner, type SpawnOpts } from "../app/src/bun/jobs.ts";
import { resolveArgvPaths } from "../app/src/shared/argv.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, condition: boolean, detail = ""): void {
  if (!condition) failures++;
  console.log(`  ${condition ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

class FakeElement {
  readonly tag: string;
  readonly children: (FakeElement | string)[] = [];
  className = "";
  textContent = "";
  value = "";
  disabled = false;
  id = "";
  onsubmit: ((event: { preventDefault(): void }) => unknown) | null = null;
  onclick: (() => void) | null = null;
  onkeydown: ((event: { key: string; metaKey: boolean; ctrlKey: boolean }) => void) | null = null;

  constructor(tag: string) {
    this.tag = tag;
  }

  append(...nodes: (FakeElement | string | null | undefined | false)[]): void {
    for (const node of nodes) {
      if (node === null || node === undefined || node === false) continue;
      this.children.push(node);
    }
  }

  replaceChildren(...nodes: (FakeElement | string | null | undefined | false)[]): void {
    this.children.length = 0;
    this.append(...nodes);
  }

  focus(): void {}
  setAttribute(): void {}
  requestSubmit(): void {
    void this.onsubmit?.({ preventDefault() {} });
  }
}

function el(
  tag: string,
  props: Record<string, unknown> = {},
  ...children: (FakeElement | string | null | undefined | false)[]
): FakeElement {
  const node = new FakeElement(tag);
  Object.assign(node, props);
  node.append(...children);
  return node;
}

function kids(
  ...nodes: (FakeElement | string | null | undefined | false)[]
): (FakeElement | string)[] {
  return nodes.filter((node): node is FakeElement | string =>
    node !== null && node !== undefined && node !== false
  );
}

function all(node: FakeElement): FakeElement[] {
  return [node, ...node.children.flatMap((child) => typeof child === "string" ? [] : all(child))];
}

class FakeChild implements Child {
  readonly exited: Promise<unknown> = new Promise(() => {});
  exitCode: number | null = null;
  signalCode: string | number | null = null;
  constructor(readonly pid: number) {}
}

interface Spawned {
  argv: string[];
  opts: SpawnOpts;
  child: FakeChild;
}

const runners: JobRunner[] = [];
function makeRunner(workspace: string, runsDir: string, spawned: Spawned[]): JobRunner {
  const runner = new JobRunner({
    runsDir,
    cli: "cli.ts",
    env: {},
    schema: async () => appSchema,
    workspace: () => workspace,
    onUpdate: () => {},
    onLines: () => {},
    spawn: (argv, opts) => {
      const child = new FakeChild(spawned.length + 1);
      spawned.push({ argv, opts, child });
      return child;
    },
    kill: () => {},
    alive: () => false,
    groupAlive: () => false,
    now: () => 0,
    after: () => {},
  });
  runners.push(runner);
  return runner;
}

type ChatMessage = { role: "user" | "assistant"; content: string };
type Sent =
  | { kind: "job"; command: string; argv: string[]; id: string }
  | { kind: "chat"; model: string; messages: ChatMessage[]; maxTokens?: string; id: string };

const sent: Sent[] = [];
const outputs = new Map<string, string>();
let nextId = 0;
let startGate: Promise<void> | null = null;
let logGate: Promise<void> | null = null;
let jobListener: ((job: { id: string; status: string }) => void) | undefined;
const state = {
  schema: {
    commands: [{
      name: "generate",
      flags: [{ name: "max-tokens", default: 60 }],
    }],
  },
  runs: new Map<string, { id: string; status: string }>(),
};

async function gate(): Promise<void> {
  if (startGate) await startGate;
}

const rpc = {
  request: {
    startJob: async ({ command, argv }: { command: string; argv: string[] }) => {
      await gate();
      const id = `job-${++nextId}`;
      sent.push({ kind: "job", command, argv, id });
      return { id };
    },
    startChatJob: async (input: {
      model: string;
      messages: ChatMessage[];
      maxTokens?: string;
    }) => {
      await gate();
      const id = `job-${++nextId}`;
      sent.push({ kind: "chat", ...input, id });
      return { id };
    },
    getRunLog: async ({ id }: { id: string }) => {
      if (logGate) await logGate;
      return { lines: [{ stream: "out" as const, text: outputs.get(id) ?? "reply" }] };
    },
    runQuick: async () => ({
      code: 0,
      stdout: JSON.stringify({ metadata: {} }),
      stderr: "",
    }),
  },
};

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const appSchema = parseSchema(JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts"))));
mock.module(path.join(root, "app/src/mainview/app.ts"), () => ({
  go: () => {},
  listen: (listener: { jobUpdate?: (job: { id: string; status: string }) => void }) => {
    jobListener = listener.jobUpdate;
    return () => {};
  },
  rpc,
  state,
}));
mock.module(path.join(root, "app/src/mainview/dom.ts"), () => ({
  basename: (value: string) => path.basename(value),
  button: (text: string, onClick: () => void, className = "button") =>
    el("button", { className, textContent: text, onclick: onClick }),
  el,
  kids,
  note: (text: string) => el("p", { textContent: text }),
}));

const viewModule = path.join(root, "app/src/mainview/views/chat.ts");
const { renderChat } = await import(viewModule) as {
  renderChat: (model: string, container: HTMLElement) => () => void;
};

interface View {
  container: FakeElement;
  form: FakeElement;
  prompt: FakeElement;
  dispose: () => void;
}

function view(model: string): View {
  const container = new FakeElement("main");
  const dispose = renderChat(model, container as unknown as HTMLElement);
  const nodes = all(container);
  const form = nodes.find((node) => node.tag === "form");
  const prompt = nodes.find((node) => node.id === "chat-prompt");
  if (!form || !prompt) throw new Error("chat view did not render its form and prompt");
  return { container, form, prompt, dispose };
}

async function submit(v: View, text: string): Promise<void> {
  v.prompt.value = text;
  await v.form.onsubmit?.({ preventDefault() {} });
}

async function finish(id: string, status: string, output = "reply"): Promise<void> {
  const job = { id, status };
  state.runs.set(id, job);
  outputs.set(id, output);
  jobListener?.(job);
  await new Promise((resolve) => setTimeout(resolve, 0));
  await new Promise((resolve) => setTimeout(resolve, 0));
}

function sentMessages(): ChatMessage[] | undefined {
  const last = sent.at(-1);
  if (!last) return undefined;
  if (last.kind === "chat") return last.messages;
  const inline = last.argv.find((arg) => arg.startsWith("--messages="));
  if (!inline) return undefined;
  return JSON.parse(inline.slice("--messages=".length)) as ChatMessage[];
}

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-app-chat-"));
try {
  const workspace = path.join(tmp, "workspace");
  const cwd = path.join(tmp, "run");
  fs.mkdirSync(workspace, { recursive: true });
  fs.mkdirSync(cwd, { recursive: true });
  const modelPath = path.join(workspace, "m.gguf");
  const conversationPath = path.join(workspace, "conversation.json");
  const conversation: ChatMessage[] = [
    { role: "user", content: "My name is Ana." },
    { role: "assistant", content: "Noted, Ana." },
    { role: "user", content: "What did I say?" },
  ];
  fs.writeFileSync(modelPath, "");
  fs.writeFileSync(conversationPath, JSON.stringify(conversation));
  const command = appSchema.commands.find((item) => item.name === "generate")!;
  const ops = { isAbsolute: path.isAbsolute, join: path.join, exists: fs.existsSync };
  const relative = resolveArgvPaths(
    command,
    ["--model", "m.gguf", "--chat", "--messages", "conversation.json"],
    { workspace, cwd },
    ops,
  );
  check(
    "a relative --messages file resolves against the workspace",
    relative.argv[relative.argv.indexOf("--messages") + 1] === conversationPath,
    relative.argv.join(" "),
  );
  const inline = JSON.stringify(conversation);
  const inlineResult = resolveArgvPaths(
    command,
    ["--model", "m.gguf", "--chat", "--messages", inline],
    { workspace, cwd },
    ops,
  );
  check(
    "inline JSON remains inline during path resolution",
    inlineResult.argv[inlineResult.argv.indexOf("--messages") + 1] === inline,
  );

  const history = view("history-model");
  await submit(history, "first");
  const firstId = sent.at(-1)!.id;
  await finish(firstId, "succeeded", "first reply");
  await submit(history, "second");
  const expectedSecond = [
    { role: "user", content: "first" },
    { role: "assistant", content: "first reply" },
    { role: "user", content: "second" },
  ];
  check(
    "the second turn sends the full conversation",
    JSON.stringify(sentMessages()) === JSON.stringify(expectedSecond),
    JSON.stringify(sentMessages()),
  );
  const secondId = sent.at(-1)!.id;
  await finish(secondId, "succeeded", "second reply");
  await finish(secondId, "succeeded", "second reply");
  await submit(history, "third");
  const expectedThird = [...expectedSecond, { role: "assistant", content: "second reply" }, {
    role: "user",
    content: "third",
  }];
  check(
    "a completed reply is appended exactly once",
    JSON.stringify(sentMessages()) === JSON.stringify(expectedThird),
    JSON.stringify(sentMessages()),
  );
  const thirdId = sent.at(-1)!.id;
  await finish(thirdId, "failed");
  await submit(history, "fourth");
  const expectedFourth = [...expectedSecond, { role: "assistant", content: "second reply" }, {
    role: "user",
    content: "fourth",
  }];
  check(
    "a failed turn is not appended to history",
    JSON.stringify(sentMessages()) === JSON.stringify(expectedFourth),
    JSON.stringify(sentMessages()),
  );
  history.dispose();

  // A second update for the same finished job can arrive while the first one is
  // still reading the run log; only one of them may append the reply.
  const concurrent = view("concurrent-model");
  await submit(concurrent, "ping");
  const pingId = sent.at(-1)!.id;
  let releaseLog!: () => void;
  logGate = new Promise<void>((resolve) => (releaseLog = resolve));
  const pingJob = { id: pingId, status: "succeeded" };
  state.runs.set(pingId, pingJob);
  outputs.set(pingId, "pong");
  jobListener?.(pingJob);
  jobListener?.(pingJob);
  releaseLog();
  logGate = null;
  await new Promise((resolve) => setTimeout(resolve, 0));
  await new Promise((resolve) => setTimeout(resolve, 0));
  await submit(concurrent, "again");
  const expectedAgain = [
    { role: "user", content: "ping" },
    { role: "assistant", content: "pong" },
    { role: "user", content: "again" },
  ];
  check(
    "an update that arrives while the log is read does not append the reply twice",
    JSON.stringify(sentMessages()) === JSON.stringify(expectedAgain),
    JSON.stringify(sentMessages()),
  );
  concurrent.dispose();

  const duplicate = view("duplicate-model");
  let release!: () => void;
  startGate = new Promise<void>((resolve) => (release = resolve));
  const beforeDuplicate = sent.length;
  const firstSubmit = submit(duplicate, "one");
  await new Promise((resolve) => setTimeout(resolve, 0));
  const secondSubmit = submit(duplicate, "two");
  await new Promise((resolve) => setTimeout(resolve, 0));
  release();
  startGate = null;
  await Promise.all([firstSubmit, secondSubmit]);
  check(
    "a duplicate submit creates only one job",
    sent.length === beforeDuplicate + 1,
    `jobs ${sent.length - beforeDuplicate}`,
  );
  duplicate.dispose();

  const large = view("large-model");
  const largeText = "x".repeat(200_000);
  await submit(large, largeText);
  const last = sent.at(-1)!;
  check(
    "a large conversation does not put its JSON in one argv element",
    last.kind === "chat" || last.argv.every((arg) => arg.length < 10_000),
    last.kind === "job"
      ? `largest argv element ${Math.max(...last.argv.map((arg) => arg.length))}`
      : "file transport",
  );
  check(
    "the large conversation reaches the job intact",
    last.kind === "chat" && last.messages.at(-1)?.content === largeText,
  );
  large.dispose();

  const relativeSpawn: Spawned[] = [];
  const relativeRunner = makeRunner(workspace, path.join(tmp, "relative-runs"), relativeSpawn);
  await relativeRunner.start("generate", [
    "--model",
    "m.gguf",
    "--chat",
    "--messages",
    "conversation.json",
  ]);
  const relativeArgv = relativeSpawn[0].argv;
  const relativeMessages = relativeArgv[relativeArgv.indexOf("--messages") + 1];
  check(
    "the app spawn flow passes the resolved conversation path",
    relativeMessages === conversationPath,
    relativeArgv.join(" "),
  );
  check(
    "the resolved relative path is the real temporary conversation file",
    JSON.parse(fs.readFileSync(relativeMessages, "utf8")).length === conversation.length,
  );

  const largeSpawn: Spawned[] = [];
  const largeRunner = makeRunner(workspace, path.join(tmp, "large-runs"), largeSpawn);
  const largeMessages: ChatMessage[] = [
    { role: "user", content: "x".repeat(200_000) },
    { role: "assistant", content: "earlier reply" },
    { role: "user", content: "what did I say?" },
  ];
  await largeRunner.startChat("m.gguf", largeMessages, "80");
  const largeArgv = largeSpawn[0].argv;
  const largePath = largeArgv[largeArgv.indexOf("--messages") + 1];
  check(
    "the large job uses a conversation file instead of a large argv value",
    largeArgv.every((arg) => arg.length < 10_000) && fs.existsSync(largePath),
    largeArgv.join(" ").slice(0, 300),
  );
  check(
    "the large job's file preserves every turn",
    JSON.stringify(JSON.parse(fs.readFileSync(largePath, "utf8"))) ===
      JSON.stringify(largeMessages),
  );
  check(
    "the chat job keeps its generation flags",
    largeArgv.includes("--chat") && largeArgv.includes("--completion-only") &&
      largeArgv.includes("--max-tokens") &&
      largeArgv[largeArgv.indexOf("--max-tokens") + 1] === "80",
  );
} finally {
  for (const runner of runners) runner.shutdown();
  fs.rmSync(tmp, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} app chat regression checks failed`);
console.log("app-chat: all checks passed");
