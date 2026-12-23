// App-level chat regressions: path resolution, session history, duplicate submits,
// bounded transport for a large conversation, and the session job that keeps a
// model loaded across turns. The view is driven with a small fake DOM and
// mocked RPC; the job runner is driven with a fake spawn.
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
function makeRunner(
  workspace: string,
  runsDir: string,
  spawned: Spawned[],
  alive = false,
): JobRunner {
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
    alive: () => alive,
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
  | {
    kind: "chat";
    model: string;
    messages: ChatMessage[];
    maxTokens?: number;
    id: string;
    turn: number;
  };

const sent: Sent[] = [];
/** Each session job's stdout lines, as getRunLog returns them. */
const logs = new Map<string, string[]>();
/** The mocked main process's session per model: its job and how many turns it took. */
const sessions = new Map<string, { id: string; turns: number }>();
const endedChats: string[] = [];
let nextId = 0;
let startGate: Promise<void> | null = null;
let logGate: Promise<void> | null = null;
let jobListener: ((job: { id: string; status: string }) => void) | undefined;
const state = {
  schema: {
    commands: [{
      name: "generate",
      flags: [{ name: "max-tokens", default: 60 }, { name: "idle-seconds", default: 300 }],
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
    sendChatTurn: async (input: {
      model: string;
      messages: ChatMessage[];
      maxTokens?: number;
    }) => {
      await gate();
      // The runner's rule: the model's session while it runs, else a new one.
      const open = sessions.get(input.model);
      const running = open &&
        ["queued", "running", undefined].includes(state.runs.get(open.id)?.status);
      const session = running ? open : { id: `job-${++nextId}`, turns: 0 };
      session.turns++;
      sessions.set(input.model, session);
      sent.push({ kind: "chat", ...input, id: session.id, turn: session.turns });
      return { id: session.id, turn: session.turns };
    },
    endChat: async ({ model }: { model: string }) => {
      endedChats.push(model);
      return { ok: true };
    },
    getRunLog: async ({ id }: { id: string }) => {
      if (logGate) await logGate;
      return { lines: (logs.get(id) ?? []).map((text) => ({ stream: "out" as const, text })) };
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

const tick = async () => {
  await new Promise((resolve) => setTimeout(resolve, 0));
  await new Promise((resolve) => setTimeout(resolve, 0));
};

/** The session prints a turn's stdout line, and its job update reaches the page. */
async function reply(id: string, line: object, status = "running"): Promise<void> {
  logs.set(id, [...(logs.get(id) ?? []), JSON.stringify(line)]);
  await update(id, status);
}

async function update(id: string, status: string): Promise<void> {
  const job = { id, status };
  state.runs.set(id, job);
  jobListener?.(job);
  await tick();
}

const lastChat = () => sent.at(-1) as Extract<Sent, { kind: "chat" }>;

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
  const session = lastChat().id;
  check("the first turn starts a session, as its turn 1", lastChat().turn === 1);
  check(
    "while the model loads, the turn says so",
    all(history.container).some((n) => n.textContent === "Loading the model and writing…"),
  );
  await update(session, "running");
  check(
    "a session still running without the turn's line leaves the turn pending",
    sentMessages()?.length === 1 &&
      all(history.container).some((n) => n.className === "turn-output pending"),
  );
  await reply(session, { turn: 1, reply: "first reply" });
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
  check(
    "to the same session, as its turn 2, which says it is writing",
    lastChat().id === session && lastChat().turn === 2 &&
      all(history.container).some((n) => n.textContent === "Writing…"),
    `${lastChat().id} turn ${lastChat().turn}`,
  );
  await reply(session, { turn: 2, reply: "second reply" });
  await update(session, "running");
  await submit(history, "third");
  const expectedThird = [...expectedSecond, { role: "assistant", content: "second reply" }, {
    role: "user",
    content: "third",
  }];
  check(
    "a completed reply is appended exactly once, and turn 1's line is not read as turn 2's",
    JSON.stringify(sentMessages()) === JSON.stringify(expectedThird),
    JSON.stringify(sentMessages()),
  );
  await reply(session, { turn: 3, error: "turn-3.json: --messages must end with a user message" });
  check(
    "a turn the session could not read shows its error",
    all(history.container).some((n) =>
      n.className === "turn-error" && n.textContent.includes("could not read this turn")
    ),
  );
  await submit(history, "fourth");
  await update(session, "failed");
  await submit(history, "fifth");
  const expectedFifth = [...expectedSecond, { role: "assistant", content: "second reply" }, {
    role: "user",
    content: "fifth",
  }];
  check(
    "failed turns are not appended to history, and after a failed session a new one starts",
    JSON.stringify(sentMessages()) === JSON.stringify(expectedFifth) && lastChat().id !== session &&
      lastChat().turn === 1,
    `${JSON.stringify(sentMessages())} ${lastChat().id}`,
  );

  // The session ended on its own (idle, or another GPU job) just as a turn
  // arrived, so it never read it: the page sends the turn once more.
  const late = lastChat();
  await update(late.id, "succeeded");
  check(
    "a turn its session ended without answering is sent again, to a new session",
    lastChat().id !== late.id && lastChat().turn === 1 &&
      JSON.stringify(lastChat().messages) === JSON.stringify(late.messages),
    `${late.id} -> ${lastChat().id}`,
  );
  const again = lastChat();
  await update(again.id, "succeeded");
  check(
    "once only: a second session that ends without it is an error",
    lastChat() === again &&
      all(history.container).some((n) => n.textContent.includes("ended before it answered")),
  );
  history.dispose();
  await tick();
  check("leaving the page ends the model's session", endedChats.at(-1) === "history-model");

  // A page that renders again disposes and renders in one go: its session goes on.
  const before = endedChats.length;
  const first = view("rerender-model");
  first.dispose();
  const second = view("rerender-model");
  await tick();
  check("a page that renders again keeps the session", endedChats.length === before);
  second.dispose();
  await tick();

  // A second update for the same reply can arrive while the first one is
  // still reading the run log; only one of them may append the reply.
  const concurrent = view("concurrent-model");
  await submit(concurrent, "ping");
  const pingId = lastChat().id;
  let releaseLog!: () => void;
  logGate = new Promise<void>((resolve) => (releaseLog = resolve));
  logs.set(pingId, [JSON.stringify({ turn: 1, reply: "pong" })]);
  const pingJob = { id: pingId, status: "running" };
  state.runs.set(pingId, pingJob);
  jobListener?.(pingJob);
  jobListener?.(pingJob);
  releaseLog();
  logGate = null;
  await tick();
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
  const t1 = await largeRunner.chatTurn(modelPath, largeMessages, 80);
  const largeArgv = largeSpawn[0].argv;
  const sessionDir = largeArgv[largeArgv.indexOf("--session") + 1];
  const turnFile = (n: number) =>
    JSON.parse(fs.readFileSync(path.join(sessionDir, `turn-${n}.json`), "utf8"));
  check(
    "a model's first turn starts one session job in its run folder, with no conversation in argv",
    t1.turn === 1 && largeArgv.includes("--chat") && !largeArgv.includes("--messages") &&
      sessionDir === largeSpawn[0].opts.cwd && largeArgv.every((arg) => arg.length < 10_000),
    largeArgv.join(" ").slice(0, 300),
  );
  check(
    "its turn file holds every turn and the turn's max tokens",
    JSON.stringify(turnFile(1)) === JSON.stringify({ messages: largeMessages, maxTokens: 80 }),
  );
  const t2 = await largeRunner.chatTurn(modelPath, largeMessages.slice(0, 1));
  check(
    "the next turn goes to the same job as turn-2.json, and starts nothing",
    t2.id === t1.id && t2.turn === 2 && largeSpawn.length === 1 &&
      JSON.stringify(turnFile(2)) === JSON.stringify({ messages: largeMessages.slice(0, 1) }),
  );
  const stopFile = largeSpawn[0].opts.env.GGUF_TRAINER_STOP_FILE!;
  await largeRunner.start("eval-loss", ["--model", modelPath, "--data", modelPath]);
  check(
    "another GPU job asks the session to end through its stop file",
    fs.existsSync(stopFile) && path.dirname(stopFile) === sessionDir,
    stopFile,
  );
  const t3 = await largeRunner.chatTurn(modelPath, largeMessages);
  check(
    "a turn after that goes to a new session, queued behind the GPU job",
    t3.id !== t1.id && t3.turn === 1 &&
      largeRunner.list().find((j) => j.id === t3.id)?.status === "queued",
  );
  const otherSpawn: Spawned[] = [];
  const otherRunner = makeRunner(workspace, path.join(tmp, "other-runs"), otherSpawn);
  const a = await otherRunner.chatTurn(modelPath, largeMessages);
  const aStop = otherSpawn[0].opts.env.GGUF_TRAINER_STOP_FILE!;
  otherRunner.endChat(modelPath);
  check("leaving the Chat page ends the model's session the same way", fs.existsSync(aStop));
  const b = await otherRunner.chatTurn(modelPath, largeMessages);
  check("and the next visit starts a new one", b.id !== a.id && b.turn === 1);

  // The app restarts while a session runs: the new window holds no conversation
  // for it, so the adopted session is asked to end instead of idling on the GPU.
  const restartRuns = path.join(tmp, "restart-runs");
  const beforeSpawn: Spawned[] = [];
  await makeRunner(workspace, restartRuns, beforeSpawn).chatTurn(modelPath, largeMessages);
  const adoptedStop = beforeSpawn[0].opts.env.GGUF_TRAINER_STOP_FILE!;
  const existedBefore = fs.existsSync(adoptedStop);
  makeRunner(workspace, restartRuns, [], true);
  check(
    "a session adopted after a restart gets its stop file",
    !existedBefore && fs.existsSync(adoptedStop),
  );
} finally {
  for (const runner of runners) runner.shutdown();
  fs.rmSync(tmp, { recursive: true, force: true });
}

if (failures > 0) throw new Error(`${failures} app chat regression checks failed`);
console.log("app-chat: all checks passed");
