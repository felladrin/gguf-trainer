// The prompt battery in the app (app/src/shared/battery.ts, app/src/mainview/views/run.ts):
// picking checkpoints on a training run starts one `battery --json` job over them, in step
// order, and a finished battery job shows each prompt in a row with every checkpoint's
// completion beside it.
//
// The run view runs with a small fake DOM and mocked RPC, as in tests/app-chat.ts.
//
// Run:  bun --no-install tests/app-battery.ts
import { mock } from "bun:test";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  batteryArgv,
  batteryDecoding,
  batteryHeadings,
  parseBatteryReport,
  readsAsBattery,
} from "../app/src/shared/battery.ts";
import { type JobState, newJob } from "../app/src/shared/jobs.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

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

const REPORT = {
  prompts: ["Iris:", "The lighthouse"],
  maxTokens: 80,
  sampler: { temperature: 0, topP: 1, topK: 0, repeatPenalty: 1.15, repeatLastN: 128, seed: 42 },
  tokenizer: "f",
  checkpoints: [
    {
      path: "/runs/t/m-step2000.gguf",
      step: 2000,
      bytes: 1,
      modifiedAt: 1,
      completions: ["Hello!\nYou:", "was dark"],
    },
    { path: "/x/base.gguf", step: null, bytes: 1, modifiedAt: 1, completions: ["Hi", "stood"] },
  ],
};

console.log("=== the battery job ===");
check(
  "the argv names the checkpoints in order and asks for JSON",
  JSON.stringify(batteryArgv(["/a.gguf", "/b.gguf"])) ===
    '["--models","/a.gguf,/b.gguf","--json"]',
);
check(
  "a path with a comma is refused: --models would split it",
  thrown(() => batteryArgv(["/a,b.gguf"])).includes("has a comma"),
);
check("no checkpoint is refused", thrown(() => batteryArgv([])) === "pick at least one checkpoint");
check(
  "only a battery asked for --json reads as one",
  readsAsBattery({ command: "battery", argv: batteryArgv(["/a"]) }) &&
    !readsAsBattery({ command: "battery", argv: ["--models", "/a"] }) &&
    !readsAsBattery({ command: "generate", argv: ["--json"] }),
);
const cli = schema(COMMANDS, "bun cli.ts") as { commands: { name: string; gpu: boolean }[] };
check(
  "battery is a GPU job, so the job runner queues it behind a running one",
  cli.commands.find((c) => c.name === "battery")?.gpu === true,
);

console.log("=== reading it ===");
const parsed = parseBatteryReport(JSON.stringify(REPORT));
check(
  "headings are the file name, with the recorded step when there is one",
  JSON.stringify(batteryHeadings(parsed)) === '["m-step2000.gguf (step 2000)","base.gguf"]',
);
check(
  "the decoding line says greedy, or the temperature and seed",
  batteryDecoding(parsed) === "2 prompts, greedy, repeat penalty 1.15, up to 80 tokens each" &&
    batteryDecoding({ ...parsed, sampler: { ...parsed.sampler, temperature: 0.8, seed: 7 } })
      .includes("temperature 0.8, seed 7"),
);
check(
  "text that is not JSON is refused",
  thrown(() => parseBatteryReport("battery: 2 prompts")).startsWith("the output is not JSON"),
);
const short = {
  ...REPORT,
  checkpoints: [{ ...REPORT.checkpoints[0], completions: ["only one"] }],
};
check(
  "a checkpoint with a completion missing is refused",
  thrown(() => parseBatteryReport(JSON.stringify(short))).includes("does not match the prompts"),
);

console.log("=== the run view ===");
class FakeElement {
  readonly children: (FakeElement | string)[] = [];
  className = "";
  textContent = "";
  disabled = false;
  checked = false;
  scrollHeight = 0;
  scrollTop = 0;
  clientHeight = 0;
  onclick: (() => void) | null = null;
  onchange: ((e: { target: FakeElement }) => void) | null = null;
  constructor(readonly tag: string) {}
  get childElementCount() {
    return this.children.length;
  }
  append(...nodes: (FakeElement | string | null | undefined | false)[]) {
    for (const n of nodes) if (n !== null && n !== undefined && n !== false) this.children.push(n);
  }
  replaceChildren(...nodes: (FakeElement | string | null | undefined | false)[]) {
    this.children.length = 0;
    this.append(...nodes);
  }
}
function el(tag: string, props: Record<string, unknown> = {}, ...kids: unknown[]) {
  const n = new FakeElement(tag);
  Object.assign(n, props);
  n.append(...(kids as FakeElement[]));
  return n;
}
const all = (n: FakeElement): FakeElement[] => [
  n,
  ...n.children.flatMap((c) => (typeof c === "string" ? [] : all(c))),
];
const text = (n: FakeElement): string =>
  [n.textContent, ...n.children.map((c) => (typeof c === "string" ? c : text(c)))].join(" ");

const job = (over: Partial<JobState>): JobState => ({
  ...newJob({
    id: "j",
    command: "pretrain",
    argv: [],
    gpu: true,
    cwd: "/runs/j",
    paths: [],
    queuedAt: 1,
  }),
  status: "succeeded",
  exitCode: 0,
  ...over,
});
const ckpt = (step: number, exists: boolean) => ({
  step,
  path: `/runs/t/m-step${step}.gguf`,
  current: true,
  exists,
  sizeMB: 1,
  loss: 2,
  at: 1,
});

const started: { command: string; argv: string[] }[] = [];
const went: unknown[] = [];
let stdout = JSON.stringify(REPORT, null, 2);
const state = { runs: new Map<string, JobState>(), schema: null };
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mock.module(path.join(root, "app/src/mainview/app.ts"), () => ({
  go: (v: unknown) => went.push(v),
  listen: () => () => {},
  rpc: {
    request: {
      startJob: async (input: { command: string; argv: string[] }) => {
        started.push(input);
        return { id: `job-${started.length}` };
      },
      getRunLog: async ({ id }: { id: string }) => ({
        lines: id === "train" ? [] : stdout.split("\n").map((t) => ({ stream: "out", text: t })),
        total: 0,
      }),
      getRunSeries: async () => ({
        series: { steps: [], losses: [] },
        heldOut: { set: null, steps: [], losses: [] },
        // Step 6000 was overwritten: it cannot be picked.
        checkpoints: [ckpt(4000, true), ckpt(2000, true), ckpt(6000, false)].sort((a, b) =>
          a.step - b.step
        ),
      }),
    },
  },
  state,
}));
mock.module(path.join(root, "app/src/mainview/chart.ts"), () => ({
  LossChart: class {
    element = el("canvas");
    set() {}
    add() {}
    addCheckpoint() {}
    setRun() {}
    dispose() {}
  },
}));
mock.module(path.join(root, "app/src/mainview/dom.ts"), () => ({
  badge: (s: string, t = s) => el("span", { textContent: t }),
  basename: (p: string) => p.split("/").at(-1),
  button: (t: string, onClick: () => void, className = "button") =>
    el("button", { className, textContent: t, onclick: onClick }),
  el,
  kids: (...xs: unknown[]) => xs.filter((x) => x !== null && x !== undefined && x !== false),
  note: (t: string) => el("p", { textContent: t }),
  when: () => "now",
}));
const { renderRun } = await import(path.join(root, "app/src/mainview/views/run.ts")) as {
  renderRun: (id: string, main: HTMLElement) => () => void;
};
const tick = async () => {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
};

state.runs.set(
  "train",
  job({ id: "train", argv: ["--out", "/runs/t/m.gguf", "--keep-checkpoints"] }),
);
const trainPage = el("main");
renderRun("train", trainPage as unknown as HTMLElement);
await tick();
const boxes = () => all(trainPage).filter((n) => n.tag === "input");
const startButton = () =>
  all(trainPage).find((n) => n.tag === "button" && /prompt battery/.test(n.textContent));
check("each checkpoint on disk can be picked, an overwritten one cannot", boxes().length === 2);
check("nothing picked: the battery button is disabled", startButton()?.disabled === true);
// Picked out of order: the later step first.
for (const i of [1, 0]) {
  const b = boxes()[i];
  b.checked = true;
  b.onchange?.({ target: b });
}
check(
  "two picked make an A/B",
  startButton()?.textContent === "Compare these two on the prompt battery" &&
    startButton()?.disabled === false,
  startButton()?.textContent,
);
const go = startButton()!;
go.onclick?.();
go.onclick?.();
await tick();
check(
  "one battery job starts, over the picked checkpoints in step order, with --json",
  started.length === 1 && started[0].command === "battery" &&
    JSON.stringify(started[0].argv) ===
      '["--models","/runs/t/m-step2000.gguf,/runs/t/m-step4000.gguf","--json"]',
  JSON.stringify(started),
);
check(
  "and the app opens its run",
  JSON.stringify(went.at(-1)) === '{"kind":"run","id":"job-1"}',
);

state.runs.set("bat", job({ id: "bat", command: "battery", argv: batteryArgv(["/a", "/b"]) }));
const batPage = el("main");
renderRun("bat", batPage as unknown as HTMLElement);
await tick();
const rows = all(batPage).filter((n) => n.tag === "tr");
check(
  "a finished battery is a table: a heading row and one row per prompt",
  rows.length === 3 &&
    text(rows[0]).includes("m-step2000.gguf (step 2000)") && text(rows[0]).includes("base.gguf"),
  `rows ${rows.length}`,
);
const cells = rows[1]?.children.filter((c): c is FakeElement => typeof c !== "string") ?? [];
check(
  "each row is the prompt, then every checkpoint's completion in column order",
  cells.map((c) => c.textContent).join("|") === "Iris:|Hello!\nYou:|Hi",
  cells.map((c) => c.textContent).join("|"),
);

state.runs.set(
  "plain",
  job({ id: "plain", command: "battery", argv: ["--models", "/a"] }),
);
const plainPage = el("main");
renderRun("plain", plainPage as unknown as HTMLElement);
await tick();
check(
  "a battery run without --json shows its log only",
  !all(plainPage).some((n) => n.tag === "table"),
);

stdout = "battery: 2 prompts";
const brokenPage = el("main");
renderRun("bat", brokenPage as unknown as HTMLElement);
await tick();
check(
  "output that cannot be read says so",
  text(brokenPage).includes("The battery output could not be read: the output is not JSON"),
);

if (failures > 0) throw new Error(`${failures} app battery checks failed`);
console.log("app-battery: all checks passed");
