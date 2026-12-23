// The run page's section bar (app/src/mainview/views/run.ts, app/src/shared/runs.ts): it
// lists only the sections a run has, a click scrolls to one, and a link with a section opens
// the page there once what the page loads is in. A guide opens a failed step at its log.
//
// The run view runs with a small fake DOM and mocked RPC, as in tests/app-battery.ts.
//
// Run:  bun --no-install tests/app-run-sections.ts
import { mock } from "bun:test";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { batteryArgv } from "../app/src/shared/battery.ts";
import { type JobState, newJob } from "../app/src/shared/jobs.ts";
import { guideRunSection, runSections } from "../app/src/shared/runs.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

console.log("=== which sections a run has ===");
check(
  "Overview and Log always, in page order",
  JSON.stringify(runSections({ loss: false, checkpoints: false, battery: false })) ===
    '["overview","log"]',
);
check(
  "every section, in page order",
  JSON.stringify(runSections({ loss: true, checkpoints: true, battery: true })) ===
    '["overview","loss","checkpoints","battery","log"]',
);
check(
  "a guide opens a failed run at its log, any other at the top",
  guideRunSection("failed") === "log" && guideRunSection("succeeded") === undefined &&
    guideRunSection("running") === undefined && guideRunSection("cancelled") === undefined,
);

console.log("=== the run view ===");
/** Every scrollIntoView call: the section's id and how it scrolled. */
const scrolls: string[] = [];
class FakeElement {
  readonly children: (FakeElement | string)[] = [];
  id = "";
  hidden = false;
  className = "";
  textContent = "";
  disabled = false;
  checked = false;
  scrollHeight = 0;
  scrollTop = 0;
  clientHeight = 0;
  onclick: (() => void) | null = null;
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
  scrollIntoView(o: { behavior: string }) {
    scrolls.push(`${this.id} ${o.behavior}`);
  }
  scrollTo(o: { top: number; behavior: string }) {
    scrolls.push(`${this.tag} to ${o.top} ${o.behavior}`);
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
const bar = (page: FakeElement) => all(page).find((n) => n.className === "section-bar")!;
const labels = (page: FakeElement) =>
  bar(page).children.map((b) => (b as FakeElement).textContent).join(",");

const job = (over: Partial<JobState>): JobState => ({
  ...newJob({
    id: "j",
    command: "pretrain",
    argv: ["--out", "/runs/t/m.gguf"],
    gpu: true,
    cwd: "/runs/j",
    paths: [],
    queuedAt: 1,
  }),
  status: "succeeded",
  exitCode: 0,
  ...over,
});
const series = (steps: number[]) => ({
  series: { steps, losses: steps.map(() => 2) },
  heldOut: { set: null, steps: [], losses: [] },
  checkpoints: steps.length
    ? [{ step: 4, path: "/runs/t/m.gguf", current: true, exists: true, sizeMB: 1, loss: 2, at: 1 }]
    : [],
});
const STEP_LINE = "  step     3  loss 2.5000  (4.00 st/s, 0.1min, eta 0:10)";
const BATTERY = JSON.stringify({
  prompts: ["Iris:"],
  maxTokens: 8,
  sampler: { temperature: 0, topP: 1, topK: 0, repeatPenalty: 1, repeatLastN: 64, seed: 1 },
  checkpoints: [{ path: "/runs/t/m.gguf", step: 4, completions: ["Hello"] }],
});

const state = { runs: new Map<string, JobState>(), schema: null };
const bySeries: Record<string, ReturnType<typeof series>> = {};
/** A run whose log answers only when the test says so. */
let releaseSlow = () => {};
type Lines = (id: string, from: number, lines: { stream: string; text: string }[]) => void;
let jobLines: Lines = () => {};
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mock.module(path.join(root, "app/src/mainview/app.ts"), () => ({
  go: () => {},
  listen: (l: { jobLines?: Lines }) => {
    if (l.jobLines) jobLines = l.jobLines;
    return () => {};
  },
  rpc: {
    request: {
      getRunLog: ({ id }: { id: string }) => {
        const answer = id === "bat"
          ? { lines: [{ stream: "out", text: BATTERY }], total: 1 }
          : { lines: [{ stream: "err", text: "error: it broke" }], total: 1 };
        return id === "slow"
          ? new Promise((resolve) => (releaseSlow = () => resolve(answer)))
          : Promise.resolve(answer);
      },
      getRunSeries: async ({ id }: { id: string }) => bySeries[id] ?? series([]),
      getRunFailure: async ({ id }: { id: string }) =>
        id === "failed"
          ? { message: "x", meaning: "the data is wrong", fix: "fix the data" }
          : null,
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
    addHeldOut() {}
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
  renderRun: (id: string, main: HTMLElement, section?: string) => () => void;
};
const tick = async () => {
  for (let i = 0; i < 5; i++) await new Promise((r) => setTimeout(r, 0));
};
const open = async (id: string, section?: string) => {
  const page = el("main");
  scrolls.length = 0;
  const dispose = renderRun(id, page as unknown as HTMLElement, section);
  await tick();
  return { page, dispose };
};

state.runs.set("train", job({ id: "train" }));
bySeries.train = series([0, 1, 2, 3, 4]);
const train = await open("train");
check(
  "a training run with steps and a checkpoint lists all its sections",
  labels(train.page) === "Overview,Loss,Checkpoints,Log",
  labels(train.page),
);
check("opened without a section, it stays at the top", scrolls.length === 0, scrolls.join("; "));
const logButton = bar(train.page).children.find((b) => (b as FakeElement).textContent === "Log");
(logButton as FakeElement).onclick?.();
check(
  "a click on Log scrolls the log section into view, smoothly",
  scrolls.join("; ") === "run-log smooth",
  scrolls.join("; "),
);
const overviewButton = bar(train.page).children.find((b) =>
  (b as FakeElement).textContent === "Overview"
);
(overviewButton as FakeElement).onclick?.();
check(
  "a click on Overview scrolls the page back to its top, not to just under the bar",
  scrolls.join("; ") === "run-log smooth; main to 0 smooth",
  scrolls.join("; "),
);

state.runs.set("failed", job({ id: "failed", status: "failed", exitCode: 2 }));
const failed = await open("failed", "log");
check(
  "a run that failed before its first step has no Loss and no Checkpoints",
  labels(failed.page) === "Overview,Log",
  labels(failed.page),
);
check(
  "opened at its log, it scrolls there once, at once, after the page has loaded",
  scrolls.join("; ") === "run-log auto",
  scrolls.join("; "),
);
const logSection = all(failed.page).find((n) => n.id === "run-log")!;
check(
  "the failure box sits in the log section, above the log, so it lands in view with it",
  /What it means.*the data is wrong.*Fix.*fix the data.*error: it broke/s.test(text(logSection)),
  text(logSection),
);
await open("failed", "checkpoints");
check("a section the run does not have leaves it at the top", scrolls.length === 0);

state.runs.set("demo", job({ id: "demo", command: "demo", argv: [] }));
const demo = await open("demo");
jobLines("demo", 1, [{ stream: "out", text: STEP_LINE }]);
check(
  "a command with no loss chart lists no Loss, even when it prints step lines",
  labels(demo.page) === "Overview,Log",
  labels(demo.page),
);

state.runs.set(
  "bat",
  job({ id: "bat", command: "battery", argv: batteryArgv(["/runs/t/m.gguf"]) }),
);
const bat = await open("bat", "battery");
check(
  "a battery that reads as a table has Side by side, and opens there",
  labels(bat.page) === "Overview,Side by side,Log" && scrolls.join("; ") === "run-battery auto",
  `${labels(bat.page)}; ${scrolls.join("; ")}`,
);

state.runs.set("live", job({ id: "live", status: "running", exitCode: null }));
const live = await open("live");
check(
  "a running training run before its first step: no Loss yet",
  labels(live.page) === "Overview,Log",
);
jobLines("live", 1, [{ stream: "out", text: STEP_LINE }]);
check(
  "its first step line adds Loss to the bar",
  labels(live.page) === "Overview,Loss,Log",
  labels(live.page),
);

state.runs.set("slow", job({ id: "slow", status: "failed", exitCode: 2 }));
const slow = await open("slow", "log");
slow.dispose();
releaseSlow();
await tick();
check("a page closed before it loaded scrolls nothing", scrolls.length === 0, scrolls.join("; "));

console.log("=== a chat session's run page ===");
// Run again or Edit and run would start a session in the old run folder, with no
// page to send it turns (#208), so a session's page offers its Chat page instead.
(state as { schema: unknown }).schema = { commands: [{ name: "generate", flags: [] }] };
const buttons = (page: FakeElement) =>
  all(page).filter((n) => n.tag === "button").map((n) => n.textContent);
const generate = (id: string, argv: string[]) =>
  job({
    id,
    command: "generate",
    argv: ["--model", "/w/m.gguf", "--chat", ...argv],
    gpu: true,
    paths: [{ flag: "model", kind: "file-in", value: "/w/m.gguf", fromDefault: false }],
  });
state.runs.set("chat", generate("chat", ["--session", "/runs/chat"]));
const chat = await open("chat");
check(
  "no Run again and no Edit and run, and a way to its Chat page",
  !buttons(chat.page).includes("Run again") && !buttons(chat.page).includes("Edit and run") &&
    buttons(chat.page).includes("Chat with this model"),
  buttons(chat.page).join(", "),
);
state.runs.set("once", generate("once", ["--prompt", "hi"]));
const once = await open("once");
check(
  "a one-shot generate run keeps Run again and Edit and run",
  buttons(once.page).includes("Run again") && buttons(once.page).includes("Edit and run") &&
    !buttons(once.page).includes("Chat with this model"),
  buttons(once.page).join(", "),
);

if (failures > 0) throw new Error(`${failures} app run section checks failed`);
console.log("app-run-sections: all checks passed");
