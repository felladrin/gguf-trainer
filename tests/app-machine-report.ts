// The home page's "What this machine can train" report: which job it follows, how it
// reads the job's JSON, that it starts once at first launch (never in the self-test),
// and that the report job is a GPU job, so it queues behind a running one.
//
// The home view runs with a small fake DOM and mocked RPC, as in tests/app-chat.ts.
//
// Run:  bun --no-install tests/app-machine-report.ts
import { mock } from "bun:test";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { type JobState, newJob } from "../app/src/shared/jobs.ts";
import {
  isReportJob,
  latestReportJob,
  parseReport,
  REPORT_ARGV,
  rowCells,
  shouldAutoStart,
} from "../app/src/shared/machine-report.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const job = (over: Partial<JobState>): JobState => ({
  ...newJob({
    id: "j",
    command: "bench",
    argv: [...REPORT_ARGV],
    gpu: true,
    cwd: "/runs/j",
    paths: [],
    queuedAt: 1,
  }),
  status: "succeeded",
  exitCode: 0,
  ...over,
});

const ROW = {
  id: "small-95m",
  label: "95M, the Minueza-3 shape",
  hidden: 640,
  layers: 12,
  headDim: 64,
  vocab: 32768,
  seqLen: 2048,
  batch: 8,
  params: 94_700_000,
  verdict: "tight",
  binding: {
    name: "resident total",
    bytes: 100 * 2 ** 30,
    limit: 120 * 2 ** 30,
    limitName: "memory",
  },
  totalBytes: 100 * 2 ** 30,
  measured: {
    tokPerSec: 2440,
    stepMs: 839,
    stepMedianMs: 850,
    peakBytes: 6.5 * 2 ** 30,
    stateBytes: 2e9,
    activationBytesPerToken: 2.6e6,
  },
  skipped: null,
};
const SKIPPED = {
  ...ROW,
  id: "large-411m",
  label: "411M (hidden 1024, 24 layers)",
  verdict: "does not fit",
  measured: null,
  skipped: "its batch-1 estimate, 23.0 GiB, is over half the 40.0 GiB free",
};
const REPORT = {
  device: "test adapter",
  limits: { maxStorageBufferBindingSize: 2 ** 32 - 4, maxBufferSize: 2 ** 32 - 4 },
  memoryBytes: 120 * 2 ** 30,
  steps: 3,
  rows: [ROW, SKIPPED],
};

console.log("=== the report job ===");
check("bench --suite shapes --json is the report", isReportJob(job({})));
check(
  "other bench runs are not",
  !isReportJob(job({ argv: ["--suite", "all", "--json"] })) &&
    !isReportJob(job({ argv: ["--suite", "shapes"] })) &&
    !isReportJob(job({ command: "pretrain" })),
);
const runs = [
  job({ id: "old", queuedAt: 1 }),
  job({ id: "other", command: "demo", argv: [], queuedAt: 9 }),
  job({ id: "new", queuedAt: 5, status: "failed" }),
];
check(
  "the newest report job is followed, whatever its status",
  latestReportJob(runs)?.id === "new",
);
check("first launch: no report job yet starts one", shouldAutoStart([], false));
check(
  "a failed or cancelled report is not restarted on its own",
  !shouldAutoStart([job({ status: "cancelled" })], false),
);
check("the self-test never starts one", !shouldAutoStart([], true));
const bench = schema(COMMANDS, "bun cli.ts") as { commands: { name: string; gpu: boolean }[] };
check(
  "bench is a GPU job, so the job runner queues it behind a running one",
  bench.commands.find((c) => c.name === "bench")?.gpu === true,
);

console.log("=== reading it ===");
const parsed = parseReport(JSON.stringify(REPORT));
const cells = rowCells(parsed.rows[0]);
check("a measured row shows its rate", cells.rate === "2440 tok/s", cells.rate);
check(
  "and how long 1B tokens takes at it",
  cells.billion === `${(1e9 / 2440 / 86400).toFixed(1)} days`,
  cells.billion,
);
check(
  "a verdict names the binding buffer or total and its limit",
  cells.verdict === "tight: resident total needs 100.0 GiB of 120.0 GiB (memory)",
  cells.verdict,
);
const skipped = rowCells(parsed.rows[1]);
check(
  "a skipped row says why, and labels its memory an estimate",
  skipped.rate === `not measured: ${SKIPPED.skipped}` && skipped.memory.endsWith("(estimate)") &&
    skipped.billion === "",
  `${skipped.rate} | ${skipped.memory}`,
);
const refuses = (text: string) => {
  try {
    parseReport(text);
    return "";
  } catch (e) {
    return (e as Error).message;
  }
};
check(
  "text that is not JSON is refused",
  refuses("device: x").startsWith("the report is not JSON"),
);
check(
  "a row neither measured nor skipped is refused",
  refuses(JSON.stringify({ ...REPORT, rows: [{ ...SKIPPED, skipped: null }] })).includes(
    "neither measured",
  ),
);

console.log("=== the home view ===");
class FakeElement {
  readonly children: (FakeElement | string)[] = [];
  className = "";
  textContent = "";
  disabled = false;
  onclick: (() => void) | null = null;
  constructor(readonly tag: string) {}
  append(...nodes: (FakeElement | string | null | undefined | false)[]) {
    for (const n of nodes) if (n !== null && n !== undefined && n !== false) this.children.push(n);
  }
  replaceChildren(...nodes: (FakeElement | string | null | undefined | false)[]) {
    this.children.length = 0;
    this.append(...nodes);
  }
}
function el(
  tag: string,
  props: Record<string, unknown> = {},
  ...kids: (FakeElement | string | null)[]
) {
  const n = new FakeElement(tag);
  Object.assign(n, props);
  n.append(...kids);
  return n;
}
const all = (n: FakeElement): FakeElement[] => [
  n,
  ...n.children.flatMap((c) => (typeof c === "string" ? [] : all(c))),
];
const text = (n: FakeElement): string =>
  [n.textContent, ...n.children.map((c) => (typeof c === "string" ? c : text(c)))].join(" ");

const started: { command: string; argv: string[] }[] = [];
let listener: ((j: JobState) => void) | undefined;
const state = {
  info: { selftest: false },
  runs: new Map<string, JobState>(),
  recipes: new Map(),
  view: { kind: "home" },
};
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
mock.module(path.join(root, "app/src/mainview/app.ts"), () => ({
  go: () => {},
  listen: (l: { jobUpdate?: (j: JobState) => void }) => {
    listener = l.jobUpdate;
    return () => {};
  },
  recipeById: () => undefined,
  rpc: {
    request: {
      startJob: async (input: { command: string; argv: string[] }) => {
        started.push(input);
        return { id: `job-${started.length}` };
      },
      getRunLog: async () => ({
        lines: JSON.stringify(REPORT, null, 2).split("\n").map((t) => ({ stream: "out", text: t })),
        total: 1,
      }),
      pickPath: async () => ({ path: null }),
      // Home also lists the presets; none here.
      listPresets: async () => ({ dir: "", files: [] }),
    },
  },
  state,
}));
mock.module(path.join(root, "app/src/mainview/dom.ts"), () => ({
  badge: (s: string, t = s) => el("span", { textContent: t }),
  button: (t: string, onClick: () => void, className = "button") =>
    el("button", { className, textContent: t, onclick: onClick }),
  el,
  note: (t: string) => el("p", { textContent: t }),
  when: () => "now",
}));
mock.module(path.join(root, "app/src/mainview/views/run.ts"), () => ({
  statusText: (j: JobState) => j.status,
}));
mock.module(path.join(root, "app/src/shared/recipes.ts"), () => ({
  recipes: () => [],
  parsePreset: () => {
    throw new Error("no preset expected");
  },
  SIZE_PRESETS: [],
}));
const home = await import(path.join(root, "app/src/mainview/views/home.ts")) as {
  autoStartMachineReport: () => Promise<void>;
  renderHome: (main: HTMLElement) => () => void;
};
const tick = () => new Promise((r) => setTimeout(r, 0));

state.info.selftest = true;
await home.autoStartMachineReport();
check("the self-test launch starts nothing", started.length === 0, String(started.length));
state.info.selftest = false;
await home.autoStartMachineReport();
await home.autoStartMachineReport();
check(
  "first launch starts the report once",
  started.length === 1 && started[0].command === "bench" &&
    started[0].argv.join(" ") === REPORT_ARGV.join(" "),
  JSON.stringify(started),
);

const main = new FakeElement("main");
home.renderHome(main as unknown as HTMLElement);
await tick();
const waiting = job({ id: "job-1", status: "queued" });
state.runs.set(waiting.id, waiting);
listener?.(waiting);
await tick();
check(
  "a queued report says it waits for the GPU",
  text(main).includes("Waiting for the GPU"),
);
const done = job({ id: "job-1", status: "succeeded" });
state.runs.set(done.id, done);
listener?.(done);
await tick();
await tick();
const rows = all(main).filter((n) => n.tag === "tr");
check(
  "a finished report becomes a table: a header and one row per size",
  rows.length === 3 && text(rows[1]).includes("2440 tok/s") &&
    text(rows[2]).includes("not measured"),
  `rows ${rows.length}`,
);
check(
  "the table says the days assume the batch-1 rate and the memory check can be optimistic",
  text(main).includes("assumes the batch-1 rate") && text(main).includes("can be optimistic"),
);
const again = all(main).find((n) => n.tag === "button" && n.textContent === "Measure this machine");
again?.onclick?.();
again?.onclick?.();
check(
  "Measure this machine starts one more report, once per click until it starts",
  started.length === 2 && again?.disabled === true,
  `started ${started.length}`,
);

if (failures > 0) throw new Error(`${failures} machine report checks failed`);
console.log("app-machine-report: all checks passed");
