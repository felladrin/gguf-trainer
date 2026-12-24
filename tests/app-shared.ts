// The desktop app's pure logic: form values to argv, path resolution, a job's
// state from its output, and the one-GPU-job queue rule.
//
// These are the parts of the app that decide what runs and with which flags, so
// they are tested here rather than by clicking through the window. They import
// nothing from Electrobun, which is what keeps them runnable from the suite.
//
// Run:  bun tests/app-shared.ts
import {
  buildArgv,
  displayCommand,
  type PathOps,
  resolveArgvPaths,
} from "../app/src/shared/argv.ts";
import {
  endNotice,
  type JobState,
  jobsToStart,
  newJob,
  NOTIFY_AFTER_MS,
  reduceJob,
  shouldNotify,
  stepsAtRisk,
} from "../app/src/shared/jobs.ts";
import type { CliCommand, CliFlag } from "../app/src/shared/schema.ts";
import { groupCommands, parseSchema } from "../app/src/shared/schema.ts";
import { formatCkptLine, formatStepLine } from "../src/train/progress.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import {
  failurePatterns,
  type FailureRow,
  matchFailure,
  parseFailureTable,
} from "../app/src/shared/failures.ts";
import { decideRunVerdict } from "../src/train/run-record.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
const throws = (f: () => unknown) => {
  try {
    f();
    return false;
  } catch {
    return true;
  }
};

const flag = (name: string, rest: Partial<CliFlag> = {}): CliFlag => ({
  name,
  type: "string",
  describe: "",
  alias: null,
  required: false,
  default: null,
  choices: null,
  placeholder: null,
  path: null,
  ...rest,
});
const cmd: CliCommand = {
  name: "pretrain",
  summary: "",
  details: null,
  examples: [],
  group: "train",
  gpu: true,
  flags: [
    flag("data", { required: true, placeholder: "PATH", path: "file-in" }),
    flag("out", { required: true, placeholder: "PATH", path: "file-out" }),
    flag("text", { placeholder: "PATH[,PATH]", path: "file-in" }),
    flag("steps", { type: "number", required: true }),
    flag("lr", { type: "number", default: 0.01 }),
    flag("arch", { default: "gemma3", choices: ["gemma3", "llama"] }),
    flag("out-dir", { default: "demo-out", placeholder: "DIR", path: "dir-out" }),
    flag("recompute", { type: "boolean", default: false }),
    flag("tied", { type: "boolean", default: true }),
  ],
};

console.log("=== buildArgv ===");
check("an untouched form is an empty argv", same(buildArgv(cmd, {}), []));
check(
  "values at their default are omitted, including a number typed differently",
  same(buildArgv(cmd, { lr: "0.010", arch: "gemma3", recompute: false, tied: true }), []),
);
check(
  "changed values appear once each, in the CLI's flag order",
  same(
    buildArgv(cmd, { steps: "20", data: "a b.tokens", arch: "llama", lr: "0.001" }),
    ["--data", "a b.tokens", "--steps", "20", "--lr", "0.001", "--arch", "llama"],
  ),
  "a space stays inside one element: nothing is quoted",
);
check(
  "booleans become --flag or --no-flag, only when they differ from the default",
  same(buildArgv(cmd, { recompute: true, tied: false }), ["--recompute", "--no-tied"]),
);
check(
  "an empty text field is omitted, even when required",
  same(buildArgv(cmd, { data: "  " }), []),
);
check("text is trimmed", same(buildArgv(cmd, { steps: " 5 " }), ["--steps", "5"]));
check("an unknown flag is refused", throws(() => buildArgv(cmd, { stepz: "5" })));
check("a boolean given text is refused", throws(() => buildArgv(cmd, { recompute: "yes" })));
check("text given a boolean is refused", throws(() => buildArgv(cmd, { data: true })));

console.log("\n=== resolveArgvPaths ===");
const existing = new Set(["/ws/corpus.tokens", "/ws/a.txt"]);
const ops: PathOps = {
  isAbsolute: (p) => p.startsWith("/"),
  join: (a, b) => `${a}/${b}`,
  exists: (p) => existing.has(p),
};
const where = { workspace: "/ws", cwd: "/runs/1" };
{
  const r = resolveArgvPaths(
    cmd,
    [
      "--data",
      "corpus.tokens",
      "--out",
      "out/m.gguf",
      "--steps",
      "5",
      "--text",
      "a.txt,/abs/b.txt",
    ],
    where,
    ops,
  );
  check(
    "relative inputs and outputs resolve against the workspace; absolute ones stay",
    same(r.argv, [
      "--data",
      "/ws/corpus.tokens",
      "--out",
      "/ws/out/m.gguf",
      "--steps",
      "5",
      "--text",
      "/ws/a.txt,/abs/b.txt",
    ]),
    r.argv.join(" "),
  );
  check(
    "a path flag left at its default is listed under the job's cwd",
    same(r.paths.at(-1), {
      flag: "out-dir",
      kind: "dir-out",
      value: "/runs/1/demo-out",
      fromDefault: true,
    }),
  );
}
{
  const r = resolveArgvPaths(cmd, ["--data", "HuggingFaceTB/smol-smoltalk"], where, ops);
  check(
    "an input that does not exist in the workspace passes through (a dataset id)",
    same(r.argv, ["--data", "HuggingFaceTB/smol-smoltalk"]),
  );
}
check(
  "a value that looks like a flag is still a value",
  same(resolveArgvPaths(cmd, ["--out", "--weird"], where, ops).argv, ["--out", "/ws/--weird"]),
);
check(
  "the command line for display quotes only what needs it",
  displayCommand("gguf-trainer", "pretrain", ["--data", "a b.tokens", "--steps", "5"]) ===
    'gguf-trainer pretrain --data "a b.tokens" --steps 5',
);

console.log("\n=== job state ===");
const job = (id: string, gpu: boolean, queuedAt: number): JobState =>
  newJob({ id, command: "x", argv: [], gpu, cwd: "/", paths: [], queuedAt });
{
  let s = reduceJob(job("a", true, 1), { type: "started", at: 10, pid: 1, pgid: 1 });
  const mem = { pool: 1e6, state: 1e6, total: 2e6 };
  for (
    const line of [
      formatStepLine(100, 3.5, 0.2, 60, 600),
      "  something else the trainer prints",
      formatCkptLine({
        step: 110,
        file: "m.gguf",
        bytes: 1e6,
        optBytes: 1e6,
        loss: 3.4,
        rate: 0.2,
        etaSec: 500,
        mem,
      }),
      formatStepLine(117, 3.3, 0.21, 90, 400),
    ]
  ) s = reduceJob(s, { type: "line", text: line, at: 15 });
  check(
    "step and checkpoint lines are parsed from the output",
    s.lastStep?.step === 117 && s.lastStep.loss === 3.3 && s.lastCkpt?.step === 110 &&
      s.firstStep === 100,
  );
  check("a cancel would lose the 7 steps since the checkpoint", stepsAtRisk(s) === 7);
  check(
    "each checkpoint is kept with the time its line arrived",
    s.checkpoints.length === 1 && s.checkpoints[0].step === 110 && s.checkpoints[0].at === 15,
  );
  // A crash between saving meta.json and appending the line to the run's
  // record makes the next launch read that line again.
  const again = reduceJob(s, {
    type: "line",
    text: formatCkptLine({
      step: 110,
      file: "m.gguf",
      bytes: 1e6,
      optBytes: 1e6,
      loss: 3.4,
      rate: 0.2,
      etaSec: 500,
      mem,
    }),
    at: 99,
  });
  check(
    "a checkpoint line read twice keeps one entry, with its first time",
    again.checkpoints.length === 1 && again.checkpoints[0].at === 15,
    `${again.checkpoints.length} entries`,
  );
  s = reduceJob(s, { type: "cancel-requested", at: 20 });
  check("a cancel request alone does not end a running job", s.status === "running");
  s = reduceJob(s, { type: "exited", code: null, signal: "SIGINT", at: 30 });
  check(
    "a job that exits after a cancel request is cancelled",
    s.status === "cancelled" && s.endedAt === 30,
  );
  check(
    "an ended job ignores later events",
    reduceJob(s, { type: "exited", code: 0, signal: null, at: 40 }).status === "cancelled",
  );
}
{
  const fresh = reduceJob(job("b", false, 1), { type: "started", at: 1, pid: 1, pgid: 1 });
  check("no step line yet means nothing to count", stepsAtRisk(fresh) === null);
  const one = reduceJob(fresh, { type: "line", text: formatStepLine(40, 1, 1, 1, 1), at: 2 });
  const two = reduceJob(one, { type: "line", text: formatStepLine(45, 1, 1, 1, 1), at: 3 });
  check("with no checkpoint, the steps since the first one are at risk", stepsAtRisk(two) === 5);
  check(
    "exit codes: 0 succeeded, 2 failed with its code",
    reduceJob(fresh, { type: "exited", code: 0, signal: null, at: 2 }).status === "succeeded" &&
      same(
        (({ status, exitCode }) => ({ status, exitCode }))(
          reduceJob(fresh, { type: "exited", code: 2, signal: null, at: 2 }),
        ),
        { status: "failed", exitCode: 2 },
      ),
  );
  check(
    "a queued job cancels at once",
    reduceJob(job("c", true, 1), { type: "cancel-requested", at: 5 }).status === "cancelled",
  );
}

console.log("\n=== the queue ===");
{
  const running = reduceJob(job("g1", true, 1), { type: "started", at: 1, pid: 1, pgid: 1 });
  const jobs = [
    running,
    job("g2", true, 2),
    job("c1", false, 3),
    job("g3", true, 4),
    job("c2", false, 5),
  ];
  check(
    "while a GPU job runs, only the non-GPU jobs start",
    same(jobsToStart(jobs), ["c1", "c2"]),
    jobsToStart(jobs).join(","),
  );
  const done = reduceJob(running, { type: "exited", code: 0, signal: null, at: 9 });
  check(
    "when it ends, exactly one GPU job starts, the oldest",
    same(jobsToStart([done, ...jobs.slice(1)]), ["c1", "c2", "g2"]),
  );
  check(
    "two idle GPU jobs never start together",
    same(jobsToStart([job("x", true, 2), job("y", true, 1)]), ["y"]),
  );
}

console.log("\n=== when a run's end shows a notification ===");
{
  const ran = (
    status: JobState["status"],
    ms: number,
    startedAt: number | null = 1000,
    argv: string[] = [],
  ) => ({
    command: "generate",
    argv,
    status,
    startedAt,
    endedAt: startedAt === null ? 5000 : startedAt + ms,
  });
  check(
    "a running job that ends after a minute notifies, whatever the outcome",
    (["succeeded", "failed", "cancelled", "ended"] as const).every((to) =>
      shouldNotify("running", ran(to, NOTIFY_AFTER_MS), false)
    ),
  );
  check(
    "one that ran a moment less than a minute does not",
    !shouldNotify("running", ran("succeeded", NOTIFY_AFTER_MS - 1), false),
  );
  check(
    "a queued job that is cancelled never ran, so it does not",
    !shouldNotify("queued", ran("cancelled", 0, null), false),
  );
  check(
    "only an end that leaves running counts, whatever the times say",
    !shouldNotify("queued", ran("failed", NOTIFY_AFTER_MS), false),
  );
  check(
    "a job that starts, or is still running, does not",
    !shouldNotify("queued", { ...ran("running", 0, 1), endedAt: null }, false) &&
      !shouldNotify("running", ran("running", NOTIFY_AFTER_MS * 9, 1), false),
  );
  check(
    "a chat session's end never notifies, while a one-shot generate run as long does",
    (["succeeded", "failed", "cancelled", "ended"] as const).every((to) =>
      !shouldNotify(
        "running",
        ran(to, 30 * NOTIFY_AFTER_MS, 1000, ["--chat", "--session", "/r"]),
        false,
      )
    ) && shouldNotify("running", ran("succeeded", 30 * NOTIFY_AFTER_MS, 1000, ["--chat"]), false),
  );
  check(
    "nothing notifies during the self-test",
    !shouldNotify("running", ran("failed", 30 * NOTIFY_AFTER_MS), true),
  );

  const ended = (
    status: JobState["status"],
    argv: string[],
    rest: Partial<JobState> = {},
  ): JobState => ({
    ...newJob({ id: "n", command: "pretrain", argv, gpu: true, cwd: "/", paths: [], queuedAt: 1 }),
    status,
    ...rest,
  });
  const out = ["--data", "d.tokens", "--out", "/runs/x/tiny.gguf"];
  const log = ["step 1", "error: first problem", "  at somewhere", "error: last problem", "bye"];
  check(
    "the title names the command and the outcome, the body the --out file name",
    same(endNotice(ended("succeeded", out), null, log), {
      title: "pretrain succeeded",
      body: "tiny.gguf",
    }) &&
      endNotice(ended("cancelled", ["--out", "C:\\runs\\win.gguf"]), null, []).body ===
        "win.gguf",
  );
  check(
    "a command without --out gets the title alone",
    same(endNotice(ended("succeeded", ["--model", "m.gguf"]), null, []), {
      title: "pretrain succeeded",
      body: "",
    }),
  );
  check(
    "a failure shows the failure-table meaning, without its backticks",
    endNotice(ended("failed", out), "the `--mask` file is stale", log).body ===
      "tiny.gguf\nthe --mask file is stale",
  );
  check(
    "without a matching row it shows the last error line",
    endNotice(ended("failed", out), null, log).body === "tiny.gguf\nerror: last problem",
  );
  check(
    "without an error line, the note (a spawn failure), then the exit code",
    endNotice(ended("failed", out, { note: "spawn refused" }), null, ["bye"]).body ===
        "tiny.gguf\nspawn refused" &&
      endNotice(ended("failed", out, { exitCode: 2 }), null, []).body ===
        "tiny.gguf\nIt exited with code 2.",
  );
  const adopted = endNotice(ended("ended", out), null, log);
  check(
    "a run adopted from an earlier session says its outcome is unknown, with its last error",
    adopted.title === "pretrain ended" && /outcome is unknown/.test(adopted.body) &&
      adopted.body.endsWith("\nerror: last problem"),
    JSON.stringify(adopted),
  );
}

console.log("\n=== the schema ===");
{
  const s = parseSchema(JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts"))));
  check(
    "commands group under help's headings, in help's order",
    same(groupCommands(s).map((g) => g.group), [
      "prepare data",
      "train",
      "evaluate",
      "ship a model",
      "check the install",
    ]),
  );
}

console.log("\n=== the failure table, matched against a failed run's log ===");
{
  const repo = fileURLToPath(new URL("..", import.meta.url));
  const manual = readFileSync(`${repo}agents.md`, "utf8");
  const rows = parseFailureTable(manual);
  const section = manual.slice(manual.indexOf("## When something fails"));
  const tableLines = section.slice(0, section.indexOf("\n## ", 4)).split("\n")
    .filter((l) => l.startsWith("| "));
  check(
    "every body row of the agents.md table is parsed",
    rows.length === tableLines.length - 2 && rows.length > 0,
    `${rows.length} rows, ${tableLines.length} table lines`,
  );

  // Rows whose Message is a symptom, not a printed message: nothing to match.
  const SYMPTOMS = [
    "NaN loss partway into a run",
    "a loss far worse than the checkpoint deserves",
    "OOM at long context",
    "OOM because a full fine-tune does not fit",
    "an export that never finishes",
  ];
  // One real message per printed form, in the shape its raise site prints it.
  // Keyed by the row's first message span, so a new row needs a fixture here.
  const FIXTURES: Record<string, string[]> = {
    "--resume config mismatch (hidden: built 512 vs checkpoint 640)": [
      "--resume config mismatch (layers: built 4 vs checkpoint 6); build the same shape as the ckpt",
    ],
    "--resume schedule mismatch (steps: given 6000 vs checkpoint 5000)": [
      "--resume schedule mismatch (steps: given 6000 vs checkpoint 5000; lr: given 0.02 vs checkpoint 0.01)",
    ],
    "--resume <file> is an unfinished run at step N of M. Continue it with: --steps ... --start-step ...":
      [
        "--resume out/m.gguf is an unfinished run at step 2500 of 5000. Continue it with: --steps 5000 --start-step 2500 --lr 0.01 --aux-lr 0.003",
      ],
    "--resume <file> holds all N steps of its schedule, so there is nothing to continue": [
      "--resume out/m.gguf holds all 5000 steps of its schedule, so there is nothing to continue. " +
      "Pass --start-step 0 to start a new schedule from these weights.",
    ],
    "--resume mode mismatch (checkpoint pretrain vs current finetune)": [
      "--resume mode mismatch (checkpoint finetune vs current pretrain); a finetune checkpoint cannot continue as a pretrain run",
    ],
    "--resume tokenizer mismatch (checkpoint ... vs current ...)": [
      `--resume tokenizer mismatch (checkpoint ${"a".repeat(64)} vs current ${
        "b".repeat(64)
      }); reuse the tokenizer`,
    ],
    "another run (pid 4242, started 2026-12-13 14:02) is writing <out>": [
      "another run (pid 4242, started 2026-12-13 14:02) is writing out/base.gguf; stop it first, " +
      "or pick another --out",
      "another run on box2 (pid 4242, started 2026-12-13 14:02) is writing out/base.gguf; its pid " +
      "cannot be checked from this machine, so stop it there, or remove out/base.gguf.lock if " +
      "that run is gone",
    ],
    "<file>.optstate is from step 4500 and <file> is from step 5000": [
      "out/base.gguf.optstate is from step 4500 and out/base.gguf is from step 5000: " +
      "restore the matching pair, or pass --cold-optimizer to continue with fresh momentum",
    ],
    // Printed by `tokenize` for a card truncated mid-string (card.ts readCard).
    "cannot read data card <file>.card.json": [
      "cannot read data card data/a.txt.card.json " +
      "(SyntaxError: JSON Parse error: Unterminated string); fix or remove it",
    ],
    // A runtime failure, so cli.ts prefixes `corpus failed: `; the cause is hf.ts getJSON's.
    "cannot read the Hub metadata of <id> for its data card": [
      "corpus failed: cannot read the Hub metadata of org/corpus for its data card: " +
      "HF request failed 503 Service Unavailable for https://huggingface.co/api/datasets/org/corpus: ",
    ],
    // The same prefix; the Datasets Server's 501 for a dataset that ships a loading script.
    "cannot list the data files of <id> [<config>/<split>]": [
      "corpus failed: cannot list the data files of org/corpus [default/train]: " +
      "HF request failed 501 Not Implemented for https://datasets-server.huggingface.co/parquet?dataset=org%2Fcorpus: " +
      '{"error":"Cannot get the config names for the dataset."}',
    ],
    "no sibling tokenizer <prefix>.tokenizer.json": [
      "no sibling tokenizer data/c.tokenizer.json for data/c.tokens (run `tokenize` first)",
    ],
    "does not encode [...] atomically": [
      "base.tokenizer.json does not encode [<|im_start|>, <|im_end|>] atomically, which the ChatML template needs",
    ],
    // maskMismatch's two forms (src/data/tokens.ts), as preview and finetune print them.
    "mask <path> has N tokens, corpus has M": [
      "mask data/chat.mask has 1200 tokens, corpus has 1300; data/chat.mask and " +
      "data/chat.tokens must come from one chat-corpus run, so rebuild both together",
      "data/chat.mask is 2401 bytes, not a whole number of 2-byte tokens; data/chat.mask and " +
      "data/chat.tokens must come from one chat-corpus run, so rebuild both together",
    ],
    "mask supervises nothing": [
      "mask supervises nothing: check the ChatML specials and the template",
    ],
    "no GPU adapter found, and <command> needs one": [
      "no GPU adapter found, and training needs one",
    ],
    "parity probe failed": ["parity probe failed"],
    "error: could not load the WebGPU runtime (dawn.node): <reason>": [
      "could not load the WebGPU runtime (dawn.node): libvulkan.so.1: cannot open shared object file",
    ],
    "bindings I and J are the same buffer and K is read_write": [
      "matmul: bindings 0 and 2 are the same buffer and 2 is read_write, which WebGPU forbids (section 14.1)",
      "softmax: binding 3 is bound but no `@binding(3) var<...>` declaration was parsed from its WGSL, so its access mode is unknown",
    ],
    "GPU storage buffer of N MiB exceeds this device's limit": [
      "GPU storage buffer of 4096.5 MiB exceeds this device's limit of 2048 MiB",
    ],
    "an item's stem rendered to nothing": [
      "hellaswag: an item's stem rendered to nothing, so it cannot be scored.",
      "hellaswag: an item's choice rendered to nothing, so it cannot be scored.",
    ],
    "a choice takes N tokens and needs one more of context": [
      "a choice takes 2048 tokens and needs one more of context, but this model's context is 2048",
      "a choice rendered to 0 tokens, so there is nothing to score",
      "the stem rendered to 0 tokens, so nothing predicts the first choice token",
    ],
    'GGUF tensor "X" has dims [...], but this model wants [...]': [
      'GGUF tensor "blk.0.attn_q.weight" has dims [512, 512], but this model wants [512, 640]',
    ],
    "dequantize: N elements of ggml type T need B bytes, got C": [
      "dequantize: 4096 elements of ggml type 2 need 2304 bytes, got 2000",
    ],
    "<file>: token N at position M is outside [0,V)": [
      "data/c.tokens: token 70000 at position 12 is outside [0,32000). Retokenize",
    ],
    "<file> was tokenized with a different tokenizer: vocab A against the current B": [
      "data/c.tokens was tokenized with a different tokenizer: vocab 32000 against the current 16384. Delete it",
    ],
    "<file> was tokenized with a different tokenizer: the same V tokens but different merges or specials":
      [
        "data/c.tokens was tokenized with a different tokenizer: the same 16384 tokens but different merges or specials. Delete it",
      ],
    "<file> was written A bytes per token and is about to be read as B": [
      "data/c.tokens was written 2 bytes per token and is about to be read as 4",
    ],
    "<file>.id is not readable JSON": [
      "data/c.tokens.id is not readable JSON; delete it and rebuild data/c.tokens",
    ],
    "Tokenizer match: <file> predates the .id stamp, so it cannot be checked": [
      "Tokenizer match: data/c.tokens predates the .id stamp, so it cannot be checked",
    ],
    "Token file: <file> predates the .id stamp, so its id width cannot be checked against this checkpoint":
      [
        "Token file: data/c.tokens predates the .id stamp, so its id width cannot be checked against this checkpoint",
      ],
    "<file> is N bytes and its stamp was written for M": [
      "data/c.tokens is 4000 bytes and its stamp was written for 8000. Something rewrote it",
    ],
    "id N at position M is not an integer in [0,V)": [
      "embedding: id 70000 at position 3 is not an integer in [0,32000). Retokenize",
    ],
    "teacher id N at slot J of row T is not an integer in [0,V)": [
      "softCrossEntropy: teacher id 70000 at slot 2 of row 5 is not an integer in [0,32000)",
    ],
    "target N at position M is not -1 (ignore) or an integer in [0,V)": [
      "crossEntropy: target 70000 at position 3 is not -1 (ignore) or an integer in [0,32000)",
    ],
    "rollout parity failed: mean absolute log-prob difference A, p95 B": [
      "rollout parity failed: mean absolute log-prob difference 0.512000, p95 1.250000; first prompt row 3 (What is 2+2?) diff 1.900000",
    ],
    "only N of M updates had a usable reward signal: check the reward and the task": [
      "only 0 of 4 updates had a usable reward signal: check the reward and the task",
    ],
    "cannot find llama-server": [
      "cannot find llama-server (llama-server), which grpo runs for its rollouts: install llama.cpp, or set GGUF_TRAINER_LLAMA_SERVER to the binary's path",
    ],
    "reward <spec> returned X for row ...; a reward must be a finite number": [
      'reward ./reward.ts returned NaN for row {"prompt":"2+2?","answer":"4"}; a reward must be a finite number',
      'reward last-number: row has no usable answer field: {"prompt":"2+2?"}',
    ],
  };
  const notice = (r: FailureRow) => r.fix.startsWith("not an error");
  const key = (r: FailureRow) => failurePatterns(r)[0]?.source ?? "";
  const firstSpan = (r: FailureRow) => /`([^`]* [^`]*)`/.exec(r.message)?.[1] ?? "";
  // Rows are named by their agents.md line, never by their text: CI greps the
  // whole test log for the WebGPU load error, and that row's message is it.
  const manualLines = manual.split("\n");
  const at = (r: FailureRow) =>
    `agents.md:${manualLines.indexOf(tableLines[rows.indexOf(r) + 2]) + 1}`;
  for (const r of rows) {
    const symptom = SYMPTOMS.some((s) => r.message.startsWith(s));
    if (symptom) {
      check(`symptom row ${at(r)} has no message to match`, key(r) === "");
      continue;
    }
    const lines = FIXTURES[firstSpan(r)];
    if (!lines) {
      check(`row ${at(r)} has a fixture`, false);
      continue;
    }
    lines.forEach((line, i) => {
      const hit = matchFailure(rows, [`error: ${line}`]);
      check(
        notice(r)
          ? `notice row ${at(r)} matches its line but is never a failure`
          : `row ${at(r)}, fixture ${i + 1}: the line shows this row's fix`,
        notice(r) ? failurePatterns(r).some((p) => p.test(line)) && hit === null : hit === r,
        hit ? `matched ${at(hit)}` : "no match",
      );
    });
  }
  const orphans = Object.keys(FIXTURES).filter((k) => !rows.some((r) => firstSpan(r) === k));
  check(
    "every fixture belongs to a row still in the table",
    orphans.length === 0,
    orphans.map((k) => `${k.slice(0, 24)}...`).join(" | "),
  );

  const runRecord = { mode: "pretrain" as const, step: 2500, steps: 5000, lr: 0.01, auxLr: 0.003 };
  const record = {
    ...runRecord,
    batch: 8,
    seqLen: 512,
    loraRank: 0,
    data: "c.tokens",
    dataBytes: 4,
    tokenizer: "a".repeat(64),
    holdout: 0,
  };
  const verdict = (o: Partial<Parameters<typeof decideRunVerdict>[0]>) => {
    const v = decideRunVerdict({
      file: "out/m.gguf",
      mode: "pretrain",
      record,
      startStepGiven: true,
      startStep: 2500,
      steps: 5000,
      lr: 0.01,
      auxLr: 0.003,
      ...o,
    });
    return v.kind === "refuse" ? v.message : "";
  };
  const rowFor = (message: string) => matchFailure(rows, [`error: ${message}`])?.message ?? "";
  check(
    "the run-record refusals the CLI really prints match their rows",
    rowFor(verdict({ steps: 6000 })).includes("schedule mismatch") &&
      rowFor(verdict({ startStepGiven: false, startStep: 0 })).includes("unfinished run") &&
      rowFor(verdict({ mode: "finetune" })).includes("mode mismatch") &&
      rowFor(verdict({ record: { ...record, step: 4999 }, startStep: 4999 })).includes("holds all"),
    [verdict({ steps: 6000 }), verdict({ mode: "finetune" })].join(" | "),
  );

  const { mkdtempSync, writeFileSync, rmSync } = await import("node:fs");
  const { tmpdir } = await import("node:os");
  const dir = mkdtempSync(`${tmpdir()}/app-shared-failures-`);
  writeFileSync(`${dir}/a.tokens`, "abcd");
  const real = Bun.spawnSync(
    [
      process.execPath,
      "--no-install",
      `${repo}cli.ts`,
      "pretrain",
      "--data",
      `${dir}/a.tokens`,
      "--out",
      `${dir}/m.gguf`,
      "--steps",
      "1",
    ],
    { stdout: "pipe", stderr: "pipe" },
  );
  rmSync(dir, { recursive: true, force: true });
  const realLines = `${real.stdout}${real.stderr}`.split("\n");
  check(
    "a real failed pretrain's output shows the no-sibling-tokenizer row",
    real.exitCode === 1 &&
      matchFailure(rows, realLines)?.message.includes("no sibling tokenizer") === true,
    `exit ${real.exitCode}: ${realLines.filter((l) => l.startsWith("error:")).join(" ")}`,
  );

  check(
    "a runtime failure, which cli.ts prints as `error: <command> failed: ...`, matches its row",
    matchFailure(rows, [
      "error: pretrain failed: GPU storage buffer of 4096.5 MiB exceeds this device's limit of 2048 MiB",
    ])?.message.includes("GPU storage buffer") === true,
  );
  check(
    "an unmatched failure shows nothing",
    matchFailure(rows, ["error: something nobody wrote down"]) === null,
  );
  check(
    "only error lines count, and the last error wins",
    matchFailure(rows, [
          "error: mask supervises nothing",
          "mask supervises nothing",
          "error: parity probe failed",
        ])?.message ===
        rows.find((r) => r.message.includes("parity probe failed"))?.message &&
      matchFailure(rows, ["mask supervises nothing"]) === null,
  );
  check(
    "the fix shown is the manual's own cell",
    rows.some((r) =>
      r.fix === "rebuild both together" && r.message.includes("mask <path> has N tokens")
    ),
  );
}

console.log(
  failures === 0 ? "\n=== app shared checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} app shared failures`);
