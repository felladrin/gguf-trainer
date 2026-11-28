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
  type JobState,
  jobsToStart,
  newJob,
  reduceJob,
  stepsAtRisk,
} from "../app/src/shared/jobs.ts";
import type { CliCommand, CliFlag } from "../app/src/shared/schema.ts";
import { groupCommands, parseSchema } from "../app/src/shared/schema.ts";
import { formatCkptLine, formatStepLine } from "../src/train/progress.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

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

console.log(
  failures === 0 ? "\n=== app shared checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} app shared failures`);
