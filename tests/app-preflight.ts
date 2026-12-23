// The guide's dry run before a Train or Fine-tune step (#217): which machine report
// and which finished runs the app passes, the argv it runs, and what the step shows.
// The end-to-end part runs the real CLI with a report, so it opens no GPU adapter.
//
// Run:  bun --no-install tests/app-preflight.ts
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, isAbsolute, join, posix, resolve, win32 } from "node:path";
import { fileURLToPath } from "node:url";
import { preflightArgs, rateManifests, reportFile } from "../app/src/bun/preflight.ts";
import { type JobState, newJob } from "../app/src/shared/jobs.ts";
import { REPORT_ARGV } from "../app/src/shared/machine-report.ts";
import { parsePreflight, preflightView } from "../app/src/shared/preflight.ts";
import { parseSchema } from "../app/src/shared/schema.ts";
import { schema } from "../src/cli/args.ts";
import { COMMANDS } from "../src/cli/registry.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const job = (id: string, command: string, argv: string[], over: Partial<JobState>): JobState => ({
  ...newJob({ id, command, argv, gpu: true, cwd: `/runs/${id}`, paths: [], queuedAt: 0 }),
  ...over,
});
const out = (
  value: string,
) => [{ flag: "out", kind: "file-out" as const, value, fromDefault: false }];
const opsWith = (exists: (p: string) => boolean) => ({
  isAbsolute,
  join,
  dirname,
  basename,
  exists,
});

console.log("the machine report the dry run gets");
{
  const report = (id: string, status: JobState["status"], queuedAt: number) =>
    job(id, "bench", [...REPORT_ARGV], { status, queuedAt });
  const runs = [
    report("r1", "succeeded", 1),
    report("r2", "succeeded", 3),
    report("r3", "failed", 5),
    report("r4", "running", 6),
    job("k", "bench", ["--suite", "kernels", "--json"], { status: "succeeded", queuedAt: 9 }),
  ];
  // The app joins with the OS's separators, so check both, whatever this OS is.
  for (const [os, path] of [["posix", posix], ["win32", win32]] as const) {
    const ops = (exists: (p: string) => boolean) => ({ ...path, exists });
    const r2 = path.join("/runs", "r2", "log.out");
    const all = ops(() => true);
    check(
      `${os}: the newest succeeded report, not a newer failed or running one or another suite`,
      reportFile(runs, "/runs", all) === r2,
      String(reportFile(runs, "/runs", all)),
    );
    check(
      `${os}: no report when its output file is gone`,
      reportFile(runs, "/runs", ops((p) => p !== r2)) === null,
    );
    check(
      `${os}: no report before one succeeded`,
      reportFile(runs.slice(2), "/runs", all) === null,
    );
  }
}

console.log("the finished runs the dry run gets as --rate-from");
{
  const on = (status: JobState["status"]) => ({ status });
  const runs = [
    job("p1", "pretrain", [], { ...on("succeeded"), paths: out("/w/a.gguf") }),
    job("p2", "finetune", [], { ...on("failed"), paths: out("/w/b.gguf") }),
    job("p3", "pretrain", [], { ...on("cancelled"), paths: out("/w/a.gguf") }),
    job("p4", "pretrain", [], { ...on("running"), paths: out("/w/c.gguf") }),
    job("p5", "pretrain", [], { ...on("queued"), paths: out("/w/d.gguf") }),
    job("p6", "eval-loss", [], { ...on("succeeded"), paths: out("/w/e.gguf") }),
    job("p7", "pretrain", [], { ...on("succeeded"), paths: out("/w/x,y.gguf") }),
    job("p8", "pretrain", [], { ...on("succeeded"), paths: out("/w/gone.gguf") }),
    job("p9", "pretrain", [], { ...on("succeeded") }),
  ];
  const got = rateManifests(runs, opsWith((p) => p !== "/w/gone.gguf.run.json"));
  check(
    "ended pretrain and finetune runs, once each; not running, queued, other commands, a comma or a missing manifest",
    JSON.stringify(got) === JSON.stringify(["/w/a.gguf.run.json", "/w/b.gguf.run.json"]),
    JSON.stringify(got),
  );
}

const cli = parseSchema(JSON.parse(JSON.stringify(schema(COMMANDS, "bun cli.ts"))));
const pretrain = cli.commands.find((c) => c.name === "pretrain")!;
const ws = mkdtempSync(join(tmpdir(), "app-preflight-"));
copyFileSync(join(root, "readme.md"), join(ws, "c.txt"));
const ops = opsWith(existsSync);
const tiny = [
  "--data",
  "c.txt",
  "--holdout",
  "1",
  "--out",
  "proj/models/proj.gguf",
  "--hidden",
  "64",
  "--layers",
  "1",
  "--head-dim",
  "32",
  "--seq-len",
  "32",
  "--batch",
  "2",
  "--steps",
  "10",
];
const where = (report: string | null, manifests: string[]) => ({
  workspace: ws,
  cwd: ws,
  report,
  manifests,
});
const outOf = (args: string[]) => args[args.indexOf("--out") + 1];
const setFlag = (argv: string[], name: string, value: string) =>
  argv.map((t, i) => (argv[i - 1] === `--${name}` ? value : t));

console.log("the dry run's argv");
{
  const args = preflightArgs(
    pretrain,
    tiny,
    where("/r/log.out", ["/w/a.run.json", "/w/b.run.json"]),
    ops,
  );
  check("the command first", args[0] === "pretrain");
  check(
    "the data resolved in the workspace",
    args[args.indexOf("--data") + 1] === join(ws, "c.txt"),
  );
  check(
    "an --out folder the run makes later becomes its nearest existing parent",
    outOf(args) === join(ws, "proj.gguf"),
    outOf(args),
  );
  check(
    "the dry run, the report and the runs last",
    JSON.stringify(args.slice(-6)) ===
      JSON.stringify([
        "--dry-run",
        "--json",
        "--bench-report",
        "/r/log.out",
        "--rate-from",
        "/w/a.run.json,/w/b.run.json",
      ]),
    JSON.stringify(args.slice(-6)),
  );
  const bare = preflightArgs(pretrain, tiny, where(null, []), ops);
  check(
    "no report and no runs add neither flag",
    bare.at(-1) === "--json" && bare.at(-2) === "--dry-run",
  );
  mkdirSync(join(ws, "proj"));
  check(
    "the nearest parent that exists",
    outOf(preflightArgs(pretrain, tiny, where(null, []), ops)) === join(ws, "proj", "proj.gguf"),
  );
  mkdirSync(join(ws, "proj", "models"));
  check(
    "an --out folder that exists stays",
    outOf(preflightArgs(pretrain, tiny, where(null, []), ops)) ===
      join(ws, "proj/models/proj.gguf"),
  );
}

console.log("reading the dry run's output");
{
  const line = JSON.stringify({
    type: "preflight",
    ok: false,
    checks: [{ name: "data", status: "PASS", detail: "d" }],
  });
  const r = parsePreflight({ code: 1, stdout: `Run: something\n{not json\n${line}\n`, stderr: "" });
  check("the preflight line among others", "checks" in r && r.checks.length === 1 && !r.ok);
  const usage = parsePreflight({
    code: 1,
    stdout: "",
    stderr: "warning: x\nerror: unknown flag --nope\n",
  });
  check(
    "a usage error says what it is",
    "error" in usage && usage.error === "error: unknown flag --nope",
    JSON.stringify(usage),
  );
  const none = parsePreflight({ code: 3, stdout: "", stderr: "" });
  check("no output says so", "error" in none && none.error.includes("exit 3"));
}

console.log("what the step shows");
{
  const v = preflightView({
    ok: false,
    checks: [
      { name: "data", status: "PASS", detail: "100 tokens" },
      { name: "adapter", status: "INFO", detail: "from the report" },
      { name: "memory", status: "WARN", detail: "tight" },
      { name: "buffers", status: "FAIL", detail: "too big", fix: "lower --seq-len" },
      { name: "plan", status: "INFO", detail: "1000 tokens; no ETA: x" },
    ],
  });
  check("a FAIL blocks Run", v.blocked);
  check(
    "a FAIL shows its fix",
    v.fails.length === 1 && v.fails[0].includes("Fix: lower --seq-len"),
  );
  check("a WARN is a note", v.warns.length === 1 && v.warns[0] === "memory: tight");
  check("PASS and INFO are listed", v.passes.length === 2 && v.passes[0].startsWith("✓ data"));
  check(
    "the plan line is apart",
    v.plan === "1000 tokens; no ETA: x" && !v.passes.some((p) => p.includes("plan")),
  );
  const warn = preflightView({
    ok: true,
    checks: [{ name: "memory", status: "WARN", detail: "tight" }],
  });
  check("a WARN alone leaves Run on", !warn.blocked && warn.warns.length === 1);
  const err = preflightView({ error: "error: bad" });
  check("no checks leave Run on and say why", !err.blocked && err.error === "error: bad");
}

console.log("end to end: the real CLI with a machine report, no GPU adapter");
{
  const report = join(ws, "report.json");
  writeFileSync(
    report,
    JSON.stringify({
      device: "test adapter",
      adapter: { description: "test adapter", vendor: "test", architecture: "test" },
      limits: { maxStorageBufferBindingSize: 2 ** 30, maxBufferSize: 2 ** 30 },
      memoryBytes: 16 * 2 ** 30,
      rows: [],
    }),
  );
  const fresh = mkdtempSync(join(tmpdir(), "app-preflight-run-"));
  copyFileSync(join(ws, "c.txt"), join(fresh, "c.txt"));
  const run = (args: string[]) => {
    const p = Bun.spawnSync([process.execPath, "--no-install", join(root, "cli.ts"), ...args], {
      cwd: fresh,
      stdout: "pipe",
      stderr: "pipe",
    });
    return parsePreflight({
      code: p.exitCode,
      stdout: p.stdout.toString(),
      stderr: p.stderr.toString(),
    });
  };
  const at = { ...where(report, []), workspace: fresh, cwd: fresh };
  const r = run(preflightArgs(pretrain, tiny, at, ops));
  const checks = "checks" in r ? r.checks : [];
  const by = (n: string) => checks.find((c) => c.name === n);
  check("it prints its checks", checks.length > 0, JSON.stringify(r).slice(0, 300));
  check(
    "the limits come from the report",
    by("adapter")?.detail.includes("from the bench report") === true,
  );
  check(
    "the disk check passes on the folder the run will write into",
    by("disk")?.status === "PASS",
    by("disk")?.detail,
  );
  check(
    "the plan line is there",
    by("plan")?.detail.includes("no ETA") === true,
    by("plan")?.detail,
  );
  check("Run stays on", !preflightView(r).blocked);
  check("nothing is made in the project folder", !existsSync(join(fresh, "proj")));
  check(
    "the dry run is not recorded as a run",
    !readdirSync(fresh).some((f) => f.endsWith(".run.json")),
    readdirSync(fresh).join(","),
  );

  // Without the --out rewrite, the guide's own argv fails on its folder.
  const asIs = run(["pretrain", ...tiny, "--dry-run", "--json", "--bench-report", report]);
  const disk = "checks" in asIs ? asIs.checks.find((c) => c.name === "disk") : undefined;
  check("the guide's folder as is fails the disk check", disk?.status === "FAIL", disk?.detail);

  const big = run(preflightArgs(pretrain, setFlag(tiny, "seq-len", "4194304"), at, ops));
  const view = preflightView(big);
  check(
    "a shape that cannot run blocks Run and says how to fix it",
    view.blocked && view.fails[0]?.includes("Fix:"),
    view.fails.join(" | "),
  );
}

if (failures > 0) {
  console.log(`\n${failures} check(s) failed`);
  process.exit(1);
}
console.log("\n=== app preflight checks passed ===");
