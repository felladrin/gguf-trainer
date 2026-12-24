// The guide's dry run before a Train or Fine-tune step (#217): which machine report
// and which finished runs the app passes, the argv it runs, what the step shows,
// one dry run at a time, and a report the CLI cannot use.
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
import {
  dryRun,
  type DryRunChild,
  latestOnly,
  preflightArgs,
  rateManifests,
  reportFile,
} from "../app/src/bun/preflight.ts";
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

  const eta = preflightView({
    ok: false,
    checks: [
      {
        name: "rate-from",
        status: "FAIL",
        detail: "cannot use /w/a.gguf.run.json: JSON Parse error: Unexpected EOF",
        fix: "pass the <out>.run.json files that training runs write",
      },
      { name: "plan", status: "INFO", detail: "1000 tokens; no ETA: x" },
    ],
  });
  check("a --rate-from file the CLI cannot read leaves Run on", !eta.blocked && !eta.fails.length);
  check(
    "it is a note with the app's fix, not the CLI's",
    eta.warns.length === 1 && eta.warns[0].includes("/w/a.gguf.run.json") &&
      eta.warns[0].includes("The estimate leaves it out") &&
      eta.warns[0].includes("delete or move") && !eta.warns[0].includes("pass the"),
    eta.warns[0],
  );
  const report = preflightView({
    ok: false,
    checks: [{
      name: "bench-report",
      status: "FAIL",
      detail: "cannot use /r/log.out: x",
      fix: "y",
    }],
  });
  check(
    "a report FAIL that reaches the step still blocks, with the app's fix",
    report.blocked && report.fails[0].includes("Measure this machine"),
    report.fails[0],
  );
}

/** A dry run's process that ends only when it is killed or the test ends it. */
class FakeDryRun implements DryRunChild {
  killed = false;
  done = false;
  private out!: ReadableStreamDefaultController<Uint8Array>;
  private err!: ReadableStreamDefaultController<Uint8Array>;
  private exit!: (code: number | null) => void;
  readonly stdout = new ReadableStream<Uint8Array>({ start: (c) => void (this.out = c) });
  readonly stderr = new ReadableStream<Uint8Array>({ start: (c) => void (this.err = c) });
  readonly exited = new Promise<number | null>((r) => void (this.exit = r));
  end(code: number | null, stdout = ""): void {
    if (this.done) return;
    this.done = true;
    if (stdout) this.out.enqueue(new TextEncoder().encode(stdout));
    this.out.close();
    this.err.close();
    this.exit(code);
  }
  kill(): void {
    if (this.done) return;
    this.killed = true;
    this.end(null);
  }
}

console.log("one dry run at a time");
{
  // A broken kill would hang here, not fail: wait 2 s at most.
  const within = <T>(p: Promise<T>) => Promise.race([p, Bun.sleep(2000).then(() => null)]);
  const children: FakeDryRun[] = [];
  const spawnFake = () => {
    const c = new FakeDryRun();
    children.push(c);
    return Promise.resolve(c);
  };
  const hung = await within(latestOnly(spawnFake, 50).request()(["a"]));
  const said = parsePreflight(hung ?? { code: null, stdout: "", stderr: "" });
  check(
    "a dry run that never ends is stopped at the limit",
    children[0].killed && hung?.code === null,
  );
  check(
    "and the step says why",
    "error" in said && said.error.includes("took over 0.05 s"),
    JSON.stringify(said),
  );

  const dry = latestOnly(spawnFake, 60_000);
  const older = dry.request()(["b"]);
  await Bun.sleep(1);
  const newer = dry.request()(["c"]);
  await Bun.sleep(1);
  const [b, c] = children.slice(1);
  check("a newer dry run ends the older one", b.killed && !c.killed);
  check("the older one answers at once", (await within(older))?.code === null);
  c.end(0, '{"type":"preflight","ok":true,"checks":[]}\n');
  const out = await newer;
  check(
    "the newer one's output passes through",
    out.code === 0 && out.stdout.includes("preflight"),
  );

  // No await between them: the first is still starting when the second comes.
  const starting = dry.request()(["d"]);
  const next = dry.request()(["e"]);
  await Bun.sleep(1);
  const [d, e] = children.slice(3);
  check("one still starting when a newer one comes is ended too", d.killed && !e.killed);
  e.end(0);
  await Promise.all([starting, next]);
  check("no dry run is left running", children.length === 5 && children.every((x) => x.done));
}

console.log("a report the CLI cannot use");
{
  const calls: string[][] = [];
  const printed = (checks: object[], code = 0) => ({
    code,
    stdout: `${JSON.stringify({ type: "preflight", ok: code === 0, checks })}\n`,
    stderr: "",
  });
  const fits = [
    { name: "buffers", status: "PASS", detail: "fits" },
    { name: "memory", status: "PASS", detail: "fits" },
  ];
  const cli = (reportOk: boolean) => (args: string[]) => {
    calls.push(args);
    if (!args.includes("--bench-report")) return Promise.resolve(printed(fits));
    return Promise.resolve(
      reportOk
        ? printed([{ name: "adapter", status: "INFO", detail: "from the report" }, ...fits])
        : printed([{
          name: "bench-report",
          status: "FAIL",
          detail: "cannot use /r/log.out: not JSON",
          fix: "pass the JSON that `bench --suite shapes --json` prints",
        }], 1),
    );
  };
  const argsWith = (r: string | null) => ["pretrain", ...(r ? ["--bench-report", r] : [])];
  const r = await dryRun(argsWith, "/r/log.out", cli(false));
  const checks = "checks" in r ? r.checks : [];
  check(
    "it runs again without the report",
    calls.length === 2 && !calls[1].includes("--bench-report"),
    JSON.stringify(calls),
  );
  check(
    "so the buffer and memory checks still run",
    ["buffers", "memory"].every((n) => checks.some((c) => c.name === n)),
  );
  const note = checks.find((c) => c.name === "bench-report");
  check(
    "the report's problem is a note",
    note?.status === "WARN" && note.detail.includes("/r/log.out") &&
      note.detail.includes("opened the GPU adapter"),
    note?.detail,
  );
  const v = preflightView(r);
  check(
    "Run stays on, and the note says what to do in the app",
    !v.blocked && v.warns.some((w) => w.includes("Measure this machine")),
    v.warns.join(" | "),
  );
  calls.length = 0;
  await dryRun(argsWith, "/r/log.out", cli(true));
  check("a report it can use runs once", calls.length === 1);
}

console.log("a request's second run, once a newer request came (#244)");
{
  const children: { args: string[]; child: FakeDryRun }[] = [];
  const spawnFake = (args: string[]) => {
    const child = new FakeDryRun();
    children.push({ args, child });
    return Promise.resolve(child);
  };
  const json = (checks: object[], ok: boolean) =>
    `${JSON.stringify({ type: "preflight", ok, checks })}\n`;
  const argsWith = (r: string | null) => ["pretrain", ...(r ? ["--bench-report", r] : [])];
  const dry = latestOnly(spawnFake, 60_000);
  const x = dryRun(argsWith, "/r/log.out", dry.request());
  await Bun.sleep(1);
  // X's first run ends with the report's FAIL, so X's second run is due, and Y
  // starts before it.
  children[0].child.end(
    1,
    json([{ name: "bench-report", status: "FAIL", detail: "cannot use /r/log.out" }], false),
  );
  const y = dryRun(argsWith, "/r/log.out", dry.request());
  await Bun.sleep(1);
  const ys = children.filter((c) => c !== children[0] && c.args.includes("--bench-report"));
  check(
    "the older request starts no second run",
    children.length === 2 && ys.length === 1,
    JSON.stringify(children.map((c) => c.args)),
  );
  check("the newer request's dry run is not ended", ys.length === 1 && !ys[0].child.killed);
  ys[0]?.child.end(0, json([{ name: "memory", status: "PASS", detail: "fits" }], true));
  const answer = await y;
  check(
    "the newer request answers with its checks",
    "checks" in answer && answer.checks.some((c) => c.name === "memory"),
    JSON.stringify(answer),
  );
  for (const c of children) c.child.end(null);
  await x;

  // What before-quit calls: a dry run is a child process, which outlives the app.
  const quit = latestOnly(spawnFake, 60_000);
  const running = quit.request()(["f"]);
  await Bun.sleep(1);
  const f = children[children.length - 1].child;
  quit.stop();
  check("quitting ends the dry run in progress", f.killed);
  // No await between them: the dry run is still starting when the app quits.
  const starting = quit.request()(["g"]);
  quit.stop();
  await Bun.sleep(1);
  const g = children[children.length - 1].child;
  check("and one still starting", g !== f && g.killed);
  const within = <T>(p: Promise<T>) => Promise.race([p, Bun.sleep(2000).then(() => null)]);
  check(
    "and both answer at once",
    (await within(running))?.code === null && (await within(starting))?.code === null,
  );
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

  // The check names the app relies on, from the real CLI.
  const torn = join(fresh, "torn.gguf.run.json");
  writeFileSync(torn, '{"format": 1, "runs": [');
  const cut = preflightView(run(preflightArgs(pretrain, tiny, { ...at, manifests: [torn] }, ops)));
  check(
    "a manifest cut short by a rewrite leaves Run on and names the file",
    !cut.blocked && cut.warns.some((w) => w.startsWith("rate-from: ") && w.includes(torn)),
    cut.warns.join(" | "),
  );
  const notJson = join(fresh, "not-a-report.json");
  writeFileSync(notJson, "not json");
  const br = run(preflightArgs(pretrain, tiny, { ...at, report: notJson }, ops));
  const brc = "checks" in br ? br.checks.find((c) => c.name === "bench-report") : undefined;
  check(
    "a report it cannot use is the bench-report FAIL the app reruns on",
    brc?.status === "FAIL",
    brc?.detail,
  );
}

if (failures > 0) {
  console.log(`\n${failures} check(s) failed`);
  process.exit(1);
}
console.log("\n=== app preflight checks passed ===");
