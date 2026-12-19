// The flag parser's refusals: flag forms that used to be accepted with a
// value nobody asked for. Pure logic, no GPU.
//
// `parse` is checked directly against a fixture command, and the same rows
// are checked through `bun cli.ts` so the exit code and the `error:` line a
// user actually sees are covered too. The fixture mirrors `pretrain`'s
// `--recompute` / `--steps` / `--out` / `--vocab` shapes.
//
// Run:  bun tests/cli-args.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { type Command, parse, UsageError, Values } from "../src/cli/args.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const cmd: Command = {
  name: "fixture",
  summary: "parser fixture",
  group: "check the install",
  gpu: false,
  flags: [
    { name: "recompute", type: "boolean", describe: "recompute activations", default: false },
    { name: "steps", type: "number", describe: "optimizer steps" },
    { name: "out", type: "string", describe: "output path", alias: "o" },
    { name: "vocab", type: "number", describe: "vocab size", default: 32768 },
    { name: "lr", type: "number", describe: "learning rate" },
    { name: "name", type: "string", describe: "display name" },
  ],
  run: () => {},
};

function expectUsageError(argv: string[], want: string): boolean {
  try {
    parse(cmd, argv);
  } catch (e) {
    return e instanceof UsageError && e.message.includes(want);
  }
  return false;
}

function expectUndeclared(fn: () => unknown, name: string): boolean {
  try {
    fn();
  } catch (e) {
    // A typo in a command is a bug, not a bad input: a plain Error, and never
    // the UsageError that would read as a usage complaint about the user.
    return e instanceof Error && !(e instanceof UsageError) && e.message.includes(`--${name}`);
  }
  return false;
}

// --- Booleans: only true/false (and 1/0) are values -------------------------
check("--recompute=0 is false", parse(cmd, ["--recompute=0"]).bool("recompute") === false);
check("--recompute=1 is true", parse(cmd, ["--recompute=1"]).bool("recompute") === true);
check("--recompute=true is true", parse(cmd, ["--recompute=true"]).bool("recompute") === true);
check(
  "--recompute=false is false",
  parse(cmd, ["--recompute=false"]).bool("recompute") === false,
);
check("--recompute is true", parse(cmd, ["--recompute"]).bool("recompute") === true);
check("--no-recompute is false", parse(cmd, ["--no-recompute"]).bool("recompute") === false);
check(
  "--recompute=no is refused, naming --recompute",
  expectUsageError(["--recompute=no"], '--recompute expects true or false, got "no"'),
);
check(
  "--recompute=2 is refused",
  expectUsageError(["--recompute=2"], '--recompute expects true or false, got "2"'),
);
check(
  "--recompute= is refused, not read as true",
  expectUsageError(["--recompute="], '--recompute expects true or false, got ""'),
);
check("the recompute default is false", parse(cmd, []).bool("recompute") === false);

// --- Empty inline values ----------------------------------------------------
check(
  "--steps= is refused, not read as 0",
  expectUsageError(["--steps="], "--steps needs a value"),
);
check("--out= is refused", expectUsageError(["--out="], "--out needs a value"));
check("--steps at the end is refused", expectUsageError(["--steps"], "--steps needs a value"));

// --- A value flag does not swallow the next flag ----------------------------
check(
  "--out --vocab is refused, naming --out",
  expectUsageError(["--out", "--vocab"], "--out needs a value, got the flag --vocab"),
);
check(
  "--out --vocab 300 names --out, not the stray 300",
  (() => {
    try {
      parse(cmd, ["--out", "--vocab", "300"]);
      return false;
    } catch (e) {
      return e instanceof UsageError && e.message.includes("--out") &&
        !e.message.includes('unexpected argument "300"');
    }
  })(),
);
check(
  "--steps --vocab names --steps",
  expectUsageError(["--steps", "--vocab"], "--steps needs a value, got the flag --vocab"),
);
check(
  "--out=--weird-name still sets a flag-like value inline",
  parse(cmd, ["--out=--weird-name"]).str("out") === "--weird-name",
);
check(
  "--steps -5 is a negative number value, not a flag",
  parse(cmd, ["--steps", "-5"]).num("steps") === -5,
);
// Only a `--` token or a declared single-letter alias is the next flag: any
// other value may start with a dash (a chat prompt that opens a list or an
// arrow, a negative number).
check(
  '--name "- a list" is a value',
  parse(cmd, ["--name", "- a list"]).str("name") === "- a list",
);
check(
  '--name "-> arrow" is a value',
  parse(cmd, ["--name", "-> arrow"]).str("name") === "-> arrow",
);
check(
  "--name -x is a value: x is no alias",
  parse(cmd, ["--name", "-x"]).str("name") === "-x",
);
check(
  "--name -o names --name: -o is --out's alias",
  expectUsageError(["--name", "-o"], "--name needs a value, got the flag -o"),
);
check(
  "--name --steps names --name",
  expectUsageError(["--name", "--steps"], "--name needs a value, got the flag --steps"),
);
check(
  "--lr -.5 is a negative number value, not a flag",
  parse(cmd, ["--lr", "-.5"]).num("lr") === -0.5,
);
// A value on the negated form is a double negative: refuse it rather than
// guess whether --no-recompute=false means on or off.
check(
  "--no-recompute=false names the flag",
  expectUsageError(["--no-recompute=false"], "--no-recompute takes no value"),
);
check(
  "--no-recompute=true names the flag",
  expectUsageError(["--no-recompute=true"], "--no-recompute takes no value"),
);
check(
  "--steps=abc still names --steps",
  expectUsageError(["--steps=abc"], '--steps expects a number, got "abc"'),
);
check(
  "the alias still takes a value",
  parse(cmd, ["-o", "out.gguf"]).str("out") === "out.gguf",
);

// --- Defaults and explicitness ----------------------------------------------
const dflt = parse(cmd, []);
check("the vocab default is filled in", dflt.num("vocab") === 32768);
check("a defaulted flag is present but not given", dflt.has("vocab") && !dflt.given("vocab"));
check("an absent optional string is undefined", dflt.opt("name") === undefined);
check(
  "a passed flag is given",
  parse(cmd, ["--steps", "10"]).given("steps") && parse(cmd, ["--steps", "10"]).num("steps") === 10,
);

// --- Values refuses names the command did not declare -----------------------
const v = parse(cmd, ["--recompute"]);
check("bool() refuses an undeclared name", expectUndeclared(() => v.bool("recomput"), "recomput"));
check("has() refuses an undeclared name", expectUndeclared(() => v.has("recomput"), "recomput"));
check(
  "given() refuses an undeclared name",
  expectUndeclared(() => v.given("recomput"), "recomput"),
);
check("opt() refuses an undeclared name", expectUndeclared(() => v.opt("recomput"), "recomput"));
check("str() refuses an undeclared name", expectUndeclared(() => v.str("recomput"), "recomput"));
check("num() refuses an undeclared name", expectUndeclared(() => v.num("recomput"), "recomput"));
const handBuilt = new Values(
  new Map<string, string | number | boolean>([["recompute", true]]),
  new Set(["recompute"]),
  ["recompute"],
);
check(
  "a hand-built Values with a declared set reads what it declares",
  handBuilt.bool("recompute") === true,
);
check(
  "a hand-built Values with a declared set refuses the rest",
  expectUndeclared(() => handBuilt.bool("steps"), "steps"),
);

// --- The same rows through `bun cli.ts`: exit 1, `error:` naming the flag --
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
function cli(...args: string[]) {
  const r = Bun.spawnSync([process.execPath, "--no-install", path.join(root, "cli.ts"), ...args]);
  return { code: r.exitCode, err: r.stderr.toString() };
}
const cliCases: [string[], string][] = [
  [["pretrain", "--recompute=no"], '--recompute expects true or false, got "no"'],
  [["pretrain", "--steps="], "--steps needs a value"],
  [["tokenize", "--out", "--vocab"], "--out needs a value, got the flag --vocab"],
  [["tokenize", "--out", "--vocab", "300"], "--out needs a value, got the flag --vocab"],
  [["tokenize", "--text="], "--text needs a value"],
];
for (const [args, want] of cliCases) {
  const r = cli(...args);
  check(
    `bun cli.ts ${args.join(" ")} exits 1 naming the flag`,
    r.code === 1 && r.err.includes(`error: ${want}`),
    `code=${r.code} err=${r.err.trim()}`,
  );
}
// `--recompute=0` is accepted by the parser, so the run moves on to the
// first missing required flag instead of complaining about the boolean.
{
  const r = cli("pretrain", "--recompute=0");
  check(
    "bun cli.ts pretrain --recompute=0 is accepted by the parser",
    r.code === 1 && r.err.includes("--data is required") && !r.err.includes("recompute"),
    `code=${r.code} err=${r.err.trim()}`,
  );
}

// `pretrain` and `finetune` share one run function, and each declares flags the
// other does not (`--mask` is finetune's, `--inject` is pretrain's). A read of
// the other mode's flag now throws, so run `finetune` on a real checkpoint far
// enough to pass every flag read: it must stop on the missing corpus files (or
// on the missing GPU, on a machine with none), never on an undeclared name.
{
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-cli-args-"));
  try {
    const tok = new BPETokenizer();
    tok.train("the quick brown fox jumps over the lazy dog. ".repeat(50), 300);
    const cfg = gemma3.tinyConfig(tok.vocabSize);
    const base = path.join(dir, "base.gguf");
    fs.writeFileSync(
      base,
      gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32" })
        .build(),
    );
    const at = (name: string) => path.join(dir, name);
    const r = cli(
      "finetune",
      "--resume",
      base,
      "--data",
      at("chat.tokens"),
      "--mask",
      at("chat.mask"),
      "--template",
      at("chat.template.txt"),
      "--out",
      at("out.gguf"),
      "--steps",
      "10",
    );
    check(
      "bun cli.ts finetune reads only flags finetune declares",
      !r.err.includes("no declared flag") &&
        (r.err.includes("no sibling tokenizer") || r.err.includes("no GPU adapter found")),
      `code=${r.code} err=${r.err.trim().split("\n").at(-1)}`,
    );
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

// The other direction: `pretrain` must get past the reads of finetune's
// --mask and --template. Those reads come before the GPU is asked for, so the
// run stops on the missing corpus with a GPU, and on the missing GPU without one.
{
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-cli-args-"));
  try {
    const r = cli(
      "pretrain",
      "--data",
      path.join(dir, "corpus.tokens"),
      "--out",
      path.join(dir, "out.gguf"),
      "--steps",
      "10",
    );
    check(
      "bun cli.ts pretrain reads only flags pretrain declares",
      !r.err.includes("no declared flag") &&
        (r.err.includes("no sibling tokenizer") || r.err.includes("no GPU adapter found")),
      `code=${r.code} err=${r.err.trim().split("\n").at(-1)}`,
    );
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
}

console.log(failures === 0 ? "cli-args: all checks passed" : `\n=== ${failures} FAILURES ===`);
if (failures > 0) throw new Error(`${failures} cli-args failures`);
