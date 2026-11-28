// Import rules that agents.md states in prose, enforced.
//
// 1. The engine stays dependency-free: no file under src/model, src/arch,
//    src/train, src/gguf, src/tokenizer, src/export or src/backend imports an
//    npm package (node: built-ins are fine), and `webgpu` is imported only by
//    src/cli/gpu.ts, which loads it lazily.
// 2. The root type-check covers every app module that does not reach
//    Electrobun, and none that does: CI installs no app dependencies, so an
//    Electrobun import in the root check would fail there and nowhere else.
// 3. Every npm package the CLI imports is one the desktop app's staging script
//    puts in the bundle, which it derives from package.json `dependencies`: a
//    package used at runtime but declared elsewhere would be missing there.
//
// Each rule first runs on a small crafted tree that breaks it, so a scanner
// that matches nothing cannot pass.
//
// Run:  bun tests/import-rules.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { runtimePackages } from "../app/scripts/stage-engine.ts";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const ENGINE_DIRS = [
  "src/model",
  "src/arch",
  "src/train",
  "src/gguf",
  "src/tokenizer",
  "src/export",
  "src/backend",
];
const WEBGPU_HOME = "src/cli/gpu.ts";

/** Every module specifier a file imports: static, side-effect, re-export and dynamic. */
function specifiers(file: string): string[] {
  // Comments can quote an import ("imports "webgpu"") without making one.
  const text = fs.readFileSync(file, "utf8").replace(/\/\*[\s\S]*?\*\//g, "").replace(
    /\/\/.*$/gm,
    "",
  );
  const re =
    /\b(?:import|export)\b[^"'`;]*?\bfrom\s*["']([^"']+)["']|\bimport\s*["']([^"']+)["']|\bimport\s*\(\s*["']([^"']+)["']\s*\)/g;
  return [...text.matchAll(re)].map((m) => m[1] ?? m[2] ?? m[3]);
}

/**
 * `f` relative to `base`, with forward slashes whatever the OS: every rule
 * here compares against names written with "/" (WEBGPU_HOME, tsconfig's
 * include), and Windows gives backslashes. `p` is a parameter so the win32
 * form can be checked on any OS.
 */
const rel = (base: string, f: string, p: typeof path.posix = path) =>
  p.relative(base, f).split(p.sep).join("/");

const isPackage = (s: string) => !s.startsWith(".") && !s.startsWith("/") && !s.startsWith("node:");

function tsFiles(dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  return fs.readdirSync(dir, { recursive: true }).map(String)
    .filter((f) => f.endsWith(".ts") && !f.endsWith(".d.ts"))
    .map((f) => path.join(dir, f));
}

/** Rule 1, over a tree rooted at `base`. Returns one line per violation. */
function engineViolations(base: string): string[] {
  const out: string[] = [];
  for (const dir of ENGINE_DIRS) {
    for (const f of tsFiles(path.join(base, dir))) {
      for (const s of specifiers(f).filter(isPackage)) {
        out.push(`${rel(base, f)} imports "${s}"`);
      }
    }
  }
  for (const f of [...tsFiles(path.join(base, "src")), path.join(base, "cli.ts")]) {
    if (!fs.existsSync(f) || rel(base, f) === WEBGPU_HOME) continue;
    for (const s of specifiers(f)) {
      if (s === "webgpu" || s.startsWith("webgpu/")) {
        out.push(`${rel(base, f)} imports "${s}" (only ${WEBGPU_HOME} may)`);
      }
    }
  }
  return out;
}

/** The app modules (under app/src and app/scripts) that reach "electrobun*", directly or through a relative import. */
function reachesElectrobun(base: string): Map<string, boolean> {
  const files = [
    ...tsFiles(path.join(base, "app/src")),
    ...tsFiles(path.join(base, "app/scripts")),
  ];
  const memo = new Map<string, boolean>();
  const visit = (f: string, seen: Set<string>): boolean => {
    if (memo.has(f)) return memo.get(f)!;
    if (seen.has(f)) return false;
    seen.add(f);
    let hit = false;
    for (const s of specifiers(f)) {
      if (s === "electrobun" || s.startsWith("electrobun/")) hit = true;
      else if (s.startsWith(".")) {
        const target = path.resolve(path.dirname(f), s);
        if (
          target.startsWith(path.join(base, "app")) && fs.existsSync(target) && visit(target, seen)
        ) hit = true;
      }
    }
    memo.set(f, hit);
    return hit;
  };
  return new Map(files.map((f) => [rel(base, f), visit(f, new Set())]));
}

/** Rule 2, over a tree rooted at `base`. */
function typeCheckViolations(base: string): string[] {
  const include: string[] =
    JSON.parse(fs.readFileSync(path.join(base, "tsconfig.json"), "utf8")).include;
  const covered = (f: string) =>
    include.some((i) => f === i || f.startsWith(i.replace(/\/?$/, "/")));
  const out: string[] = [];
  for (const [f, electrobun] of reachesElectrobun(base)) {
    if (electrobun && covered(f)) {
      out.push(`${f} reaches electrobun but the root tsconfig includes it`);
    }
    if (!electrobun && !covered(f)) {
      out.push(`${f} is free of electrobun but the root tsconfig misses it`);
    }
  }
  return out;
}

function check(what: string, ok: boolean, detail: string[] = []): void {
  if (!ok) throw new Error(`${what}:\n  ${detail.join("\n  ")}`);
  console.log(`  ok  ${what}`);
}

// The Windows CI run reported src/cli/gpu.ts as importing webgpu against itself,
// because its relative path came back as src\cli\gpu.ts.
check(
  "a Windows relative path compares with forward slashes",
  rel("C:\\repo", "C:\\repo\\src\\cli\\gpu.ts", path.win32) === WEBGPU_HOME,
  [rel("C:\\repo", "C:\\repo\\src\\cli\\gpu.ts", path.win32)],
);

const fixture = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-imports-"));
try {
  const put = (rel: string, text: string) => {
    fs.mkdirSync(path.dirname(path.join(fixture, rel)), { recursive: true });
    fs.writeFileSync(path.join(fixture, rel), text);
  };
  put("src/model/a.ts", 'import pad from "left-pad";\nimport { x } from "./b.ts";\n');
  put(
    "src/backend/b.ts",
    'export const x = await import("node:fs");\n// import "fake-in-a-comment";\n',
  );
  put("src/commands/c.ts", 'import { create } from "webgpu";\n');
  put("src/cli/gpu.ts", 'const w = await import("webgpu");\n');
  put("cli.ts", "");
  put("app/src/shared/pure.ts", "export const a = 1;\n");
  put("app/src/shared/rpc.ts", 'import type { RPCSchema } from "electrobun/view";\n');
  put("app/src/bun/runner.ts", 'import type { X } from "../shared/rpc.ts";\n');
  put("tsconfig.json", JSON.stringify({ include: ["src", "app/src/bun/runner.ts"] }));
  console.log("the scanners catch a crafted tree that breaks both rules");
  const e = engineViolations(fixture);
  check(
    "an npm import in the engine and webgpu outside gpu.ts are caught, and nothing else",
    e.length === 2 && e.some((v) => v.includes("left-pad")) &&
      e.some((v) => v.includes("src/commands/c.ts")),
    e,
  );
  const t = typeCheckViolations(fixture);
  check(
    "a missed pure module and an included electrobun one (through rpc.ts) are caught",
    t.length === 2 && t.some((v) => v.startsWith("app/src/shared/pure.ts")) &&
      t.some((v) => v.startsWith("app/src/bun/runner.ts")),
    t,
  );

  console.log("this repository");
  const engine = engineViolations(root);
  check(
    "no engine module imports an npm package; only src/cli/gpu.ts imports webgpu",
    engine.length === 0,
    engine,
  );
  const typed = typeCheckViolations(root);
  check(
    "the root type-check covers exactly the app modules free of electrobun",
    typed.length === 0,
    typed,
  );
  const staged = runtimePackages(root);
  const used = new Set<string>();
  for (const f of [...tsFiles(path.join(root, "src")), path.join(root, "cli.ts")]) {
    for (const s of specifiers(f).filter(isPackage)) {
      used.add(s.startsWith("@") ? s.split("/").slice(0, 2).join("/") : s.split("/")[0]);
    }
  }
  const missing = [...used].filter((p) => !staged.includes(p));
  check(
    `every package the CLI imports is staged into the app (${[...used].sort().join(", ")})`,
    used.size > 0 && missing.length === 0,
    missing.map((p) => `${p} is imported but not a runtime dependency`),
  );
  console.log("=== import rule checks passed ===");
} finally {
  fs.rmSync(fixture, { recursive: true, force: true });
}
