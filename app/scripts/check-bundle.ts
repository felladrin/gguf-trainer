// Run what the packaged app runs for every job, without a window or a GPU: the
// bundled Bun on the bundled engine's cli.ts, for `help --json` and `archs`.
//
//   bun scripts/check-bundle.ts [BUILD_DIR]    default: the one build/stable-* folder
//
// A stable build keeps the app inside a .tar.zst that its launcher unpacks on
// first run. This unpacks the engine and the Bun binary from it with Bun's own
// zstd and tar, so no system tar or zstd is needed on any OS. A build with no
// .tar.zst in it is searched as it is. CI runs this after the build on Linux,
// macOS and Windows.

import { chmodSync, existsSync, mkdtempSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const appDir = resolve(import.meta.dir, "..");

function buildDir(): string {
  const arg = Bun.argv[2];
  if (arg) return resolve(arg);
  const root = join(appDir, "build");
  const found = existsSync(root) ? readdirSync(root).filter((d) => d.startsWith("stable-")) : [];
  if (found.length !== 1) {
    throw new Error(
      `expected one build/stable-* folder, found ${found.length} (${found.join(", ")}): ` +
        `pass the build folder`,
    );
  }
  return join(root, found[0]);
}

/** Every file under `dir`, as paths with forward slashes. */
function walk(dir: string, out: string[] = []): string[] {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else out.push(p.replaceAll("\\", "/"));
  }
  return out;
}

const dir = buildDir();
let files = walk(dir);
/** Where the .tar.zst was unpacked, removed at the end. */
let unpacked: string | null = null;
const packed = files.filter((f) => f.endsWith(".tar.zst"));
if (packed.length > 1) throw new Error(`more than one .tar.zst in ${dir}: ${packed.join(", ")}`);
if (packed.length === 1) {
  const out = unpacked = mkdtempSync(join(tmpdir(), "gguf-trainer-bundle-"));
  const tar = Bun.zstdDecompressSync(await Bun.file(packed[0]).bytes());
  const n = await new Bun.Archive(tar).extract(out, {
    glob: ["**/engine/**", "**/bun", "**/bun.exe"],
  });
  console.log(`unpacked ${n} entries of ${packed[0]} into ${out}`);
  files = walk(out);
}

const cli = files.filter((f) => f.endsWith("/engine/cli.ts"));
const bun = files.filter((f) => /\/bun(\.exe)?$/.test(f) && !f.includes("/engine/"));
if (cli.length !== 1 || bun.length !== 1) {
  throw new Error(
    `expected one engine/cli.ts and one bundled bun, found ${cli.length} and ${bun.length}: ` +
      [...cli, ...bun].join(", "),
  );
}
if (process.platform !== "win32" && !(statSync(bun[0]).mode & 0o100)) chmodSync(bun[0], 0o755);

/** The job runner's own command line: bundled bun, --no-install, the bundled cli.ts. */
async function run(args: string[]) {
  const argv = [bun[0], "--no-install", cli[0], ...args];
  const p = Bun.spawn(argv, { stdout: "pipe", stderr: "pipe", stdin: "ignore" });
  const [stdout, stderr, code] = await Promise.all([
    new Response(p.stdout).text(),
    new Response(p.stderr).text(),
    p.exited,
  ]);
  if (code !== 0) throw new Error(`${argv.join(" ")} exited ${code}: ${stderr.trim()}`);
  return stdout;
}

try {
  await check();
} finally {
  if (unpacked) rmSync(unpacked, { recursive: true, force: true });
}

async function check() {
  const version = (await Bun.$`${bun[0]} --version`.text()).trim();
  const schema = JSON.parse(await run(["help", "--json"])) as { commands?: { name: string }[] };
  const names = (schema.commands ?? []).map((c) => c.name);
  if (!names.includes("pretrain") || !names.includes("demo")) {
    throw new Error(`help --json lists no pretrain or demo: ${names.join(", ")}`);
  }
  const archs = await run(["archs"]);
  if (!/gemma3/.test(archs)) throw new Error(`archs does not list gemma3:\n${archs}`);
  console.log(
    `bundled bun ${version} ran the bundled cli.ts: help --json lists ${names.length} commands, ` +
      `archs lists ${archs.match(/^\s*(gemma3|llama|qwen3)\b/gm)?.length ?? 0} architectures ✓`,
  );
}
