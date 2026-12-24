// Run what the packaged app runs for every job, without a window or a GPU: the
// bundled Bun on the bundled engine's cli.ts, for `help --json` and `archs`.
//
//   bun scripts/check-bundle.ts [BUILD_DIR]    default: the one build/stable-* folder
//
// A stable build keeps the app inside a .tar.zst that its launcher unpacks on
// first run. This unpacks the engine and the Bun binary from it with Bun's own
// zstd and tar, so no system tar or zstd is needed on any OS. A build with no
// .tar.zst in it is searched as it is. CI runs this after the build on Linux
// and Windows. On Windows the build folder also holds the installer as a
// .tar.zst; the app's own archive is the one under a Resources folder.

import {
  chmodSync,
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  readlinkSync,
  realpathSync,
  rmSync,
  statSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { parseFailureTable } from "../src/shared/failures.ts";

const appDir = resolve(import.meta.dir, "..");

/** The one build/stable-* folder under `root` (app/build): there is one per system. */
export function stableBuild(root: string): string {
  const found = existsSync(root) ? readdirSync(root).filter((d) => d.startsWith("stable-")) : [];
  if (found.length !== 1) {
    throw new Error(
      `expected one build/stable-* folder, found ${found.length} (${found.join(", ")}): ` +
        `build it with bunx electrobun build --env=stable, or pass its path`,
    );
  }
  return join(root, found[0]);
}

/** The launcher a built app starts from, or null: Contents/MacOS/launcher in a
 * macOS bundle, bin/launcher on Linux, bin/launcher.exe on Windows. */
export function launcherIn(app: string): string | null {
  return ["Contents/MacOS/launcher", "bin/launcher", "bin/launcher.exe"]
    .map((p) => join(app, p))
    .find((p) => existsSync(p)) ?? null;
}

/** The app in a build folder: the one entry with a launcher. A macOS build also
 * holds its .dmg there, and a Windows build its installer. */
export function builtApp(dir: string): string {
  const apps = readdirSync(dir).map((e) => join(dir, e)).filter((p) => launcherIn(p) !== null);
  if (apps.length !== 1) {
    throw new Error(`expected one app with a launcher in ${dir}, found ${apps.length}`);
  }
  return apps[0];
}

/** HOME and the XDG folders, all inside `home`. The Linux launcher installs the app
 * into $XDG_DATA_HOME (by default ~/.local/share), with a shortcut in the
 * applications menu and on the Desktop; it also reads XDG_CACHE_HOME and
 * XDG_STATE_HOME. The window keeps its WebKit data in ~/.local/share and
 * ~/.cache under HOME, and ignores the XDG folders. */
export function scratchHome(home: string): Record<string, string> {
  return {
    HOME: home,
    XDG_DATA_HOME: join(home, ".local", "share"),
    XDG_CONFIG_HOME: join(home, ".config"),
    XDG_CACHE_HOME: join(home, ".cache"),
    XDG_STATE_HOME: join(home, ".local", "state"),
  };
}

/**
 * The folders one self-test run made, to remove after a pass: the script's own
 * `scratch`, and the app's, which holds the `start` entry's userData and
 * workspace (selftestSetup makes it in the same temporary folder, `tmp`). A
 * start entry that names anything else adds nothing, and with no start entry
 * the app's folder is unknown.
 */
export function runFolders(
  scratch: string,
  start: Record<string, unknown> | undefined,
  tmp: string,
): string[] {
  const { userData, workspace } = start ?? {};
  if (typeof userData !== "string" || typeof workspace !== "string") return [scratch];
  const app = dirname(userData);
  const made = dirname(workspace) === app && dirname(app) === tmp &&
    basename(app).startsWith("gguf-trainer-selftest-") && app !== scratch;
  return made ? [scratch, app] : [scratch];
}

/** The running processes whose executable is inside `dir` (Linux): a launcher,
 * the installed app and its Bun. A process that only names `dir` in its
 * arguments, as a `tail -F` on the results file does, is not one of them. */
export function processesIn(dir: string): number[] {
  // Resolved through its parent: a passing self-test removes `dir` itself, and
  // a process still running from it shows its path with " (deleted)" after it.
  const root = `${join(realpathSync(dirname(dir)), basename(dir))}/`;
  const pids: number[] = [];
  for (const entry of readdirSync("/proc")) {
    if (!/^\d+$/.test(entry)) continue;
    try {
      if (readlinkSync(`/proc/${entry}/exe`).startsWith(root)) pids.push(+entry);
    } catch (e) {
      // ENOENT: the process ended after the listing. EACCES: another user's
      // process, or a kernel thread, whose executable is not shown.
      const code = (e as NodeJS.ErrnoException).code;
      if (code !== "ENOENT" && code !== "EACCES") throw e;
    }
  }
  return pids;
}

function buildDir(): string {
  const arg = Bun.argv[2];
  return arg ? resolve(arg) : stableBuild(join(appDir, "build"));
}

/** Every file under `dir`, as paths with forward slashes. */
export function walk(dir: string, out: string[] = []): string[] {
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) walk(p, out);
    else out.push(p.replaceAll("\\", "/"));
  }
  return out;
}

/**
 * The app's own .tar.zst among a build's files (forward slashes), or null when
 * there is none. The app bundle sits under a Resources folder on every system
 * (Contents/Resources on macOS, <name>/Resources on Windows); a Windows build
 * also has its installer, "<name>-Setup.tar.zst", at the top. So an archive
 * under Resources wins, and one elsewhere is used only when there is none.
 */
export function pickArchive(files: string[]): string | null {
  const packed = files.filter((f) => f.endsWith(".tar.zst"));
  const inResources = packed.filter((f) => f.includes("/Resources/"));
  const pool = inResources.length ? inResources : packed;
  if (pool.length > 1) throw new Error(`more than one app archive: ${pool.join(", ")}`);
  return pool[0] ?? null;
}

/**
 * Remove `dir` and say true, or keep it and say why on a `kept:` line: on
 * Windows a file a process has just closed can stay locked (EBUSY), and that
 * must not turn a passing run into a failed one. Bun ignores rmSync's
 * maxRetries (1.4.5 throws EBUSY at once where Node retries), so no retry here.
 */
export function tryRemove(dir: string): boolean {
  try {
    rmSync(dir, { recursive: true, force: true });
    return true;
  } catch (e) {
    console.log(`kept: ${dir} (could not remove: ${(e as NodeJS.ErrnoException).code ?? e})`);
    return false;
  }
}

async function main() {
  const dir = buildDir();
  let files = walk(dir);
  /** Where the .tar.zst was unpacked, removed at the end. */
  let unpacked: string | null = null;
  const packed = pickArchive(files);
  if (packed) {
    const out = unpacked = mkdtempSync(join(tmpdir(), "gguf-trainer-bundle-"));
    const tar = Bun.zstdDecompressSync(await Bun.file(packed).bytes());
    const n = await new Bun.Archive(tar).extract(out, {
      glob: ["**/engine/**", "**/bun", "**/bun.exe"],
    });
    console.log(`unpacked ${n} entries of ${packed} into ${out}`);
    files = walk(out);
  }
  try {
    await check(files);
  } finally {
    if (unpacked) tryRemove(unpacked);
  }
}

async function check(files: string[]) {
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
  const run = async (args: string[]) => {
    const argv = [bun[0], "--no-install", cli[0], ...args];
    const p = Bun.spawn(argv, { stdout: "pipe", stderr: "pipe", stdin: "ignore" });
    const [stdout, stderr, code] = await Promise.all([
      new Response(p.stdout).text(),
      new Response(p.stderr).text(),
      p.exited,
    ]);
    if (code !== 0) throw new Error(`${argv.join(" ")} exited ${code}: ${stderr.trim()}`);
    return stdout;
  };

  const version = (await Bun.$`${bun[0]} --version`.text()).trim();
  const schema = JSON.parse(await run(["help", "--json"])) as { commands?: { name: string }[] };
  const names = (schema.commands ?? []).map((c) => c.name);
  if (!names.includes("pretrain") || !names.includes("demo")) {
    throw new Error(`help --json lists no pretrain or demo: ${names.join(", ")}`);
  }
  const archs = await run(["archs"]);
  if (!/gemma3/.test(archs)) throw new Error(`archs does not list gemma3:\n${archs}`);
  // The run page reads the failure table from the engine's agents.md; it throws if absent.
  const failureRows = parseFailureTable(readFileSync(join(dirname(cli[0]), "agents.md"), "utf8"));
  console.log(
    `bundled bun ${version} ran the bundled cli.ts: help --json lists ${names.length} commands, ` +
      `archs lists ${archs.match(/^\s*(gemma3|llama|qwen3)\b/gm)?.length ?? 0} architectures, ` +
      `agents.md has ${failureRows.length} failure rows ✓`,
  );
}

if (import.meta.main) await main();
