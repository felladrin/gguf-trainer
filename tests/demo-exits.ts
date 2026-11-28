// A GPU command exits on its own once its work is done.
//
// cli.ts calls process.exit only on failure. On success the process ends when
// the event loop drains, so anything that keeps it alive (a native addon's
// handle, a device nobody destroyed, a timer) turns a finished run into a
// process that never returns, which a script or CI job waiting on it cannot
// tell from a slow one. This spawns `demo` the way a user runs it and fails
// when the process is still alive QUIET_MS after its last line of output.
//
// Without an adapter it prints SKIP; a WebGPU runtime that fails to load is a
// FAIL, and GGUF_TRAINER_REQUIRE_GPU=1 turns the SKIP into a FAIL too.
//
// Run:  bun tests/demo-exits.ts
import { spawn } from "node:child_process";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const QUIET_MS = 30_000;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-demo-"));
let stdout = "";
let stderr = "";
let last = Date.now();
const child = spawn(
  process.execPath,
  ["--no-install", "cli.ts", "demo", "--out-dir", outDir],
  { cwd: root },
);
child.stdout.on("data", (c) => {
  stdout += c;
  last = Date.now();
});
child.stderr.on("data", (c) => {
  stderr += c;
  last = Date.now();
});
const t0 = Date.now();
const { code, signal, hung } = await new Promise<
  { code: number | null; signal: string | null; hung: boolean }
>((resolve) => {
  let hung = false;
  const watchdog = setInterval(() => {
    if (Date.now() - last > QUIET_MS) {
      hung = true;
      child.kill("SIGKILL");
    }
  }, 1000);
  child.on("close", (code, signal) => {
    clearInterval(watchdog);
    resolve({ code, signal, hung });
  });
});
fs.rmSync(outDir, { recursive: true, force: true });

const tail = (s: string) => s.trim().split("\n").slice(-3).join(" | ");
if (stderr.includes("could not load the WebGPU runtime")) {
  throw new Error(`demo could not load the WebGPU runtime: ${tail(stderr)}`);
}
if (stderr.includes("no GPU adapter found")) {
  if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
    throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
  }
  console.log("  SKIP demo exit check: no GPU adapter found");
} else if (hung) {
  throw new Error(
    `demo was still running ${QUIET_MS / 1000}s after its last output, so something keeps ` +
      `the event loop alive. Last output: ${tail(stdout)}`,
  );
} else if (code !== 0) {
  throw new Error(`demo exited ${code ?? signal}: ${tail(stderr) || tail(stdout)}`);
} else {
  console.log(
    `demo-exits: demo exited 0 on its own in ${((Date.now() - t0) / 1000).toFixed(1)}s ✓`,
  );
}
