// Run by tests/app-bundle.ts under subreaper.py: `selftest dev` for the fake app in
// Bun.argv[2], whose app hangs and ignores SIGTERM, then whether that app is still there
// right as the self-test exits, before the subreaper's next reap. One JSON line on stdout.
import * as fs from "node:fs";
import * as path from "node:path";

const app = Bun.argv[2];
const t0 = Date.now();
const run = Bun.spawnSync([process.execPath, path.join(app, "scripts/selftest.ts"), "dev"], {
  timeout: 90_000,
});
const ms = Date.now() - t0;
const out = run.stdout.toString();
const runDir = path.dirname(out.match(/^results: (.*)$/m)?.[1] ?? "");
const pid = Number(fs.readFileSync(path.join(runDir, "app.pid"), "utf8"));
let alive = true;
try {
  process.kill(pid, 0);
} catch (e) {
  if ((e as NodeJS.ErrnoException).code !== "ESRCH") throw e;
  alive = false;
}
if (alive) process.kill(pid, "SIGKILL");
console.log(JSON.stringify({ code: run.exitCode, ms, err: run.stderr.toString(), alive }));
