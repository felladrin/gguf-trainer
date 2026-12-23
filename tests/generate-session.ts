// `generate --chat --session`: two turns through one loaded model answer what a
// one-shot `generate --chat --completion-only` gives for the same conversation,
// a bad turn file gets an error line without ending the session, and the
// session ends on its stop file and on its idle timeout. GPU, on a tiny model.
// Run:  bun --no-install tests/generate-session.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import { gemma3 } from "../src/arch/gemma3.ts";
import { CURRICULUM_SPECIALS } from "../src/data/chat.ts";
import { mulberry32 } from "../src/model/autograd.ts";
import { BPETokenizer } from "../src/tokenizer/bpe.ts";
import { STOP_FILE_ENV } from "../src/train/progress.ts";
import { answerTurns } from "../src/commands/generate.ts";

let failures = 0;
function check(name: string, condition: boolean, detail = ""): void {
  if (!condition) failures++;
  console.log(`  ${condition ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const cli = path.join(root, "cli.ts");
const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-generate-session-"));

const oneShot = (args: string[]) => {
  const r = Bun.spawnSync([process.execPath, "--no-install", cli, "generate", ...args]);
  return { code: r.exitCode, out: r.stdout.toString(), err: r.stderr.toString() };
};

/** A running session, with its stdout read line by line. */
function startSession(model: string, session: string, extra: string[], env = {}) {
  const proc = Bun.spawn(
    [
      process.execPath,
      "--no-install",
      cli,
      "generate",
      "--model",
      model,
      "--chat",
      "--session",
      session,
      ...extra,
    ],
    { stdout: "pipe", stderr: "pipe", env: { ...process.env, ...env } },
  );
  const lines: string[] = [];
  const decoder = new TextDecoder();
  let rest = "";
  const reading = (async () => {
    for await (const chunk of proc.stdout) {
      const parts = (rest + decoder.decode(chunk, { stream: true })).split("\n");
      rest = parts.pop()!;
      lines.push(...parts);
    }
  })();
  const stderr = new Response(proc.stderr).text();
  const line = async (n: number, ms = 120_000) => {
    const end = Date.now() + ms;
    while (lines.length < n) {
      if (Date.now() > end) throw new Error(`no stdout line ${n} after ${ms / 1000}s`);
      if (proc.exitCode !== null) {
        await reading;
        if (lines.length < n) {
          throw new Error(`the session exited ${proc.exitCode} before line ${n}: ${await stderr}`);
        }
      }
      await Bun.sleep(20);
    }
    return JSON.parse(lines[n - 1]) as { turn: number; reply?: string; error?: string };
  };
  return { proc, line, stderr, lines };
}

/** Written whole, the way the session asks: a temp file, then a rename. */
function writeTurn(session: string, n: number, doc: unknown) {
  const p = path.join(session, `turn-${n}.json`);
  fs.writeFileSync(`${p}.tmp`, JSON.stringify(doc));
  fs.renameSync(`${p}.tmp`, p);
}

try {
  console.log("=== the flags ===");
  for (
    const [args, want] of [
      [["--session", dir, "--prompt", "hi"], "--session only applies with --chat"],
      [["--chat", "--session", dir, "--prompt", "hi"], "--session takes its turns from files"],
      [
        ["--chat", "--prompt", "hi", "--idle-seconds", "5"],
        "--idle-seconds only applies with --session",
      ],
      [
        ["--chat", "--session", dir, "--completion-only"],
        "--completion-only does not apply to --session",
      ],
      [["--chat", "--session", dir, "--idle-seconds", "0"], "--idle-seconds must be above 0"],
    ] as const
  ) {
    const r = oneShot(["--model", path.join(root, "package.json"), ...args]);
    check(
      `${args.join(" ")}: exit 1, "${want}"`,
      r.code === 1 && r.err.includes(want),
      `${r.code} ${r.err.trim()}`,
    );
  }

  // A folder an earlier session answered in: refused before the model loads.
  const used = path.join(dir, "used");
  fs.mkdirSync(used);
  fs.writeFileSync(path.join(used, "answerer.json"), "{}");
  const usedRun = oneShot([
    "--model",
    path.join(root, "package.json"),
    "--chat",
    "--session",
    used,
  ]);
  check(
    "a --session folder with answerer.json: exit 1, it names the folder and asks for a new one",
    usedRun.code === 1 &&
      usedRun.err.includes(`--session ${used} was used by an earlier session`) &&
      usedRun.err.includes("give a new folder"),
    `${usedRun.code} ${usedRun.err.trim()}`,
  );

  console.log("\n=== the turn and the stop file, in the order the app writes them ===");
  // The app writes a turn, then the stop file, never a turn after it. Here both land
  // right after the session found no turn-2.json: that turn is still answered.
  const order = path.join(dir, "order");
  fs.mkdirSync(order);
  const orderStop = path.join(order, "stop");
  const userTurn = { messages: [{ role: "user", content: "hi" }] };
  writeTurn(order, 1, userTurn);
  const turn2Path = path.join(order, "turn-2.json");
  let landed = false;
  const exists = (p: string) => {
    const found = fs.existsSync(p);
    if (p === turn2Path && !found && !landed) {
      landed = true;
      writeTurn(order, 2, userTurn);
      fs.writeFileSync(orderStop, "stop");
    }
    return found;
  };
  const printed: string[] = [];
  const log = console.log;
  process.env[STOP_FILE_ENV] = orderStop;
  console.log = (line: string) => printed.push(line);
  try {
    await answerTurns(order, 5, 4, async () => "a reply", exists);
  } finally {
    console.log = log;
    delete process.env[STOP_FILE_ENV];
  }
  check(
    "a turn written just before the stop file is answered before the session ends",
    landed && printed.length === 2 && JSON.parse(printed[1]).turn === 2,
    printed.join(" "),
  );

  console.log("\n=== two turns through one session ===");
  const text = "the quick brown fox jumps over the lazy dog. ".repeat(200);
  const tok = new BPETokenizer();
  tok.train(text, 300, CURRICULUM_SPECIALS);
  const cfg = gemma3.tinyConfig(tok.vocabSize);
  const model = path.join(dir, "tiny.gguf");
  fs.writeFileSync(
    model,
    gemma3.exportGGUF(gemma3.build(cfg, mulberry32(1)), tok.export(), cfg, { quant: "f32" })
      .build(),
  );
  const probe = oneShot(["--model", model, "--chat", "--prompt", "hi", "--max-tokens", "1"]);
  if (probe.code === 2 && probe.err.includes("no GPU adapter found")) {
    if (process.env.GGUF_TRAINER_REQUIRE_GPU === "1") {
      throw new Error("no GPU adapter found, and GGUF_TRAINER_REQUIRE_GPU=1 forbids a SKIP");
    }
    console.log("  SKIP the session checks: no GPU adapter found");
  } else {
    const session = path.join(dir, "s1");
    fs.mkdirSync(session);
    const stopFile = path.join(session, "stop");
    const s = startSession(model, session, ["--max-tokens", "12"], { [STOP_FILE_ENV]: stopFile });
    const turn1 = [{ role: "user", content: "the quick brown" }];
    writeTurn(session, 1, { messages: turn1 });
    const r1 = await s.line(1);
    const turn2 = [...turn1, { role: "assistant", content: r1.reply ?? "" }, {
      role: "user",
      content: "over the lazy",
    }];
    writeTurn(session, 2, { messages: turn2 });
    const r2 = await s.line(2);
    const expect = (messages: unknown, max: string) => {
      const r = oneShot([
        "--model",
        model,
        "--chat",
        "--messages",
        JSON.stringify(messages),
        "--completion-only",
        "--max-tokens",
        max,
      ]);
      if (r.code !== 0) throw new Error(`one-shot generate exited ${r.code}: ${r.err}`);
      return r.out.slice(0, -1); // console.log's newline
    };
    const once2 = expect(turn2, "12");
    check(
      "the first reply is what a one-shot run gives for turn 1",
      r1.turn === 1 && r1.reply === expect(turn1, "12"),
      JSON.stringify(r1),
    );
    check(
      "the second reply, from the same process, is what a one-shot run gives for the whole conversation",
      r2.turn === 2 && typeof r2.reply === "string" && r2.reply.length > 0 && r2.reply === once2,
      `${JSON.stringify(r2.reply)} vs ${JSON.stringify(once2)}`,
    );

    writeTurn(session, 3, { messages: [{ role: "assistant", content: "x" }] });
    const r3 = await s.line(3);
    check(
      "a turn file that is not a conversation gets an error line",
      r3.turn === 3 && /turn-3\.json: .*must end with a user message/.test(r3.error ?? ""),
      JSON.stringify(r3),
    );
    writeTurn(session, 4, { messages: turn2, maxTokens: 1 });
    const r4 = await s.line(4);
    check(
      "and the session goes on, with the turn's own maxTokens",
      r4.turn === 4 && r4.reply === expect(turn2, "1"),
      JSON.stringify(r4),
    );

    // Both at once: the turn already written is answered before the session ends.
    writeTurn(session, 5, { messages: turn1 });
    fs.writeFileSync(stopFile, "stop");
    const code = await s.proc.exited;
    const err = await s.stderr;
    check(
      "the stop file ends the session with exit 0, after the turn already written",
      code === 0 && s.lines.length === 5 && JSON.parse(s.lines[4]).reply === r1.reply &&
        err.includes(`${stopFile} exists: the session ends`),
      `exit ${code}, ${s.lines.length} lines; ${err.trim().split("\n").at(-1)}`,
    );

    // Run again on a session's run would start a session in the same folder: it must
    // not answer the old turn files again.
    const again = startSession(model, session, ["--idle-seconds", "2"]);
    const againCode = await again.proc.exited;
    const againErr = await again.stderr;
    check(
      "a second session in a folder the first one answered in: exit 1, no reply",
      againCode === 1 && again.lines.length === 0 &&
        againErr.includes("was used by an earlier session"),
      `exit ${againCode}, ${again.lines.length} lines; ${againErr.trim().split("\n").at(-1)}`,
    );

    // Cancel in the app sends SIGINT to a job with nothing to save: the
    // session stops at once, not after its idle time, and not with exit 0.
    const cancelled = path.join(dir, "s3");
    fs.mkdirSync(cancelled);
    const s3 = startSession(model, cancelled, ["--idle-seconds", "600"]);
    writeTurn(cancelled, 1, { messages: turn1 });
    await s3.line(1);
    const t1 = Date.now();
    s3.proc.kill("SIGINT");
    const cancelCode = await s3.proc.exited;
    check(
      "SIGINT (the app's Cancel) ends a waiting session at once, without exit 0",
      cancelCode !== 0 && Date.now() - t1 < 5000,
      `exit ${cancelCode}, signal ${s3.proc.signalCode}, after ${Date.now() - t1} ms`,
    );

    const idle = path.join(dir, "s2");
    const t0 = Date.now();
    const s2 = startSession(model, idle, ["--idle-seconds", "1"]);
    const idleCode = await s2.proc.exited;
    const idleErr = await s2.stderr;
    check(
      "with no turn, the session ends after --idle-seconds, exit 0, and makes its folder",
      idleCode === 0 && idleErr.includes("no turn for 1 s: the session ends") &&
        s2.lines.length === 0 &&
        fs.existsSync(idle) && Date.now() - t0 < 8000,
      `exit ${idleCode} after ${Date.now() - t0} ms; ${idleErr.trim().split("\n").at(-1)}`,
    );
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== generate session checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} generate session failures`);
