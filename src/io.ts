// File I/O via node:fs, so the size and chunking rules below live in one place
// instead of at every call site.

import { closeSync, openSync, readFileSync, rmSync, statSync, writeSync } from "node:fs";
import { hostname, uptime } from "node:os";
import { resolve, sep } from "node:path";

/**
 * `dir` ending in a separator, ready for a filename to be appended. Either
 * separator counts on Windows, where `path.sep` is `\` and `/` also works.
 */
export function withTrailingSep(dir: string): string {
  return dir.endsWith(sep) || dir.endsWith("/") ? dir : dir + sep;
}

/**
 * Largest buffer handed to a single write call.
 *
 * `fs.writeFileSync(path, data)` does not survive a `data` longer than 2^31
 * bytes on Deno 2.9.1: instead of failing it writes without bound, and a 2.39 GB
 * export grew past 1 TB and filled the disk before anything noticed. Reads are
 * unaffected: `readFileSync` returns a >2 GiB file correctly. 1 GiB leaves the
 * boundary a wide margin: three write calls on a 2.22 GiB Qwen3-0.6B export,
 * five on a 4.10 GiB TinyLlama one.
 *
 * This is not hypothetical for the models in the readme's own table: an f32
 * GGUF passes 2^31 bytes at ~537M parameters, so Qwen3-0.6B-Base (2.22 GiB) and
 * TinyLlama_v1.1 (4.10 GiB) both land above it.
 */
export const WRITE_CHUNK_BYTES = 1 << 30;

/**
 * The spans a write of `total` bytes is split into, in order, none longer than
 * `chunk`. Separated from the I/O so the arithmetic that keeps every call under
 * the boundary can be checked without writing gigabytes.
 */
export function chunkSpans(
  total: number,
  chunk: number,
): { off: number; len: number }[] {
  // A positive INTEGER: a fractional chunk terminates but hands a caller a
  // fractional length, and a non-positive one never advances at all.
  if (!Number.isInteger(chunk) || chunk < 1) {
    throw new Error(`chunkSpans: chunk must be a positive whole number, got ${chunk}`);
  }
  const spans: { off: number; len: number }[] = [];
  for (let off = 0; off < total; off += chunk) {
    spans.push({ off, len: Math.min(chunk, total - off) });
  }
  return spans;
}

/**
 * `chunk` exists so a test can drive the span loop without writing gigabytes;
 * production callers leave it alone. Without it the loop is unreachable below
 * 1 GiB, which is every input the default test suite can afford to build.
 */
export async function writeFileBytes(
  path: string,
  data: Uint8Array,
  chunk: number = WRITE_CHUNK_BYTES,
): Promise<void> {
  await writeFilePieces(path, [data], chunk);
}

/**
 * Write `pieces` to `path` back to back and return the total byte count.
 *
 * The streaming form of writeFileBytes, for files that must never exist as one
 * buffer: Bun's typed arrays stop at 2^32 bytes, and an f32 checkpoint or its
 * optimizer sidecar passes that. Each piece goes through the same spans, so no
 * single write call is longer than `chunk` either.
 */
export async function writeFilePieces(
  path: string,
  pieces: Iterable<Uint8Array>,
  chunk: number = WRITE_CHUNK_BYTES,
): Promise<number> {
  const w = await openWriter(path, chunk);
  try {
    for (const data of pieces) w.write(data);
  } finally {
    w.close();
  }
  return w.bytes;
}

/** A file being written front to back, one piece at a time. Call close() when done. */
export interface FileWriter {
  /** Bytes written so far. */
  readonly bytes: number;
  write(data: Uint8Array): void;
  close(): void;
}

/**
 * Open `path` for writing, truncating it, for a writer that produces the file
 * as it goes rather than holding it whole: the form writeFilePieces takes when
 * the pieces come from async work. Each write goes through the same spans, so
 * no single write call is longer than `chunk`.
 */
export async function openWriter(
  path: string,
  chunk: number = WRITE_CHUNK_BYTES,
): Promise<FileWriter> {
  const fs = await import("node:fs");
  // Validated first: openSync(path, "w") truncates, and an invalid chunk should
  // not cost an existing file before it throws.
  chunkSpans(0, chunk);
  const fd = fs.openSync(path, "w");
  let total = 0;
  return {
    get bytes() {
      return total;
    },
    write(data: Uint8Array) {
      for (const { off, len } of chunkSpans(data.length, chunk)) {
        // writeSync may satisfy only part of a request, so drain each span. A
        // non-positive return would otherwise spin here forever, silently.
        let done = 0;
        while (done < len) {
          const n = fs.writeSync(fd, data, off + done, len - done);
          if (n <= 0) {
            throw new Error(`short write at ${total + off + done}: writeSync returned ${n}`);
          }
          done += n;
        }
      }
      total += data.length;
    },
    close() {
      fs.closeSync(fd);
    },
  };
}

/**
 * A file's text, or null when it is absent.
 *
 * Only ENOENT means absent. Turning every read failure into "not there" is the
 * bug pretrain's optstate probe already paid for once, where decoding a
 * multi-GB sidecar as UTF-8 overflowed and silently reported no optstate.
 */
export async function readFileTextIfPresent(path: string): Promise<string | null> {
  try {
    return await readFileText(path);
  } catch (e) {
    if ((e as { code?: string }).code === "ENOENT") return null;
    throw e;
  }
}

/** Delete a file if it is there. Absence is the desired end state, not an error. */
export async function removeIfPresent(path: string): Promise<void> {
  const fs = await import("node:fs");
  fs.rmSync(path, { force: true });
}

/** Cut a file down to its first `bytes` bytes. */
export async function truncateFile(path: string, bytes: number): Promise<void> {
  const fs = await import("node:fs");
  fs.truncateSync(path, bytes);
}

export async function fileSize(path: string): Promise<number> {
  const fs = await import("node:fs");
  return fs.statSync(path).size;
}

export async function readFileText(path: string): Promise<string> {
  const fs = await import("node:fs");
  return fs.readFileSync(path, "utf8");
}

export async function readFileBytes(path: string): Promise<Uint8Array> {
  const fs = await import("node:fs");
  return new Uint8Array(fs.readFileSync(path));
}

/** Random-access byte reader over an open file, for streaming windows out of a
 * large corpus without loading it whole.
 * Call close() when done. */
export interface RandomReader {
  size: number;
  readAt(offset: number, length: number): Uint8Array;
  close(): void;
}

export async function openReader(path: string): Promise<RandomReader> {
  const fs = await import("node:fs");
  const fd = fs.openSync(path, "r");
  const size = fs.fstatSync(fd).size;
  return {
    size,
    readAt(offset: number, length: number): Uint8Array {
      const buf = new Uint8Array(length);
      let read = 0;
      // readSync may return fewer bytes than requested; loop until satisfied.
      // Each request stays under WRITE_CHUNK_BYTES for the reason writes do: a
      // single call past 2^31 bytes is not something every runtime handles.
      while (read < length) {
        const want = Math.min(length - read, WRITE_CHUNK_BYTES);
        const n = fs.readSync(fd, buf, read, want, offset + read);
        if (n <= 0) break;
        read += n;
      }
      if (read !== length) throw new Error(`short read at ${offset}: ${read}/${length}`);
      return buf;
    },
    close() {
      fs.closeSync(fd);
    },
  };
}

/** Who holds a training run's lock: what `<out>.lock` records. */
export interface RunLockOwner {
  pid: number;
  host: string;
  /** ms since the epoch */
  startedAt: number;
  command?: string;
}

export type RunLockVerdict = { kind: "held"; message: string } | { kind: "stale"; line: string };

/**
 * The lock beside a run's --out. Resolved, so `out/a.gguf` and `./out/a.gguf`
 * (or a relative and an absolute spelling) take the same one.
 */
export function runLockPath(outPath: string): string {
  return `${resolve(outPath)}.lock`;
}

/** `2026-12-13 14:02`, in local time: the start time a person reads in a refusal. */
function lockTime(ms: number): string {
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${
    p(d.getMinutes())
  }`;
}

/**
 * How long an unreadable lock counts as held: a run creates the file and then
 * writes its owner, so a lock seen between the two is empty, and that run is
 * alive. Seconds, against microseconds between the two calls, so a run that
 * was paused there is covered too. An older unreadable lock is stale.
 */
export const LOCK_WRITE_GRACE_MS = 10_000;

/**
 * What an existing lock means for a run that wants it. A lock must never
 * outlive its run as a permanent refusal: SIGKILL and power loss skip the exit
 * handler that removes it. So on this host a lock is stale when its pid is not
 * running, or when it was taken before this machine booted (a pid is reused
 * after a reboot), or when it cannot be read and is older than
 * LOCK_WRITE_GRACE_MS. A lock from another host (a shared or synced folder) is
 * held: its pid cannot be checked from here.
 */
export function judgeRunLock(
  outPath: string,
  owner: RunLockOwner | null,
  here: { host: string; bootedAt: number },
  alive: (pid: number) => boolean,
  /** How old the lock file is; only read when `owner` is null. */
  ageMs = Infinity,
): RunLockVerdict {
  const lock = `${outPath}.lock`;
  if (owner === null && ageMs < LOCK_WRITE_GRACE_MS) {
    return {
      kind: "held",
      message: `another run is starting on ${outPath} and has not written ${lock} yet; ` +
        `try again in a few seconds, or pick another --out`,
    };
  }
  if (owner === null) {
    return { kind: "stale", line: `Run lock: took over ${lock}, which was unreadable` };
  }
  const who = `pid ${owner.pid}, started ${lockTime(owner.startedAt)}`;
  if (owner.host !== here.host) {
    return {
      kind: "held",
      message: `another run on ${owner.host} (${who}) is writing ${outPath}; its pid cannot be ` +
        `checked from this machine, so stop it there, or remove ${lock} if that run is gone`,
    };
  }
  if (owner.startedAt < here.bootedAt) {
    return {
      kind: "stale",
      line:
        `Run lock: took over ${lock} from pid ${owner.pid}, which started before this machine booted`,
    };
  }
  if (!alive(owner.pid)) {
    return {
      kind: "stale",
      line: `Run lock: took over ${lock} from pid ${owner.pid}, which is not running`,
    };
  }
  return {
    kind: "held",
    message: `another run (${who}) is writing ${outPath}; stop it first, or pick another --out`,
  };
}

function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    // EPERM: the pid exists and belongs to another user. Only ESRCH means gone.
    return (e as { code?: string }).code !== "ESRCH";
  }
}

function readLockOwner(path: string): RunLockOwner | null {
  try {
    const o = JSON.parse(readFileSync(path, "utf8"));
    const ok = Number.isInteger(o?.pid) && typeof o?.host === "string" &&
      typeof o?.startedAt === "number";
    return ok ? o : null;
  } catch {
    return null;
  }
}

/** The lock's owner and age, or null when there is no lock file. */
function readLock(path: string): { owner: RunLockOwner | null; ageMs: number } | null {
  let mtimeMs: number;
  try {
    mtimeMs = statSync(path).mtimeMs;
  } catch (e) {
    if ((e as { code?: string }).code === "ENOENT") return null;
    throw e;
  }
  return { owner: readLockOwner(path), ageMs: Date.now() - mtimeMs };
}

/**
 * How long a run waits after writing its lock before it checks that the lock
 * still names it. Longer than another run needs between reading an older lock,
 * judging it stale and removing it, which is a few file calls.
 */
const LOCK_SETTLE_MS = 250;

/**
 * Take the lock on a run's --out, or report who holds it. `openSync(.., "wx")`
 * fails if the file exists, which is the exclusion: Bun has no flock, and
 * Windows has nothing equivalent to reach portably. No hard links either: FAT,
 * exFAT and some network shares have none. The lock is removed on every exit
 * that runs the process's exit handlers (a normal end, exit 2 after a stop
 * request, the immediate exit of a second request, an error) and on SIGTERM;
 * release() removes only a lock that still names this process.
 */
export async function acquireRunLock(
  outPath: string,
): Promise<
  { kind: "taken"; release: () => void; line?: string } | { kind: "held"; message: string }
> {
  const path = runLockPath(outPath);
  const me: RunLockOwner = {
    pid: process.pid,
    host: hostname(),
    startedAt: Date.now(),
    command: process.argv.slice(1).join(" "),
  };
  const here = { host: me.host, bootedAt: Date.now() - uptime() * 1000 };
  let line: string | undefined;
  const mine = (o: RunLockOwner | null | undefined) =>
    o?.pid === me.pid && o.host === me.host && o.startedAt === me.startedAt;
  const lost = (): { kind: "held"; message: string } => {
    const seen = readLock(path);
    const v = seen && judgeRunLock(outPath, seen.owner, here, pidAlive, seen.ageMs);
    return v?.kind === "held" ? v : {
      kind: "held",
      message: `another run started on ${outPath} at the same moment and took ${path}; ` +
        `try again, or pick another --out`,
    };
  };
  for (let attempt = 0; attempt < 3; attempt++) {
    let fd: number;
    try {
      fd = openSync(path, "wx");
    } catch (e) {
      if ((e as { code?: string }).code !== "EEXIST") throw e;
      const seen = readLock(path);
      if (seen === null) continue; // removed since the create failed: try again
      const v = judgeRunLock(outPath, seen.owner, here, pidAlive, seen.ageMs);
      if (v.kind === "held") return v;
      line = v.line;
      rmSync(path, { force: true });
      continue;
    }
    try {
      writeSync(fd, JSON.stringify(me));
    } finally {
      closeSync(fd);
    }
    // The create is exclusive, but the stale takeover above is read, judge,
    // remove: a run that judged an older lock stale can remove this one after
    // it was created, then create its own. So the lock is this run's only if it
    // still names this run once that window has passed; otherwise this run
    // backs off and the other one keeps it.
    await new Promise((ok) => setTimeout(ok, LOCK_SETTLE_MS));
    if (!mine(readLock(path)?.owner)) return lost();
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      process.off("exit", release);
      process.off("SIGTERM", onTerm);
      if (mine(readLockOwner(path))) rmSync(path, { force: true });
    };
    // SIGTERM (the app's Cancel escalation, `kill`) skips the exit handlers.
    // Release, then die of the signal as before, so the exit status is the same.
    const onTerm = () => {
      release();
      process.kill(process.pid, "SIGTERM");
    };
    process.on("exit", release);
    process.on("SIGTERM", onTerm);
    return { kind: "taken", release, line };
  }
  return lost();
}
