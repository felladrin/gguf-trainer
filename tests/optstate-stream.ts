// The optimizer sidecar streams to and from disk in the format it always had.
//
// A 293M qwen3's sidecar is 4495 MB, past Bun's 2^32-byte typed-array ceiling,
// so writeOptStateFile and readOptStateFile never hold it as one buffer. Every
// sidecar already on disk was written by serializeOptState, so both directions
// are checked against it: its bytes read by the new reader, and the new
// writer's file compared with its bytes.
//
// Run:  bun tests/optstate-stream.ts
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import {
  deserializeOptState,
  type OptState,
  readOptStateFile,
  serializeOptState,
  writeOptStateFile,
} from "../src/backend/muon-gpu.ts";
import { mulberry32 } from "../src/model/autograd.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}
const asBytes = (a: Float32Array) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
const sameBytes = (a: Uint8Array, b: Uint8Array) =>
  a.length === b.length && Buffer.compare(Buffer.from(a), Buffer.from(b)) === 0;
function sameState(a: OptState, b: OptState): boolean {
  if (a.adamT !== b.adamT) return false;
  for (const k of ["muonMomentum", "adamM", "adamV"] as const) {
    if (a[k].length !== b[k].length) return false;
    if (!a[k].every((x, i) => sameBytes(asBytes(x), asBytes(b[k][i])))) return false;
  }
  return true;
}

const rng = mulberry32(11);
const arr = (n: number) => Float32Array.from({ length: n }, () => rng() * 2 - 1);
// Odd lengths, an empty array, an empty group, and a subarray view whose
// buffer is larger than it: the writer must send only the view's own bytes.
const backing = arr(40);
const states: [string, OptState][] = [
  ["typical", {
    muonMomentum: [arr(12), arr(7)],
    adamM: [arr(5), arr(0), arr(3)],
    adamV: [arr(5), arr(0), arr(3)],
    adamT: 1234,
  }],
  ["no muon params", { muonMomentum: [], adamM: [arr(9)], adamV: [arr(9)], adamT: 0 }],
  ["views", {
    muonMomentum: [backing.subarray(3, 17)],
    adamM: [backing.subarray(20, 21)],
    adamV: [backing.subarray(30, 31)],
    adamT: 7,
  }],
];

const dir = fs.mkdtempSync(path.join(os.tmpdir(), "gguf-trainer-optstate-"));
try {
  console.log("=== optimizer sidecar streaming ===\n");
  for (const [label, s] of states) {
    const old = serializeOptState(s);
    const p = path.join(dir, `${label}.optstate`);

    const n = await writeOptStateFile(p, s);
    check(
      `${label}: the streamed file is serializeOptState's bytes`,
      n === old.length && sameBytes(new Uint8Array(fs.readFileSync(p)), old),
      `${n} of ${old.length} bytes`,
    );

    fs.writeFileSync(p, old);
    check(
      `${label}: readOptStateFile reads serializeOptState's bytes`,
      sameState(await readOptStateFile(p), s),
    );
    check(`${label}: and agrees with deserializeOptState`, sameState(deserializeOptState(old), s));
  }

  // A sidecar that does not match its own header is refused rather than read
  // as some other state: short is a read error, long would silently drop a tail.
  const old = serializeOptState(states[0][1]);
  const p = path.join(dir, "bad.optstate");
  for (
    const [label, bytes, want] of [
      ["short", old.subarray(0, old.length - 4), "short read"],
      ["long", Uint8Array.from([...old, 0, 0, 0, 0]), "header describes"],
      ["wrong magic", Uint8Array.from([0, ...old.subarray(1)]), "bad optstate magic"],
    ] as [string, Uint8Array, string][]
  ) {
    fs.writeFileSync(p, bytes);
    let err = "";
    await readOptStateFile(p).catch((e) => err = (e as Error).message);
    check(`a ${label} sidecar is refused`, err.includes(want), err);
  }
} finally {
  fs.rmSync(dir, { recursive: true, force: true });
}

console.log(
  failures === 0 ? "\n=== optimizer sidecar checks passed ===" : `\n=== ${failures} FAILURES ===`,
);
if (failures > 0) throw new Error(`${failures} optimizer sidecar failures`);
