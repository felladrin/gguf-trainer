// The optimizer sidecar streams to and from disk, and carries the run's step.
//
// A 293M qwen3's sidecar is 4495 MB, past Bun's 2^32-byte typed-array ceiling,
// so writeOptStateFile and readOptStateFile never hold it as one buffer. Every
// sidecar already on disk was written by serializeOptState, so both directions
// are checked against it: its bytes read by the new reader, and the new
// writer's file compared with its bytes.
//
// The header is OPT2: magic, adamT, the run's global step, then OPT1's lengths
// and data. The step pairs the sidecar with the GGUF that records the same
// step. Sidecars written before it are OPT1, and they must still load, with no
// step to match.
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
  if (a.adamT !== b.adamT || a.step !== b.step) return false;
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
    step: 5000,
  }],
  [
    "no muon params",
    { muonMomentum: [], adamM: [arr(9)], adamV: [arr(9)], adamT: 0, step: 0 },
  ],
  ["views", {
    muonMomentum: [backing.subarray(3, 17)],
    adamM: [backing.subarray(20, 21)],
    adamV: [backing.subarray(30, 31)],
    adamT: 7,
    step: 4500,
  }],
];

/** An OPT1 sidecar, as every run wrote one before the step stamp. */
function opt1Bytes(s: OptState): Uint8Array {
  const groups = [s.muonMomentum, s.adamM, s.adamV];
  const words = [0x4f505431, s.adamT];
  for (const g of groups) words.push(g.length, ...g.map((a) => a.length));
  const data = groups.flat();
  const out = new Uint8Array(words.length * 4 + data.reduce((n, a) => n + a.byteLength, 0));
  const dv = new DataView(out.buffer);
  words.forEach((w, i) => dv.setUint32(i * 4, w, true));
  let o = words.length * 4;
  for (const a of data) {
    out.set(asBytes(a), o);
    o += a.byteLength;
  }
  return out;
}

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
    check(
      `${label}: the step is in the header, after adamT`,
      new DataView(old.buffer).getUint32(0, true) === 0x4f505432 &&
        new DataView(old.buffer).getUint32(8, true) === s.step,
    );
  }

  // A sidecar written before the stamp loads as before, with no step.
  for (const [label, s] of states) {
    const p = path.join(dir, `${label}.opt1.optstate`);
    const bytes = opt1Bytes(s);
    fs.writeFileSync(p, bytes);
    const want = { ...s, step: undefined };
    check(
      `${label}: an OPT1 sidecar still reads, without a step`,
      sameState(await readOptStateFile(p), want),
    );
    check(`${label}: and deserializeOptState agrees`, sameState(deserializeOptState(bytes), want));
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
