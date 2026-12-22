// Atomic checkpoint pairs shared by pretrain/finetune and GRPO.
//
// The GGUF and its optimizer sidecar are written beside their final names and
// renamed as one synchronous publication step. A stop request therefore never
// leaves step-N weights beside an older step's optimizer state.

import { existsSync, renameSync, rmSync } from "node:fs";
import { basename } from "node:path";
import { writeGGUFFile } from "../gguf/gguf.ts";
import type { GGUFWriter } from "../gguf/gguf.ts";
import type { QuantName } from "../gguf/quantize.ts";
import { writeOptStateFile } from "../backend/muon-gpu.ts";
import type { OptState } from "../backend/muon-gpu.ts";

export interface CheckpointOptimizer {
  exportState(): Promise<OptState>;
}

/** `out/m.gguf` at step 200 becomes `out/m-step200.gguf`. */
export function stepCheckpointPath(outPath: string, step: number): string {
  return outPath.replace(/(\.gguf)?$/, `-step${step}.gguf`);
}

/**
 * Serialize the GGUF and, unless the run keeps no sidecar (LoRA or --grad-rank),
 * its optimizer sidecar to .tmp.
 * `step` is the run's global step, which the sidecar records so a resume can
 * check it against the step the GGUF records.
 */
export async function writeCheckpointTmp(
  outPath: string,
  optStatePath: string,
  exportWriter: (quant: QuantName) => GGUFWriter,
  quant: QuantName,
  noSidecar: boolean,
  /** Null only when there is no sidecar: --grad-rank's optimizer has no full state to export. */
  opt: CheckpointOptimizer | null,
  step: number,
): Promise<{ bytes: number; optBytes: number }> {
  const bytes = await writeGGUFFile(`${outPath}.tmp`, exportWriter(quant));
  // A LoRA run must not leave a sidecar: it would hold adapter moments beside
  // a merged dense GGUF, and a later full fine-tune would find a sidecar for a
  // parameter set that is not its own. --grad-rank keeps no full-set state either.
  if (!noSidecar && !opt) throw new Error("writeCheckpointTmp: a sidecar needs its optimizer");
  const optBytes = noSidecar
    ? 0
    : await writeOptStateFile(`${optStatePath}.tmp`, { ...(await opt!.exportState()), step });
  return { bytes, optBytes };
}

/** Publish the pair with no event-loop turn between the two renames. */
export function commitCheckpoint(
  outPath: string,
  optStatePath: string,
  noSidecar: boolean,
  after: () => void = () => {},
): void {
  renameSync(`${outPath}.tmp`, outPath);
  if (!noSidecar) renameSync(`${optStatePath}.tmp`, optStatePath);
  else if (existsSync(optStatePath)) {
    // The rename invalidates any sidecar beside the old weights. Remove only
    // that stale file; never delete a valid sidecar at startup.
    rmSync(optStatePath, { force: true });
    console.log(`Removed ${basename(optStatePath)} (stale: the weights were rewritten)`);
  }
  after();
}
