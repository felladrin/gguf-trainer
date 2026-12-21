# Grad-rank projected gradients: measured comparison (2026-12-21)

This is a point-in-time record for issue #137. The implementation is on branch `issue-137`; the
measurement used the tiny qwen3 shape below, not a published model. The full command manifest and
operator log are in `/home/victor/ops/gguf-trainer-resolve/gradrank.md`.

## Setup

- qwen3: hidden 256, 4 layers, 4 query heads, 2 KV heads, head-dim 64, FFN 768, vocab 1024,
  about 3.4M parameters, context 256.
- Base: 40 pretraining steps on `data/base.tokens` (115498 tokens).
- Fine-tune data: `data/chat.tokens` (764996 tokens) with `data/chat.mask` and
  `data/chat.template.txt` from `chat-corpus`.
- Held-out data: the separate `data/heldout.tokens` file (500 conversations), scored with
  `eval-loss --holdout 1 --windows 64 --seq-len 256 --seed 1234`.
- Every arm used 400 steps, sequence length 256, batch 4, learning rate 0.001, aux learning rate
  0.001, and checkpoint-every 1000. The arms were grad-rank 128 with refit every 8 steps, LoRA
  rank 16, and full fine-tuning, all resumed from the same base.

## Results

| Arm            | Wall time | tok/s from the run summary | Peak GPU from the run summary | Held-out loss |
| -------------- | --------: | -------------------------: | ----------------------------: | ------------: |
| Base, 40 steps |   12.79 s |                       4952 |                        347 MB | not evaluated |
| Grad-rank 128  |   98.17 s |                       4257 |                        304 MB |        5.0275 |
| LoRA 16        |   80.83 s |                       5387 |                        531 MB |        5.5826 |
| Full fine-tune |   79.12 s |                       5278 |                        347 MB |        5.7377 |

Grad-rank has the lowest held-out loss at 400 steps. It is also 17.34 s slower than LoRA
(1.2145x wall time) and 19.05 s slower than full fine-tuning (1.2408x). Therefore the order's
"beats LoRA at the same wall clock" condition is not established by this run. The Commander must
decide whether to keep the mode, request an equal-wall-clock follow-up, or drop it. No keep/drop
decision is made in this note.

The grad-rank run wrote a dense 14 MB GGUF with 46 tensors and no `.optstate` sidecar. The full
run wrote its usual sidecar. F32 export verification copies were also made for all three arms;
each reported `tensor bytes identical` after re-loading and re-exporting.

## Controls and failures

- `GPU_OWNER` named `gradrank/dara` for a 900-second window. The slot expired after the measurement
  and was released by the Commander. No heavy process remained.
- `fuser -v /dev/dri/renderD128` was run at start and end. It showed the pre-existing
  `.gufo-wrapped` PID 3657821 holding the render node. That process was not stopped, unloaded, or
  killed.
- The first export verification command failed with `ENOENT` because `out/export` did not exist.
  After `mkdir -p out/export`, all three export commands passed. This was an output-directory
  setup failure, not a checkpoint failure.
- The 20-step grad-rank probe and the 400-step run both emitted the required per-refit diagnostic
  lines. Direct large-shape GPU reductions matched host sum-of-squares values, the GPU-fitted
  basis matched host calibration to f32 precision, and a host forward/backward on the actual first
  batch reproduced the diagnostic fractions. The high fractions are therefore not a reduction
  error.

## Reproduction commands

The exact base, arm, evaluation, and export commands are recorded verbatim in the operator log
under `## Commander slot command manifest (recorded before measurement)`. The short probes and
negative controls are recorded there as well.
