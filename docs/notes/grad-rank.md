# Grad-rank projected gradients: measured comparison (2026-12-21)

This is a point-in-time record for issue #137. The measurement used the tiny qwen3 shape below,
not a published model. It is a record of one local run, not a recipe: the corpus was synthetic
(generated word lists and templated question/answer chats), the script that generated it was not
kept, and none of its files are in the repository. Rerunning the commands below on other data
gives other numbers.

## Setup

- qwen3: hidden 256, 4 layers, 4 query heads, 2 KV heads, head-dim 64, FFN 768, vocab 1024,
  about 3.4M parameters, context 256.
- Base: 40 pretraining steps on `data/base.tokens` (115498 tokens).
- Fine-tune data: `data/chat.tokens` (764996 tokens) with `data/chat.mask` and
  `data/chat.template.txt` from `chat-corpus`.
- Held-out data: the separate `data/heldout.tokens` file (500 conversations), scored with
  `eval-loss --holdout 1 --windows 64 --seq-len 256 --seed 1234`.
- Every arm used sequence length 256, batch 4, learning rate 0.001, aux learning rate 0.001, and
  checkpoint-every 1000. The arms were grad-rank 128 with refit every 8 steps, LoRA rank 16, and
  full fine-tuning, all resumed from the same base.

## Results at 400 steps

| Arm            | Wall time | tok/s from the run summary | Peak GPU from the run summary | Held-out loss |
| -------------- | --------: | -------------------------: | ----------------------------: | ------------: |
| Base, 40 steps |   12.79 s |                       4952 |                        347 MB | not evaluated |
| Grad-rank 128  |   98.17 s |                       4257 |                        304 MB |        5.0275 |
| LoRA 16        |   80.83 s |                       5387 |                        531 MB |        5.5826 |
| Full fine-tune |   79.12 s |                       5278 |                        347 MB |        5.7377 |

Grad-rank has the lowest held-out loss at 400 steps, but it is 17.34 s slower than LoRA (1.2145x
wall time) and 19.05 s slower than full fine-tuning (1.2408x). Equal steps is not equal wall
clock, so a follow-up was needed.

The grad-rank run wrote a dense 14 MB GGUF with 46 tensors and no `.optstate` sidecar. The full
run wrote its usual sidecar. Re-loading and re-exporting each arm to f32 reported
`tensor bytes identical`.

## Equal wall clock

The grad-rank step budget that matches LoRA's 80.83 s comes from the 400-step session's own
rates: 4257 tok/s and 1.952 s of fixed overhead give 328 steps, an estimated 80.85 s.

| Arm                      | Steps | Held-out loss |
| ------------------------ | ----: | ------------: |
| Grad-rank 128            |   328 |        5.3106 |
| LoRA 16 (from the table) |   400 |        5.5826 |

At equal wall clock grad-rank is 0.272 lower on held-out loss (4.87 %), so the mode stays.

The 328-step run itself took 44.13 s at 7957 tok/s with a 301 MB peak. That clock is not
comparable to LoRA's 80.83 s: the box ran grad-rank 1.8692x faster than in the 400-step session,
so the load on the shared machine differed between the sessions. The step budget, derived from
rates measured side by side, is the control. A LoRA rerun in the same session as the 328-step run
was not done.

## Controls and failures

- `fuser -v /dev/dri/renderD128` was run at the start and end of each session. It showed a
  long-running inference server (and, in the follow-up, an embedding server) holding the render
  node. Neither was stopped.
- The first export verification failed with `ENOENT` because `out/export` did not exist. After
  `mkdir -p out/export`, all three exports passed. This was an output-directory setup failure, not
  a checkpoint failure.
- Every grad-rank run emitted the per-refit diagnostic lines. Their fractions were near 1.0.
  Direct large-shape GPU reductions matched host sum-of-squares values, the GPU-fitted basis
  matched host calibration to f32 precision, and a host forward/backward on the first batch
  reproduced the fractions. The basis is fitted on the batch it is diagnosed on, so a high
  fraction is expected there and is not a reduction error.
- The measured runs predate a later cleanup that keeps the sketch matrix transient and does QR in
  f32. The optimizer equations did not change.

## Commands

Base:

```
bun --no-install cli.ts pretrain --arch qwen3 --data data/base.tokens --out out/measure-base.gguf --steps 40 --hidden 256 --layers 4 --heads 4 --kv-heads 2 --head-dim 64 --ffn-dim 768 --seq-len 256 --max-seq 256 --batch 4 --lr 0.001 --aux-lr 0.001 --checkpoint-every 1000
```

Fine-tune arms:

```
bun --no-install cli.ts finetune --data data/chat.tokens --mask data/chat.mask --template data/chat.template.txt --resume out/measure-base.gguf --out out/measure-grad.gguf --steps 400 --hidden 256 --layers 4 --heads 4 --kv-heads 2 --head-dim 64 --ffn-dim 768 --seq-len 256 --max-seq 256 --batch 4 --lr 0.001 --aux-lr 0.001 --grad-rank 128 --grad-refit-every 8 --checkpoint-every 1000
bun --no-install cli.ts finetune --data data/chat.tokens --mask data/chat.mask --template data/chat.template.txt --resume out/measure-base.gguf --out out/measure-lora.gguf --steps 400 --hidden 256 --layers 4 --heads 4 --kv-heads 2 --head-dim 64 --ffn-dim 768 --seq-len 256 --max-seq 256 --batch 4 --lr 0.001 --aux-lr 0.001 --lora-rank 16 --checkpoint-every 1000
bun --no-install cli.ts finetune --data data/chat.tokens --mask data/chat.mask --template data/chat.template.txt --resume out/measure-base.gguf --out out/measure-full.gguf --steps 400 --hidden 256 --layers 4 --heads 4 --kv-heads 2 --head-dim 64 --ffn-dim 768 --seq-len 256 --max-seq 256 --batch 4 --lr 0.001 --aux-lr 0.001 --checkpoint-every 1000
bun --no-install cli.ts finetune --data data/chat.tokens --mask data/chat.mask --template data/chat.template.txt --resume out/measure-base.gguf --out out/measure-grad-328.gguf --steps 328 --hidden 256 --layers 4 --heads 4 --kv-heads 2 --head-dim 64 --ffn-dim 768 --seq-len 256 --max-seq 256 --batch 4 --lr 0.001 --aux-lr 0.001 --grad-rank 128 --grad-refit-every 8 --checkpoint-every 1000
```

Held-out score, once per checkpoint:

```
bun --no-install cli.ts eval-loss --model out/measure-grad.gguf --data data/heldout.tokens --holdout 1 --windows 64 --seq-len 256 --seed 1234
```

Export check, once per checkpoint:

```
bun --no-install cli.ts export --model out/measure-grad.gguf --name gradrank-measure --quants f32 --out-dir out/export
```
