# Operating manual

You are an agent working in this repository. This file is the manual: what the tool does, how to
drive it, what breaks it, and what the failures mean. Read it before running anything.

## What this is

A trainer that builds a language model **from scratch, in TypeScript, straight to GGUF**. No
PyTorch, no Python, no safetensors. The weights live in a GGUF file from the first step to the last,
so a checkpoint is already a file llama.cpp can load.

Training runs on **WebGPU** (WGSL compute shaders, forward and backward). There is no CPU
execution path: every command that computes needs a GPU adapter.

Every workflow is a CLI command. The desktop app in `app/` only runs those commands; it adds no
workflow of its own. There is no web UI, no notebook, no library-only workflow.

```
bun install                  # once: the dependencies, including the native WebGPU addon
bun cli.ts help              # every command
bun cli.ts help --json       # the same, machine-readable: parse this, do not scrape help text
bun cli.ts <command> --help  # one command's flags, with defaults and examples
```

## Which document answers what

The rest of the docs are consulted, not read. This is when each one earns opening.

| You are about to                                   | Read                                                                                                                                                                            |
| :------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| run any command                                    | this file: the contract, the invariants, then the recipe                                                                                                                        |
| add a model shape                                  | [docs/adding-an-architecture.md](docs/adding-an-architecture.md)                                                                                                                |
| change a kernel or chase throughput                | [docs/performance.md](docs/performance.md), "Ruled out" FIRST: it lists what has already been measured and rejected                                                             |
| measure anything on this box                       | [docs/performance.md](docs/performance.md), "Measuring on a shared box": the machine has other tenants and they are worth 2x, so a number without a recorded control is not one |
| add or move a guard, or chase a wrong result       | [docs/correctness.md](docs/correctness.md): the guards, gates and file formats, each with the failure it was written after                                                      |
| understand why the engine is shaped this way       | [docs/design.md](docs/design.md)                                                                                                                                                |
| pick a corpus or a token budget                    | [docs/evaluation.md](docs/evaluation.md), "The ceiling is tokens per parameter"; for model size, Hardware reality below                                                         |
| judge a checkpoint, or question a published number | [docs/evaluation.md](docs/evaluation.md) for the number and the instrument; [docs/notes/](docs/notes/) for the run that produced it, point-in-time and not maintained           |
| judge whether this project fits your goal          | [readme.md](readme.md): the results and the honest limits                                                                                                                       |

## Contract

- **Flags only.** No positional arguments anywhere. `--flag value` and `--flag=value` both work,
  booleans are `--flag` / `--no-flag`.
- **Exit codes.** `0` success. `1` usage error: a bad, missing or unknown flag, or an unreadable
  input. `2` runtime failure: the work started and could not finish. An unknown flag suggests the
  closest real one.
- **Streams.** Diagnostics go to stderr prefixed `error:`. Everything else is stdout. With
  `--json`, stdout is one JSON document: `help`, `archs`, `bench`, `inspect`, `fetch-model`,
  `tokenize`, `eval-loss` and `eval-choice` take it, and the last four move their progress text
  to stderr.
  Parse the document; do not scrape the text.
- **Long runs report continuously.** Training prints one line per step with loss, rate and ETA, and
  `[ckpt @ N]` when it writes. Parse those lines to follow a run; do not poll the file. Since #147
  the step line ends with `(<N> tok/s, aux grad norm <G>, <M>MB gpu)`: the grad norm is the
  pre-clip norm of the AdamW group only (embeddings, output head, norms; Muon computes none; with
  `--lora-rank` the group is every adapter, so it covers all that trains; with `--grad-rank` it is
  the norms plus the projected gradients, which share its clip), `--` when the clip is off.
  `parseStepLine` (`src/train/progress.ts`) reads both forms. With
  `--json`, `pretrain` and `finetune` write JSON Lines instead: one `{"type":"step",...}` or
  `{"type":"ckpt",...}` object per progress line (the fields `parseStepLine` and `parseCkptLine`
  return), then one `{"type":"result",...}` with `mode`, `out`, `step`, `bytes`, `optstateBytes`
  (null for LoRA and `--grad-rank`), `firstLoss`, `lastLoss`, `seconds` and `tokensPerSecond`. All the text, progress
  lines included, goes to stderr. A stop request writes no result. A run
  with `--resume` first prints `[eval @ N, baseline]`: the resumed file's held-out loss on
  `eval-loss`'s windows (64, seed 1234, last 1% of `--data`) at the run's `--seq-len`, so
  `eval-loss --seq-len <same>` on the output is its "after". When the file cannot be scored, the
  run prints `Baseline: cannot score` and trains anyway. With `--json` the baseline is a `{"type":"eval",...}` object with the fields `parseEvalLine` returns.
- **Checkpoints are atomic, per file.** The GGUF and its `.optstate` sidecar are each written to
  a temp file, and the two renames run back to back. What an interruption leaves:
  - A stop request (Ctrl+C, the stop file, or the desktop app's Cancel): a matching pair at the
    step it stopped on.
  - SIGKILL or a power loss: the last completed pair, intact. A hard kill exactly between the
    two renames can still pair the new weights with the older momentum. The sidecar records its
    step, and a resume that would load it refuses a pair from different steps before any compute.
  - A `--lora-rank` run writes no sidecar, so it leaves the GGUF alone.
  - A kill before the first checkpoint leaves nothing.
- **One run per `--out`.** `pretrain`, `finetune` and `grpo` create `<out>.lock` (pid, host, start
  time, command) before they read any data, and remove it on every exit that runs exit handlers (a
  normal end, exit 2 after a stop request, the immediate exit of a second request, and an error) and on
  SIGTERM. A second run on the same `--out` exits 1 while the first runs, and of runs started at the
  same moment exactly one trains. SIGKILL and power loss leave the file behind; the next run takes
  it over with one line when its pid is not running on this host, when it was taken before this
  machine booted, or when it cannot be read and is older than 10 seconds. A lock from another host (a
  shared or synced folder) is never taken over: stop that run, or remove the file. Readers
  (`eval-loss`, `eval-choice`, `generate`, `inspect`) ignore the lock: they read the renamed file,
  which is always complete.
- **A stop request ends a training run cleanly.** On the first request, `pretrain`,
  `finetune` and `grpo` print a line that starts with `Stop requested`, finish the current step, write a
  checkpoint, print its `[ckpt @ N]` line and exit 2. Resume with `--resume <out> --start-step N`
  and the same `--steps` (`--updates` for `grpo`, whose step is one update). `[ckpt @ N]` is written after step N, so the resume trains on from step N + 1 and ends where the uninterrupted run would have (invariant 6). A request during the first step of a new run is acted on after step 1, since a checkpoint after step 0 could not be continued: `--start-step 0` starts a new schedule. A stop that lands on the last step, or after it, finishes the run as
  usual (sample, final export, exit 0): nothing is left to resume. A second request exits at once
  and keeps the last checkpoint that was fully written. A request before training starts exits at
  once, with nothing to save.
- **Resume checks the run's record.** Every checkpoint and the final export write the run's
  schedule and provenance as `gguf_trainer.run.*` metadata, outside the llama.cpp keys
  (invariant 6). `--resume` reads it from the header before it asks for a GPU adapter:
  - no record keys (an older file or a downloaded model): one line says the file has none, that
    this is expected for such a file, and what the run does instead: a new run, or with
    `--start-step` above 0 a continuation from that step that nothing checks;
  - a recorded mode different from the command: refused before the GPU adapter for a continuation
    or an unfinished resume. Explicit `--start-step 0`, or a finished run, starts a new run in the
    current mode instead, cold, and refuses `--no-cold-optimizer` because the other mode's sidecar
    must not be imported;
  - `--start-step` > 0: a continuation, refused (exit 1) before compute if `--start-step`,
    `--steps`, `--lr` or `--aux-lr` differs, naming the flag and both values, or if the run is
    finished, pointing at `--start-step 0`;
  - no `--start-step` on an unfinished run (`run.step + 1 < run.steps`): exit 1 naming the exact
    flags that continue it, plus a line saying `--start-step 0` starts a new schedule from these
    weights;
  - explicit `--start-step 0`, or a finished run: a new run on these weights, printing the
    recorded schedule in one line for the log. A run is finished when its weights hold every
    step: the final export records `run.step == run.steps`, and a checkpoint written after the
    last step records `run.steps - 1`;
  - on a continuation, differences in `--batch`, `--seq-len`, `--lora-rank`, the data file name
    or size print one line each and continue. A recorded/current tokenizer fingerprint mismatch
    is always refused before the GPU adapter, including a same-size vocab with different merges
    or specials (invariant 1).
    A fine-tune continuation loads its `.optstate` sidecar by default; `--cold-optimizer` still
    forces a cold start, and a new fine-tune stays cold by default. `inspect` prints every record
    key and appends the continuation flags to its resume line when the run is unfinished.
- **Two ways to ask, the same meaning.** Ctrl+C (SIGINT) is one. The other works on every OS,
  Windows included, where a process cannot send another one a signal: set
  `GGUF_TRAINER_STOP_FILE=<path>` to a file that does not exist yet. Creating the file is the
  first request, and writing `now` into it is the second; the run checks it every 250 ms. A file
  already there at start counts by its time: newer than the run, it is a stop that came early
  (exit 2, nothing saved); older, it is a leftover from another run and is refused (exit 1). The desktop app gives every job a stop file in its run folder and
  stops training runs only through it: Cancel creates it, Stop now writes `now`, and quitting the
  app creates it too, after which the next launch adopts a run that is still saving. Other
  commands have nothing to save and get SIGINT, as do runs an older version of the app started.
  The app signals each job's whole process group; on Windows, which has no process groups, it
  signals the job's own process only, and a SIGINT there ends the process at once.

## Invariants

Violating any of these wastes a run. They are checked where possible; a few cannot be.

0. **An architecture is a file, not a fork.** If a model shape is missing, add `src/arch/<name>.ts`
   rather than special-casing the trainer. Everything outside `src/arch/` is architecture-agnostic
   on purpose, and a conditional there is a bug.
1. **The tokenizer freezes at step one.** Vocab and embeddings are fixed for the model's whole life.
   Every fine-tune must reuse the base's `tokenizer.json` byte for byte. A resume compares the
   current tokenizer fingerprint with the checkpoint's run record and refuses a mismatch before
   the GPU adapter, even when the vocab size is unchanged but merges or specials differ.
   `chat-corpus` aborts if the tokenizer lacks the ChatML specials; `tokenize` requires a tokenizer
   (pass `--tokenizer` or place a `.tokenizer.json` beside the output prefix) and aborts before
   training a fresh vocab when neither exists.
2. **`--resume` requires an exact architecture match.** Every field the resume gate covers must
   equal the checkpoint's. A mismatch aborts before any compute and names the flag, and
   `inspect` prints the correct flags in its resume line.
   2b. **`--lora-rank` changes what trains, not what a checkpoint is.** Adapters are folded into the
   base weights on every export and folded back out afterwards, so the GGUF is an ordinary dense
   checkpoint with the usual tensor names and resuming from it needs no adapter file and no extra
   flag. What it does change is the optimizer state, which shrinks with the trainable count
   (measured 4495 MB to 63 MB at rank 16 on a 293M qwen3), and throughput, which drops ~14% on Deno
   because each adapted projection becomes three matmuls. It trains the adapters only: embeddings,
   norms and the readout are frozen. Requires `--resume`, and neither reads nor writes an
   `.optstate` sidecar, because that file describes the full parameter set. It also DELETES one
   sitting beside `--out`, when it rewrites that checkpoint: the rewrite invalidates the sidecar,
   whose parameter count would still match well enough to be accepted.
   2c. **`--grad-rank` changes the gradient parameterization, not the checkpoint.** Each hidden
   projection is trained through an activation-fitted orthonormal basis, then lifted back into its
   dense weight; the exported GGUF has the usual dense tensors and loads in llama.cpp. The rank is
   capped to `min(out, in)` per matrix and the cap is logged. Embeddings and the readout stay frozen,
   while 1-D norm parameters remain on AdamW. A refit calibrates the basis from a forward pass and
   carries momentum into the new basis. There is no optimizer sidecar: resume cold-starts the
   projected optimizer, so the sidecar step check does not apply to it, and rewriting `--out`
   removes a stale full-run sidecar just as 2b requires.
   With `--grad-rank N`, each `[out, in]` matrix keeps for the whole run three `[N, in]` buffers
   (basis, next basis, sketch), three `[out, N]` buffers (momentum, projected gradient, diagnostic)
   and an `[out]` Adam variance. One dense scratch the size of the largest matrix is allocated once,
   for the diagnostic. On the Qwen3-0.6B shape at rank 128 that is 925 MiB plus 12 MiB, against 3360 MiB
   for the dense gradient and momentum. The refit interval does not change it.
3. **The optimizer sidecar is `<model>.gguf.optstate`.** Same directory, exact name. Missing means a
   cold optimizer, which re-warms momentum over the first few hundred steps rather than failing. A
   `--lora-rank` run neither writes one nor keeps one: see 2b. Its `OPT2` header records the run's
   global step, and a resume that loads it refuses one whose step differs from the GGUF's
   `gguf_trainer.run.step` (`gguf_trainer.grpo.step` for a `grpo` checkpoint, which has no run
   record). An `OPT1` sidecar, or a GGUF that records no step, cannot be checked: the resume prints
   one line that says so and loads it.
4. **Compute is f32.** f16 operands overflow to NaN at these sizes (it reproduced at exactly the
   same step under two different learning rates), and they buy no wall-clock: on wgpu, f16 compute
   is 0.98x on attention itself, so it is not a matter of which kernel dominates.
   `--checkpoint-precision f16` only affects stored checkpoints.
5. **Tokens seen = steps x batch x seq-len.** One epoch means `corpus_tokens / (batch * seq-len)`
   steps. The trainer prints the epoch count at startup; check it before walking away.
6. **The LR schedule is derived from `--steps`, and every checkpoint records it.** Warmup is 10%
   and cooldown 20% of the total, so resuming with a different `--steps` would reshape the schedule
   mid-run. Each checkpoint and final export writes `gguf_trainer.run.*` (`mode`, `step`, `steps`,
   `lr`, `aux_lr`, `batch`, `seq_len`, `lora_rank`, `data`, `data_bytes`, `tokenizer`, `holdout`).
   A resume refuses a different `--start-step`, `--steps`, `--lr` or `--aux-lr` before any compute
   and names both values. A continuation on raw text also refuses a different `--holdout`, since
   the held-out tail would then hold tokens the run trained on; a record without the key reads as
   no split. A mode change on a continuation or unfinished resume is also refused; an explicit
   new run uses `--start-step 0` (or a finished run without `--start-step`). Keep the flags constant
   across resumes and move `--start-step` only. Differences in `--batch`, `--seq-len`, `--lora-rank`,
   data name or size only warn; a tokenizer fingerprint mismatch is refused under invariant 1. Each
   step's windows are drawn from the global step, so with the same flags a resumed run trains on
   the batches the uninterrupted run would have, and their loss curves compare step by step. A
   checkpoint from before this rule resumes on different (still random) batches than its own run
   drew, so that comparison holds only for runs started after it. A resume from `[ckpt @ N]`
   trains from step N + 1, and logs, scores (`--eval-every`) and checkpoints at the steps the
   uninterrupted run does. With the same flags, on the same machine and adapter, it ends byte for
   byte where the uninterrupted run ends, GGUF and `.optstate` (`tests/resume-bit-exact.ts`, for
   `pretrain` and `finetune`). A checkpoint from an older version resumes the same way, from step
   N + 1. Before v3.0.0 a resume trained step N a second time, so `[ckpt @ N]` holds N + 1 steps
   only when its run was never resumed. One written after older resumes holds one step more for
   each (the step each repeated) and keeps it: its resume ends that many optimizer updates ahead
   of the uninterrupted run, not byte for byte where it ends.
7. **`--seq-len` must fit `--max-seq`,** checked before the GPU is requested, and the WebGPU buffer limit caps context through the
   logits, not attention. Attention routes on T: at `T >= 2048` the flash path allocates only a
   per-row logsumexp (`Hq x T` floats), so the `[Hq, T, T]` buffer is allocated only BELOW 2048.
   What `maxStorageBufferBindingSize` still caps is every single buffer that grows with context:
   the per-micro-batch logits `[T, vocab]` and their gradient, and the embedding-weight gradients.
   At vocab 32768 the logits are `T x 32768 x 4` bytes, so 8192 needs 1 GiB and fits an adapter
   that grants its full limit (2 GiB on Deno's wgpu); one that falls back to the WebGPU default of
   128 MiB stops at 1024. The error names the buffer.
   **`--loss-chunk N` removes the CONTEXT half of this cap**: it fuses the readout
   matmul into the loss and streams the vocab N columns at a time, so no buffer scales with
   context and vocab together. The `[vocab, hidden]` readout weight and its gradient survive
   untouched and are the next ceiling: 315 MiB each at vocab 151936 x hidden 544, but 2374 MiB
   at hidden 4096, over a 2048 MiB limit again with the flag already on. Measured on Deno (wgpu)
   on the Strix Halo: qwen3 293M at vocab 151936 and `--seq-len 4096` aborts on the dense path
   (2374 MiB against a 2048 MiB limit) and trains with `--loss-chunk 8192`. That example is
   Deno-era: on the same machine Dawn grants 4294967292 bytes (4 GiB minus 4), so a 2374 MiB
   buffer is under the limit there. The limit belongs to the adapter and the runtime, and
   `pretrain` prints the one it got at startup.
   `pretrain`, `finetune`, `eval-loss` and `eval-choice` all take the flag, so a checkpoint can be
   scored at the context it was trained at.

## Recipes

### Verify the install

```
bun install
bun cli.ts demo
```

Under a minute. Trains a tiny model on the GPU, exports f16/q8_0/q4_0, re-parses each. If this
fails, nothing else will work; if it passes, later failures are about data, flags or hardware.

### Continue pretraining a published model

The most common task. Take [Minueza-3-95M-Base](https://huggingface.co/Felladrin/Minueza-3-95M-Base)
and train it on more data.

```
# 1. Get the model, its optimizer state, and its tokenizer (--list shows the repo's .gguf files)
bun cli.ts fetch-model --repo Felladrin/Minueza-3-95M-Base --file Minueza-3-95M-Base.F32.gguf \
  --out-dir base

# 2. Find the architecture flags the checkpoint needs. If the file records an unfinished
#    run, inspect also prints the schedule flags that continue it.
bun cli.ts inspect --model base/Minueza-3-95M-Base.F32.gguf

# 3. Build a corpus (or bring your own .txt)
bun cli.ts corpus --source HuggingFaceFW/fineweb-edu:sample-10BT:text \
  --size-mb 400 --out corpus/more.txt
# A weighted list mixes datasets through the same shuffle and data card:
# bun cli.ts corpus --source a/x:default:text:0.7,b/y:python:content:0.3 \
#   --size-mb 400 --out corpus/more.txt
bun cli.ts preview --data corpus/more.txt   # read the first 20 documents before spending GPU on them

# 4. Tokenize it WITH THE MODEL'S OWN TOKENIZER, holding out the last 1% for evaluation
bun cli.ts tokenize --text corpus/more.txt --out data/more --tokenizer base/tokenizer.json \
  --holdout 1

# 5. Train, repeating the flags inspect printed. --start-step 0 asks for a new
#    schedule on these weights; a finished recorded run takes the same rule
#    without the flag, and an unfinished checkpoint prints its continuation
#    flags in inspect.
bun cli.ts pretrain --data data/more.tokens --out out/continued.gguf \
  --resume base/Minueza-3-95M-Base.F32.gguf \
  --hidden 640 --layers 12 --head-dim 64 --window 1024 --max-seq 8192 \
  --start-step 0 --steps 5000 --seq-len 2048 --batch 8 --lr 0.01 --checkpoint-every 500
```

Step 4 is the one that goes wrong. `tokenize` now requires the base tokenizer explicitly
(`--tokenizer`) or a `.tokenizer.json` already beside the output prefix, and aborts before
training a fresh vocab when neither exists. `--holdout 1` writes `data/more.tokens` to train on
and `data/more.holdout.tokens` for "Evaluate" below.

### Fine-tune a downloaded checkpoint

The corpus commands reuse the base model's vocab verbatim, and a downloaded model
carries its vocab in GGUF metadata rather than in a `.tokenizer.json`. So there is one
extra step versus continuing a model trained here:

```sh
# 1. Convert the HF checkpoint to GGUF (llama.cpp's convert_hf_to_gguf.py)
# 2. Read its shape, and write its vocab where the corpus commands can find it
mkdir -p data
bun cli.ts inspect --model base.gguf --dump-tokenizer data/base.tokenizer.json
# 3. Build the SFT corpus against THAT vocab
bun cli.ts chat-corpus --data chats.jsonl --tokenizer data/base.tokenizer.json --out data/sft
# 4. Fine-tune, repeating the architecture flags step 2 printed. They are not
#    optional: without them the config is built from defaults and the resume aborts.
bun cli.ts finetune --data data/sft.tokens --mask data/sft.mask \
  --template data/sft.template.txt --resume base.gguf --out out/tuned.gguf --steps 400 \
  --arch llama --hidden 576 --layers 30 --head-dim 64 --heads 9 --kv-heads 3 \
  --ffn-dim 1536 --max-seq 8192
```

The flags above are SmolLM2-135M's; paste whatever step 2 prints for your base, ALL of
it. `--max-seq` is compared too, so dropping it resumes against the default
`max(8192, seq-len)` and a base with a longer context (Qwen3 is 40960) aborts on the
mismatch. `--heads` is load-bearing on qwen3 for the same reason and one more: published
Qwen3 checkpoints size the attention block independently of the model width (LittleLamb-0.3B
is 16 heads of 128 over a width of 544), and without the flag there is nothing to derive the
head count from but `hidden / head-dim`, which does not divide.

The base must already carry ChatML (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) as
atomic specials; `--dump-tokenizer` says whether it does. Its other special tokens do
not have to match ours.

### Train a new base model from scratch

```
bun cli.ts corpus --size-mb 400 --parts 5 --out corpus/blend.txt
bun cli.ts preview --data corpus/blend-p1.txt
bun cli.ts pretrain --data corpus/blend-p1.txt,corpus/blend-p2.txt,corpus/blend-p3.txt,corpus/blend-p4.txt,corpus/blend-p5.txt --out out/base.gguf \
  --hidden 640 --layers 12 --steps 88000 --seq-len 2048 --batch 8 --lr 0.01 --holdout 1
```

For a raw `.txt` corpus, `pretrain` trains a tokenizer inline and writes `<corpus-stem>.tokenizer.json` and `<corpus-stem>.tokens` beside the raw input. With comma-separated parts, it reads each part separately and uses the first part's stem for those derived files.
`--holdout 1` moves the last 1% of that token stream into `<corpus-stem>.holdout.tokens` before training, so the run never sees it. A run with `--holdout` always rebuilds the stream, and a run without it rebuilds a split one (its stamp records the split), so it trains on the whole corpus and removes the held-out file it now overlaps.
The inline tokenizer has a fixed cap of 16384 tokens (smaller on a small sample) and reserves `CURRICULUM_SPECIALS`, including ChatML. Reuse that tokenizer verbatim for every later `tokenize` or `chat-corpus` run.
If you pretokenize separately, pass `--tokenizer` to `tokenize` (or place a `.tokenizer.json` beside the output prefix); `tokenize` aborts before training a fresh vocab when neither exists.
`corpus` writes a data card, `<part>.card.json`, beside each part: the sources with the license their Hub metadata declares ("unknown" when none) and the dataset's Hub `main` commit when the download started (`hubMainSha`; the download is not pinned to it), the flags, the date, and the part's bytes, SHA-256 and document count. `tokenize` writes `<prefix>.tokens.card.json` with the token and byte counts, the tokenizer hash from the `.id` stamp, a decoded sample, and each part's hash and card. It also prints, and records in the card and in `--json`, diagnostics counted while it encodes: `textBytesPerToken` (UTF-8 bytes of document text per token, EOS included, which says how well the tokenizer fits the text; the card's `bytesPerToken` is the width of one id instead), `vocabCoverage` (the share of the vocab that appears at least once), `specialCounts` (each special token's count) and `duplicateDocs` (documents that repeat an earlier one exactly). They are reported, not judged: no value warns yet. A part's path is relative to the card when the folder they share names no home folder, and its file name alone otherwise (the run manifest's rule), since a card is meant to be shared. With `--holdout`, the train file and `<prefix>.holdout.tokens` each get a card counting that file alone, diagnostics included, with `split` naming the half, the percent and whether the cut fell on a document boundary (a document the cut splits counts in both). Every rewrite of a data file drops its old card first. Raw `pretrain` and `chat-corpus` write no card yet.

### Fine-tune for chat

```
bun cli.ts chat-corpus --data HuggingFaceTB/smol-smoltalk \
  --tokenizer corpus/blend-p1.tokenizer.json --out data/chat
bun cli.ts preview --data data/chat.tokens --samples 5   # decoded through data/chat.tokenizer.json
bun cli.ts finetune --data data/chat.tokens --mask data/chat.mask \
  --template data/chat.template.txt --resume out/base.gguf --out out/instruct.gguf \
  --hidden 640 --layers 12 --steps 300 --seq-len 1024 --batch 8 --lr 0.001
```

`preview` finds `data/chat.mask` beside the tokens and wraps each span it supervises in `[[ ]]`:
the assistant replies with their `<|im_end|>`, and nothing of the prompts. Its last line gives the
supervised share of the samples shown, and a mask of another length is refused (exit 1).

Use roughly a tenth of the pretraining learning rate. SFT nudges a base model; at the pretraining
rate it overwrites it.

### Improve a model with verifiable rewards

For a task with a checkable answer (arithmetic, a final number, a label). GRPO amplifies what the
model can already sometimes do; it does not create it, so start from a base or SFT checkpoint that
answers part of the set. It needs llama.cpp's `llama-server` on `PATH` (or
`GGUF_TRAINER_LLAMA_SERVER` set to it): rollouts run there, on a GGUF exported after every update.

```
# prompts.jsonl and heldout.jsonl: one {"prompt": "...", "answer": "..."} per line
bun cli.ts grpo --resume out/instruct.gguf --out out/rl.gguf --data prompts.jsonl \
  --eval-data heldout.jsonl --template data/chat.template.txt --reward last-number \
  --updates 100 --prompts 16 --samples 8 --max-new-tokens 256
```

Each update prints a `grpo @ N` line with the reward mean and spread, the fraction of groups whose
rewards were all equal, the mean completion length, the gradient norm, the rollout parity (mean and
95th percentile of the log-prob difference between llama.cpp and this engine) and the seconds, then
`[ckpt @ N]`. `--eval-data` adds an `eval @ N` accuracy line at temperature 0. Built-in rewards
compare the row's `answer` with the last number, the last `\boxed{...}`, the whole completion, or a
substring of it; `--reward path/to/file.ts:name` loads your own
`(prompt, completion, row) => number`. Pass `--template` with the `.template.txt` that `chat-corpus`
wrote for a chat model, or the prompt goes in as raw text. Watch the `equal` column: near 1.0, every
group scores the same and nothing trains. A new run starts with a cold optimizer, like `finetune`,
and a resume with `--start-step` above 0 reads the sidecar. The default learning rate is not
measured yet (`docs/notes/post-training.md`).

### Evaluate

```
bun cli.ts eval-loss --model out/base.gguf --data corpus/blend-p1.holdout.tokens --holdout 1   # trend across checkpoints
bun cli.ts eval-choice --model out/base.gguf --task hellaswag --limit 500
bun cli.ts generate --model out/base.gguf --prompt "Once upon a time"
bun cli.ts generate --model out/instruct.gguf --chat --prompt "Who are you?"
```

`eval-loss` is the one to watch during a run: fixed seed, fixed windows, directly comparable across
checkpoints. `eval-choice` at these sizes hovers near chance (25.0), so read the trend, not the
number.

With `--json`, each prints one document. `tests/json-output.ts` snapshots the shapes, so a change
to a field fails there first:

- `eval-loss`: `model`, `step`, `data`, `windows`, `seqLen`, `holdout`, `seed`, `lossChunk`,
  `region` (`file` for `--holdout 1`, `tail` otherwise), `regionTokens` (the tokens the windows are
  drawn from), `scoredTokens` (`windows` x `seqLen` target positions; windows may overlap), `losses`
  (one per window), `loss` (their mean) and `perplexity`.
- `eval-choice`: `model`, `step`, `task`, `shots`, `limit`, `chance`, `items`, `correct`,
  `correctNorm`, `acc`, `accNorm` and `seconds`. `chance`, `acc` and `accNorm` are fractions; the
  text prints percent.
- `step` in both is the step the checkpoint recorded (`gguf_trainer.run.step`), or `null` for a
  file without a run record. `--out` is overwritten at every checkpoint, so the path alone does not
  say which one was scored.
- `tokenize`: `tokensPath`, `tokenizerPath`, `tokenizerSource`, `bytesPerToken`, `parts` (each with
  `path`, `chars`, `docs` and `tokens`), `tokenCount` (the tokens in `tokensPath`: the train part
  after `--holdout`), `chars`, `docs`, `holdout` (null, or `percent`, `path`, `tokenCount` and
  `atBoundary`) and `seconds`.

`pretrain` and `finetune --eval-every N` print that number during the run, as `[eval @ N]` lines
the app charts beside the training loss: every N steps and on the last, `eval-loss`'s 64 windows
(seed 1234) at the run's `--seq-len`, on `<data>.holdout.tokens` (whole file) when the split exists,
else on the data's last 1%. Its step is the one the file holding those weights records: the
periodic checkpoint's step, and for the last score `--steps`, as `--out` records it, one past the
last step line. It equals `eval-loss --seq-len <same>` on that f32 file (`tests/eval-every.ts`). It
scores the live weights without freezing them, since the freeze is one-way, and leaves the run
unchanged: the same losses and a byte-identical model. Each score is 64 forwards (126 ms at
hidden 128, 2 layers, seq-len 128), so keep N large next to that cost. With `--json` each score is
a `{"type":"eval",...}` object with the fields `parseEvalLine` returns.

`eval-loss`, `eval-choice` and `generate` freeze every parameter before the first forward
(`freezeForScoring`). Nothing there runs backward, and on the GPU an unfrozen parameter costs a
gradient buffer allocated per run and copied back to the host on every `sync()`: 14.8% of
`eval-loss` wall clock on a 293M checkpoint and 39.0% of `generate`'s, which syncs per token;
both were measured on Deno (wgpu).
Any new forward-only command wants the same line, in the command rather than in `greedyComplete` or
`sequenceLoss`: those are shared, and the freeze is a one-way mutation of a model the caller owns.

Hold the evaluation set out BEFORE training, or you cannot compare two checkpoints that trained for different numbers of epochs: whatever you hold out from the shorter run is training data for the longer one. `tokenize --holdout P` and raw-text `pretrain --holdout P` do it: they move the last P percent of the token stream into `<prefix>.holdout.tokens`, stamped like the train file, and the recipes above pass `--holdout 1`. Score that file with `eval-loss --holdout 1`, which reads all of it. Mind the units: the split's `--holdout` is a percent, and `eval-loss --holdout` is a fraction of its file, so `1` means 1% in one and the whole file in the other. The split moves back to a document boundary within one held-out length, so the held-out file holds between P% and 2P%; with no boundary that close it cuts a document in two. A later `tokenize` or raw `pretrain` without `--holdout` that rewrites the stream removes `<prefix>.holdout.tokens`, which would otherwise be the tail of the new training file. The split is by position and does no dedup: a document repeated in the corpus can land on both sides, so dedup the text before tokenizing (`docs/evaluation.md`, "Dedup across the split"). Without a held-out file, `eval-loss`'s default 1% tail is corpus the run has already seen.

To choose between two candidate corpora before a long run, `compare-corpora --a a.tokens --b
b.tokens --eval held.tokens --tokens 2000000 --out-dir ab` trains the Tiny shape on each through
`pretrain` with the same flags except `--data` and `--out`, then scores every kept checkpoint of
both on the same windows of `--eval`, exactly as `eval-loss --holdout 1` would. All three files need
`.id` stamps from one tokenizer, checked before the first run, and `--eval` may not be either candidate. `--tokens` is capped at 10M per
candidate: about 6 minutes each at 27.6k tok/s on an AMD rdna-3 adapter (radv) with a 298-token vocab (a large
vocab is slower, unmeasured). It prints both curves and which is lower at the cap, and writes
`compare.json`. `--out-dir` must not hold an earlier comparison.

Never pick between checkpoints on the training loss. A longer SFT run reached a lower training loss
and was the worse model on every other axis, benchmarks included (`docs/evaluation.md`,
"Picking a checkpoint").

Before trusting any absolute loss from a DOWNLOADED checkpoint, score one file with llama.cpp too.
Every suite here is a self-consistency check (GPU against the reference implementation, analytic
gradients against finite differences, export against re-import), so a forward pass that disagrees
with llama.cpp passes all of them. That is how the `llama` RoPE row order stayed wrong until a
fine-tune opened at loss 6.4 (`docs/correctness.md`). Repeated text is the sharpest probe: a correct model scores near zero perplexity on a
sentence repeated 400 times, and a model that cannot read its own context does not.

For a qualitative read, `bash scripts/eval-completions.sh out/base.gguf` runs a fixed prompt battery
through llama.cpp with a repetition penalty. `generate` is greedy by default, but
`--repeat-penalty 1.15` matches its `SAMPLE_PRESET` quality read (and `--temperature`, `--top-p`,
`--top-k`, `--seed` enable reproducible host-side sampling). A base model can loop under bare
greedy decoding and read worse than it is; keep the battery and preset fixed so checkpoints stay
comparable.

`battery --models a.gguf,b.gguf` runs a fixed prompt list over checkpoints without llama.cpp and
prints each prompt with every checkpoint's completion under it (`--json` for one document). It
refuses checkpoints that do not share a tokenizer, checked from their headers before any weights
load, and stops with exit 1 when a file's step or tokenizer differs at its turn (a training run
saved over it meanwhile). It records the sampler: greedy by default, with `--repeat-penalty 1.15`, or seeded with
`--temperature`. The default list, `src/eval/battery-rp.txt`, is the PROMPTS array of
`scripts/eval-rp-completions.sh`, and `tests/battery.ts` fails when the two differ. In the app,
tick checkpoints on a training run's page to run it; a finished battery shows as a table.

With `--chat`, `--messages` takes a JSON array of `{role, content}` turns or a path to one and must
end with a user turn; `--prompt` is a single-user-turn shorthand. The conversation renders through
the checkpoint's `tokenizer.chat_template` metadata, the `.template.txt` from `chat-corpus` passed
with `--template`, or the default ChatML template in `src/data/chat.ts` when the checkpoint carries
none. The template in use is echoed on stderr, and the desktop Chat page names it too.

`--chat --session DIR` loads the model once and answers turn files instead of one conversation:
write `DIR/turn-1.json`, then `turn-2.json` and so on, each the whole conversation so far as
`{"messages": [...], "maxTokens": N}` (`maxTokens` optional), written whole (a temp file, then a
rename). Each answer is one stdout line, `{"turn": N, "reply": "..."}`, the same text a one-shot
`--completion-only` run gives for that conversation, or `{"turn": N, "error": "..."}` for a file that
is not one. It ends with exit 0 after `--idle-seconds` without a turn, or when the
`GGUF_TRAINER_STOP_FILE` file exists, once the turns already written are answered. It writes
`DIR/answerer.json` when it starts, and refuses a folder that has one (exit 1): a second session
there would answer the old turn files again and never read a new `turn-1.json`.

### Publish

```
bun cli.ts export --model out/base.gguf --name My-Model-95M --quants f32,q8_0,q4_0 --copy-optstate
bun cli.ts inspect --model out/My-Model-95M.F32.gguf --card out/README.md --evals piqa.json
```

`--copy-optstate` puts the optimizer state beside the F32 file as `My-Model-95M.F32.gguf.optstate`,
and every export carries the source's `gguf_trainer.run.*` record, so others can continue training
from the release.

`inspect --card` writes the model card from what the files record: shape and tokenizer from the
GGUF, the run from its record, the quants beside it with measured sizes, and the data card
(`--data-card`, the `.card.json` beside the data) and `eval-loss --json` / `eval-choice --json`
results (`--evals`) when passed. It refuses a data card whose files, bytes or tokenizer differ from
the run record, and an eval that scored another file or step. A value no source holds reads "not
recorded" or "unknown", never a default.

### Share or re-run a run

Every command that writes `--out` or `--out-dir` writes `<out>.run.json` when it starts, or, when the folder of `--out` does not exist yet, when it succeeds (the command's own check for a missing folder must see it missing): the argv, the CLI (`git describe`), Bun and webgpu versions, each `.tokens` input's `.id` stamp, the seed (`--seed`, or the fixed training seeds `TRAIN_SEEDS`), and the machine (platform, OS release, and the GPU adapter once one opens). A `pretrain` or `finetune` run that ends, or stops on request after its checkpoint, adds `rate` to its entry: the `--json` result's `tokensPerSecond`, the steps it was measured over (`fromStep` up to `toStep`, not included: a stop after step N counts step N), the seconds, when it ended, and the shape and flags its speed depends on, which `--dry-run --rate-from` matches. A run whose `--resume` names its own `--out` appends an entry; a fresh run, or a `--resume` from another file (a base model, as `grpo` always takes), replaces the file; a `--dry-run` writes none; a run refused with exit 1 leaves the previous file as it was. The schedule itself stays in the GGUF run record.

It holds no absolute path, home path, environment, token, hostname or user name. Paths are relative to the run's tree root, the nearest folder holding the manifest and the run's files (`rootUp` folders above the manifest), and never contain `..`. A file that would put that root at the filesystem root or above the home folder, such as data in the home folder with the output under `/tmp`, is stored as its file name alone and listed in `external`.

```
bun cli.ts rerun --manifest out/base.gguf.run.json --root .              # the same flags again
bun cli.ts rerun --manifest out/base.gguf.run.json --export docs/measurements/base.run.json
bun cli.ts rerun --manifest docs/measurements/base.run.json --root .     # on another machine
```

`--root` names the folder the run reads and writes under; it may be left out only when every file is under the manifest's folder. A manifest can come from anyone, so `rerun` checks every comma-separated part of every value of a path-kind flag (from the command's own flag definitions) and refuses, with exit 1 and the flag named: a part that is absolute or climbs out with `..`; a part the manifest does not list in `pathFlags`, unless it is a Hugging Face dataset id (`owner/name`) naming nothing on disk; an output not listed in `pathFlags`; a stamp key outside the root; a value of a code-loading flag (marked `loadsCode` in its definition, as `grpo --reward` is) other than its built-in names, since anything else is imported and `rerun` never loads code a manifest names; and a command this CLI lacks. It also refuses when a recorded `.tokens` file's stamp does not match the file found under `--root`. For `pretrain` and `finetune`, a re-run on the same machine and adapter is bit-exact: the same GGUF and `.optstate` bytes, also when the original was stopped and resumed (`tests/eval-every.ts`, `tests/resume-bit-exact.ts`). On another machine or adapter, and for the other commands, it re-runs the same configuration without that claim: adapters can round differently. The app's Run again goes through the same manifest and the same stamp check, and falls back to the job's saved `argv.json` for runs that predate it or read a file from outside their folder.

### Run the desktop app

```
cd app
bun install                          # Electrobun's npm bootstrap and Bun's types
bunx electrobun dev                  # builds the app and opens its window
bunx electrobun build --env=stable   # the packaged app, in app/build/stable-<system>/
bun run check                        # type-checks every app file
```

Run `bun install` at the repository root first: the build copies the engine and its runtime packages
into the app (`app/scripts/stage-engine.ts`). A dev build runs the checkout's `cli.ts`; the packaged
app runs the copy inside its bundle.

The root `bun run check` covers only the app files that need no Electrobun types. Those types come
from the devkit Hutch projects into `app/.hutch/devkit`, not from `node_modules`, so the app's
`bun run check` makes it first (`electrobun prepare`) and passes on a clone that never built the app.
CI runs it on Linux and Windows, before the build.

`bun run selftest dev` (or `packaged`) in `app/` opens the app with `GGUF_TRAINER_APP_SELFTEST` set:
it drives its own window through the guides (Check my setup, a tiny model from scratch with its
dry-run checks and a shape that cannot run, the model page and Chat, Cancel and Resume, the run
page's section bar and a failed guide step, the Models page, a project's notes, a preset), clicking
what a person clicks, in a temporary workspace, then quits and prints each step's result. It needs
a GPU and a display. When the app's window has not opened within 5 minutes (a dev run builds the
app first), the run ends the app (with SIGKILL when it still runs 10 s after SIGTERM), says the
window never opened (with `DISPLAY` on Linux) and exits 1; `GGUF_TRAINER_APP_SELFTEST_START_MS`
sets that limit in ms. A run that started has 35 minutes. After a pass it removes its two temporary
folders (the script's `gguf-trainer-selftest-run-*`, with the results, and the app's
`gguf-trainer-selftest-*`, with its data and the workspace that holds every model it trained).
After a failure, or a run it ends at its time limit, it keeps both and names them on its last lines
(the app's only once the app has started the self-test, because its `start` entry carries that
path). A folder a pass cannot remove is kept, and its `kept:` line names the error; the run still
passes. `packaged` runs the app in `build/stable-*`, or the app at the path passed after it.

A run page opens with a bar of the sections the run has (Overview, Loss, Checkpoints, Side by side,
Log), which stays at the top while the page scrolls. A guide's failed step and Compare evals open
the run at its Log.

A guide with a project folder shows a Notes box for `<workspace>/<project>/notes.md`, read when the
page opens and written as given (never reformatted) when the box loses focus, after typing stops,
and when the page closes. `app/src/bun/notes.ts` takes only a plain project folder name and
refuses a project folder or `notes.md` that resolves outside the workspace.

A guide's "Save as preset" writes `<userData>/presets/<name>.json`: the recipe id, each job step's
changed values and the size step's choice, never the base model (picked, or the step that fetches
it), a step's own file, a flag an earlier step's output fills (found by running the step's
`prefill`) or a flag `inspect` locked. A path inside the old project is stored as `<project>/...`
and lands in the new project when Home starts a guide from the preset; an output path is kept only
there, with no `..` segment. Home lists every `.json` in that folder, a copied one too, after
`parsePreset` checks it against this app's recipes and CLI, and refuses the same values. A file
over 256 KB, or one that is not a regular file, is listed with why and never read.

The app adds no engine code path. Every job is `bun --no-install cli.ts <command> <flags>` in a
child process, so every invariant in this file applies to what it runs, and its guides follow the
recipes above. It runs one job that needs the GPU at a time. The self-test passes on Linux for the dev app
and the packaged build (under Xvfb). On Linux both modes run the app with HOME and the XDG folders in
the self-test's temporary folder, so these stay out of the home: the window's WebKit data and cache
(Electrobun puts them in `~/.local/share` and `~/.cache` under HOME, whatever the XDG folders say),
the GPU shader caches, and the packaged app's install. `selftest dev` points `HUTCH_HOME` at the real
`~/.hutch`, so Electrobun's toolchain is not downloaded again (the run writes only its lock and
project files there). The packaged Linux launcher
installs the app under `~/.local/share`, starts that copy in a session of its own and exits, so
`selftest packaged` follows the processes that run from the temporary folder. The Windows build
is built in CI, where its bundled engine runs, but has not been opened. macOS arm64 was verified
with v3.1.0 on a GitHub-hosted `macos-15` runner (macOS 15.8.3, an Apple M1 virtual machine with
a Metal adapter): `demo`, the suite with `GGUF_TRAINER_REQUIRE_GPU=1` (Homebrew's llama.cpp for the
GRPO checks) and both self-test modes pass there. `electrobun build` signs only the launcher binary
(the linker's ad-hoc signature, no sealed resources), which `codesign --verify` rejects and which
macOS calls damaged when it comes from a download. So the release's macOS app is signed again over
the whole bundle, and its `.dmg` is made again from it, with the build's own volume name, file
system and format:

    app="build/stable-macos-arm64/GGUF Trainer.app"
    codesign --force --deep --sign - "$app"
    codesign --verify --deep --strict --verbose=2 "$app"
    stage=$(mktemp -d)
    ditto "$app" "$stage/GGUF Trainer.app"
    ln -s /Applications "$stage/Applications"
    hdiutil create -volname "GGUF Trainer" -srcfolder "$stage" -fs APFS -format ULFO -ov \
      GGUF-Trainer-v3.1.0-macos-arm64.dmg

On the runner, `hdiutil create` failed once with `Resource busy` (one run in four); run it again
when it does. A download of that build first says "Not Opened". After Done, System Settings >
Privacy & Security says it "was blocked to protect your Mac" and shows Open Anyway, Apple's way
past it ([support.apple.com](https://support.apple.com/guide/mac-help/mh40616/15.0/mac/15.0)).
Pressing it there brought a second dialog, Open "GGUF Trainer"? (Move to Trash, Open Anyway,
Done); its Open Anyway and any password prompt were not run. What was run: removing the download
mark,

    xattr -dr com.apple.quarantine "/Applications/GGUF Trainer.app"

then `open`, which opened the app on its Home page.
When a job that ran at least a minute ends, whatever the outcome, the app shows a desktop notification
(Electrobun's `Utils.showNotification`, which runs `notify-send` on Linux) with the command, the outcome
and the file name of its `--out`. A failed job's notification adds the meaning of its row in "When
something fails" below, or its last `error:` line when no row matches. A run adopted after a restart
notifies too, as `ended`: the app is not its parent, so its exit code is unknown. The self-test and
quick queries never notify.
Its data steps (scratch Train, continue Tokenize, chat Fine-tune) offer "Look at the data first", which runs `preview` on the step's corpus as a quick query that is not recorded as a run. On chat Fine-tune that corpus has its `.mask` beside it, so the samples show the supervised spans in `[[ ]]`.

Its training steps (scratch Train, continue Train, chat Fine-tune) run the step's argv with
`--dry-run --json` after each field change, as a quick query that is not recorded as a run, and show
the checks and the plan beside Run (`app/src/bun/preflight.ts`). The app passes the newest
successful machine report as `--bench-report`, so the dry run opens no GPU adapter while a run holds
the GPU, and the manifests of its ended training runs as `--rate-from`. A FAIL turns Run off and
shows its fix; a WARN is a note. A manifest the CLI cannot read only feeds the estimate, so it is a
note too, and the estimate leaves it out. A report it cannot use would leave the buffer and memory
checks without limits, so the dry run runs again without it. With no report yet, the dry run opens
the adapter to read its limits, and the plan has the CLI's own no-ETA line. An `--out` folder the
run will create is checked at its nearest existing parent. One dry run runs at a time: a newer
request ends the older one's, and the run again without the report belongs to its own request, so it
never ends a newer one. One still going after 55 s is stopped, under the window's 60 s request
limit, and quitting the app stops the one in progress, which would otherwise outlive the app.

The continue and chat guides open on a .gguf of your own, and offer a download from a public Hugging Face model repo instead: "List the repo's .gguf files" runs `fetch-model --list --json` as a quick query that downloads nothing, and the download itself is a `fetch-model --json` job whose `model` path becomes the guide's model.

Its home page shows what this machine can train: the `bench --suite shapes --json` table (see
Hardware reality). The
app starts that job once, at first launch (never in the self-test), and it queues behind a running
GPU job like every other one; "Measure this machine" runs it again.

Its Chat page keeps the conversation per model and sends the full turn list to one
`generate --chat --session` job per model, which loads the model once and answers each turn as a
`turn-<n>.json` file in its run folder, so a long conversation does not exceed argv limits. The
session ends after `--idle-seconds` without a turn (300 by default), when the page closes, and when
another GPU job is queued: the app creates its stop file, and it answers the turns already written
before it exits 0. Cancel stops it like any job. A session's end never notifies. Its run page
offers "Chat with this model" in place of Run again and Edit and run: a session started from there
would have no page to send it turns.
It runs `inspect --json --full` to show which template is in use: the checkpoint's own
`tokenizer.chat_template` when present, otherwise the default ChatML template from `src/data/chat.ts`.

Its Models page lists every `.gguf` under the workspace folder, newest first, with each
`--keep-checkpoints` step file under its run's file. It reads each file's architecture, parameter
count and run-record step with `inspect --json` as a quick query, not a recorded run, and names the
command from the `<file>.run.json` beside it. A file `inspect` cannot read is listed with its error.

Its Compare evals page reads the `--json` result every finished `eval-loss` and `eval-choice` run
recorded (`app/src/shared/compare.ts`); it never runs an eval. One row per checkpoint file and step,
one column per eval set: the same data, holdout, windows, length, seed and region size, or the
same task, shots, limit and items. A score from other settings gets its own column, never a shared
one. A run without `--json` is listed with that reason, and the Evaluate guide passes `--json`.

## Architectures

`archs` lists what this build can train. Three today:

| `--arch`           | Shape                                                          | Compatible with                                |
| ------------------ | -------------------------------------------------------------- | ---------------------------------------------- |
| `gemma3` (default) | GQA + QK-norm, sandwich norms, GeGLU, sliding-window attention | google/gemma-3-*, Felladrin/Minueza-3-95M-Base |
| `llama`            | pre-norm GQA, SwiGLU, one RoPE base, full attention            | SmolLM2, TinyLlama, Mistral                    |
| `qwen3`            | llama plus per-head QK-RMSNorm, head size free of the width    | Qwen3-0.6B, Qwen3-1.7B                         |

Each one is a single file in `src/arch/` registered in `src/model/registry.ts`, and the CLI, the
tests and the checkpoint loader all read that registry. Architecture-specific flags are merged into
`pretrain` and `finetune`: `--window` is Gemma3-only, while `--heads` belongs to all three
architectures. Passing a flag that belongs to a different architecture is an error, not a silent
no-op. When two architectures share a flag but disagree about its default, the merged help says so
and `archs --json` has the per-architecture text.

A checkpoint records its own architecture, so `--resume` never needs `--arch`, and giving a
conflicting one fails immediately. To reproduce a specific published shape, pass its dimensions
explicitly:

```
# SmolLM2-135M's shape: 576 hidden, 30 layers, 9 heads of 64 over 3 KV heads
bun cli.ts pretrain --arch llama --data data/corpus.tokens --out out/smol.gguf \
  --hidden 576 --layers 30 --heads 9 --kv-heads 3 --head-dim 64 --ffn-dim 1536 \
  --steps 20000 --seq-len 2048 --batch 8

# Qwen3-0.6B's shape: 1024 hidden, 28 layers, 16 heads of 128 over 8 KV heads
bun cli.ts pretrain --arch qwen3 --data data/corpus.tokens --out out/q3.gguf \
  --hidden 1024 --layers 28 --heads 16 --kv-heads 8 --head-dim 128 --ffn-dim 3072 \
  --steps 20000 --seq-len 2048 --batch 8
```

Adding an architecture is one file plus one registry line, and it inherits the gradient checks and
the round-trip test automatically: docs/adding-an-architecture.md.

## When something fails

Add `--dry-run` to a `pretrain` or `finetune` command to hit these before any compute. It runs
the flag, data, tokenizer-stamp, mask and resume-gate checks the run starts with. Then it adds what
a run finds only after the GPU is requested, or hours in. Those are the corpus id scan, the resume
shape match, the buffers of invariant 7 and the resident total against the adapter's limits
(`src/train/memory-budget.ts`, the budget `bench --suite shapes` reports), and free disk for two
checkpoint pairs. It prints one `preflight <check>: PASS|WARN|FAIL|INFO` line each, with the fix
on a FAIL, and the plan: tokens, epochs, and an ETA when a measured rate is given, labeled an
estimate and naming its source. `--rate-from` takes run manifests, comma-separated: the newest
finished run in them (measured for at least 10 s, since the first step compiles the shaders; else
the one measured over the most steps) on the same adapter, with the same architecture, hidden size, layers, head
dim, vocab, parameter count, `--batch`, `--seq-len`, `--loss-chunk`, `--reclaim`, `--recompute`,
`--lora-rank` and `--grad-rank`, gives the rate, and the plan names its manifest and when it ended.
Otherwise `--bench-report` gives the rate of its row for this shape, measured at batch 1, and the
plan says why no run matched. Given `--bench-report`, the dry run opens no GPU adapter: the report's
`limits` and `memoryBytes` stand in for the adapter's, and its `adapter` (description, vendor and
architecture, which `bench --suite shapes --json` records) is the one `--rate-from` matches runs
against. A report from before that field matches no run, and the plan says to measure again. It exits 1 when any check fails, and 0 when the worst is a warning. It writes nothing, so raw
`.txt` input that is not tokenized yet is a warning and its token checks wait for the run. The
exception is a corpus too small in bytes: a byte-level token holds at least one byte, so a part of
b bytes tokenizes to at most b + 1 tokens, and a total under one training window (`--seq-len` + 1
tokens: the inputs and their next-token targets) fails. A `.tokens` file under one window fails
the data check too, and a `pretrain --inject` file under one window fails an `inject` check, which
names that file in its fix. The run counts the tokens and refuses each of them in the same words
before it asks for the GPU. With
`--json` the lines go to stderr and stdout gets one `{"type":"preflight","ok":...,"checks":[...]}`
line, failing or not, each check as `{name, status, detail, fix?}`.

| Message                                                                                                                   | Meaning                                                                                                                                                             | Fix                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--resume config mismatch (hidden: built 512 vs checkpoint 640)`                                                          | your architecture flags differ from the checkpoint                                                                                                                  | run `inspect` and copy the flags it prints                                                                                                                                                                                                                                                                                                                                                                 |
| `--resume schedule mismatch (steps: given 6000 vs checkpoint 5000)` (also `start-step`, `lr`, `aux-lr`)                   | your resume flags differ from the schedule recorded in the checkpoint                                                                                               | run `inspect` and copy its resume flags (invariant 6). For a deliberate new schedule on these weights, pass `--start-step 0` with the new `--steps`; a finished recorded run starts a new run without `--start-step`                                                                                                                                                                                       |
| `--resume <file> is an unfinished run at step N of M. Continue it with: --steps ... --start-step ...`                     | you resumed an unfinished recorded run without `--start-step`; both a continuation and a new schedule are legitimate                                                | paste the printed flags back, or pass `--start-step 0` to start a new schedule from these weights                                                                                                                                                                                                                                                                                                          |
| `--resume <file> holds all N steps of its schedule, so there is nothing to continue`                                      | the checkpoint holds every step: a final export, or a checkpoint written after the last step                                                                        | pass `--start-step 0` to start a new schedule from these weights, or resume without `--start-step`                                                                                                                                                                                                                                                                                                         |
| `--resume mode mismatch (checkpoint pretrain vs current finetune)` (or the reverse)                                       | a continuation or unfinished resume would change the recorded run mode and could import the wrong optimizer sidecar                                                 | use the recorded mode, or pass `--start-step 0` for an explicit cold new run in the current mode; `--no-cold-optimizer` is refused                                                                                                                                                                                                                                                                         |
| `--resume tokenizer mismatch (checkpoint ... vs current ...)`                                                             | the current tokenizer fingerprint differs from the checkpoint's record, even at the same vocab size                                                                 | reuse the checkpoint's tokenizer byte for byte; rebuild the data with that tokenizer (invariant 1)                                                                                                                                                                                                                                                                                                         |
| `another run (pid 4242, started 2026-12-13 14:02) is writing <out>` (or `another run on <host> ...`)                      | a run on this `--out` is still running, here or on another host                                                                                                     | stop it first, or pick another `--out`. A run on another host cannot be checked from here: remove `<out>.lock` only once that run is gone                                                                                                                                                                                                                                                                  |
| `<file>.optstate is from step 4500 and <file> is from step 5000`                                                          | the sidecar beside the checkpoint was written at another step (a hard kill between the two renames, or a sidecar moved by hand)                                     | restore the sidecar that was written with this GGUF, or pass `--cold-optimizer` to continue with fresh momentum                                                                                                                                                                                                                                                                                            |
| `no sibling tokenizer <prefix>.tokenizer.json`                                                                            | `pretrain` got a `.tokens` file with no tokenizer next to it                                                                                                        | keep the pair together, or re-run `tokenize`                                                                                                                                                                                                                                                                                                                                                               |
| `does not encode [...] atomically`                                                                                        | fine-tuning a base whose vocab has no ChatML tokens                                                                                                                 | the base tokenizer must already carry ChatML in its specials list; raw-text `pretrain` reserves CURRICULUM_SPECIALS inline                                                                                                                                                                                                                                                                                 |
| `mask <path> has N tokens, corpus has M`, or `<path> is N bytes, not a whole number of B-byte tokens`                     | `.mask` and `.tokens` are from different `chat-corpus` runs, or the `.mask` was cut short                                                                           | rebuild both together                                                                                                                                                                                                                                                                                                                                                                                      |
| `mask supervises nothing`                                                                                                 | the template rendered no assistant turns                                                                                                                            | check the dataset actually has `assistant` roles                                                                                                                                                                                                                                                                                                                                                           |
| `no GPU adapter found, and <command> needs one`                                                                           | the machine has no usable GPU adapter                                                                                                                               | there is no CPU execution path, by decision rather than omission. For training on a CPU, use `transformers` with `peft`: readme.md, "If you only have a CPU"                                                                                                                                                                                                                                               |
| `parity probe failed`                                                                                                     | the backend disagrees with the reference at init                                                                                                                    | a real bug; stop and report it, do not train through it                                                                                                                                                                                                                                                                                                                                                    |
| `error: could not load the WebGPU runtime (dawn.node): <reason>`                                                          | the native WebGPU addon did not load: for example, the Vulkan loader is missing on Linux, or the `webgpu` package does not ship a build for this platform           | run `bun install`, check that the `webgpu` package ships a build for your platform, and on Linux install the Vulkan loader. A `no GPU adapter found` line follows it. Commands that need no GPU (`help`, `inspect`, `tokenize`, `preview`, `archs`) still work, because dawn.node loads only when a command asks for an adapter                                                                            |
| `bindings I and J are the same buffer and K is read_write`, or `binding N is bound but no ... was parsed`                 | a kernel binds one buffer twice with a writable slot, which WebGPU section 14.1 forbids (`WritableBindingAliasError`), or a binding's access mode is unreadable     | a bug in the code, not in your data or flags: stop and report it. `docs/correctness.md`, "Device behaviour the suite pins"                                                                                                                                                                                                                                                                                 |
| NaN loss partway into a run                                                                                               | f16 overflow, or a learning rate above 0.01                                                                                                                         | keep compute f32; `--lr 0.01` is the proven ceiling, 0.02 diverged                                                                                                                                                                                                                                                                                                                                         |
| a loss far worse than the checkpoint deserves, on a model that still generates readable text                              | this engine and llama.cpp disagree about the forward pass                                                                                                           | score one file with both before blaming the corpus: `docs/correctness.md`, "The four instruments"                                                                                                                                                                                                                                                                                                          |
| OOM at long context                                                                                                       | the activation pool, ~2.3 MB per token in flight                                                                                                                    | add `--recompute` first (activations ~12.1 GB to ~0.8 GB measured alongside `--reclaim`, not instead of it; faster on this host-bound step on Deno, expect the textbook ~30% slower on a GPU-bound one), then `--reclaim`, then lower `--seq-len` or `--batch`                                                                                                                                             |
| OOM because a full fine-tune does not fit                                                                                 | persistent dense gradients and momentum for every hidden matrix                                                                                                     | try `--grad-rank N`: 937 MiB of optimizer state instead of 3360 MiB on the Qwen3-0.6B shape at `N` 128 (what it keeps is in invariant 2c). It scales with `N`, so lower `N` if it still does not fit; `--grad-refit-every` does not change memory                                                                                                                                                          |
| `GPU storage buffer of N MiB exceeds this device's limit`                                                                 | a `[seq-len, vocab]` logits buffer past `maxStorageBufferBindingSize`                                                                                               | `--loss-chunk 8192`, taken by `pretrain`, `finetune`, `eval-loss` and `eval-choice`; `generate` still builds dense logits                                                                                                                                                                                                                                                                                  |
| `an item's stem rendered to nothing` / `an item's choice rendered to nothing`                                             | an `eval-choice` task's render produced an empty half for some item                                                                                                 | a dataset or render bug, not a model one: the pair is printed. Raised before the first forward rather than hours into the run: `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                                                                       |
| `a choice takes N tokens and needs one more of context`, `a choice rendered to 0 tokens`, `the stem rendered to 0 tokens` | an `eval-choice` option, or the stem it follows, cannot be scored in this model's context                                                                           | for the first, score a checkpoint with a longer context; `--shots` does not reach it, the preamble is trimmed from the left and only the choice itself has to fit. The two zero-token messages are a render or dataset problem, not a context one: `docs/correctness.md`, "Numerical forms that hide a defect"                                                                                             |
| `GGUF tensor "X" has dims [...], but this model wants [...]`                                                              | the checkpoint's stored tensor dims disagree with the shape its metadata implies                                                                                    | for a file this repo wrote, corruption: re-export it. For a foreign one, check the keys defaulted when absent, since a wrong default changes the shape allocated: `attention.key_length` falls back to `embedding_length / head_count` and `vocab_size` to the token list's length. llama.cpp's `check_tensor_dims` refuses the same mismatch: `docs/correctness.md`, "Numerical forms that hide a defect" |
| `dequantize: N elements of ggml type T need B bytes, got C`                                                               | a truncated or mis-offset tensor in the file                                                                                                                        | re-download or re-export the checkpoint. q4_0 used to decode the missing bytes as a plausible -8 x scale rather than failing: `docs/correctness.md`, "Numerical forms that hide a defect"                                                                                                                                                                                                                  |
| `<file>: token N at position M is outside [0,V)`                                                                          | the `.tokens` file was built with a different vocab than the checkpoint, or with a different id width                                                               | retokenize the corpus with the checkpoint's own tokenizer; invariant 1. This is the same mistake the runtime id and target rows further down catch, found when the file opens rather than on the window that holds it. The stamp rows between them catch the half of that mistake no range check can see: `docs/correctness.md`, "Catch it when the file opens"                                            |
| `<file> was tokenized with a different tokenizer: vocab A against the current B`                                          | a `.tokens` file survived a tokenizer change: `pretrain` reuses an existing one, and `sharedTokenizer` retrains the vocab whenever the `.tokenizer.json` is missing | delete the `.tokens` and let the run rebuild it, or point `--data` at a matching file. The row above cannot catch this: a stale file's ids are all legal ids. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                                        |
| `<file> was tokenized with a different tokenizer: the same V tokens but different merges or specials`                     | same as above, in the case a vocab-size check misses entirely: the vocab is the same size and retokenizes the corpus differently                                    | as above; the stamp hashes the whole exported tokenizer, not its size. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                                                                                                                               |
| `<file> was written A bytes per token and is about to be read as B`                                                       | the vocab crossed the u16 ceiling in one direction or the other, so `tokenBytes` picks a different width than the file was written with                             | as above. `diskTokenSource`'s size check is only `% bytesPerToken`, so a 4-byte file read as 2-byte passes it, doubles the count and splits each id into a low and a high half. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                      |
| `<file>.id is not readable JSON`                                                                                          | the stamp beside a `.tokens` file was truncated or hand-edited                                                                                                      | delete the `.id` and rebuild the `.tokens`; an unreadable stamp is refused rather than treated as absent. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                                                                                            |
| `Tokenizer match: <file> predates the .id stamp, so it cannot be checked`                                                 | the `.tokens` file was written before the stamp existed                                                                                                             | not an error: the run proceeds. Rebuild the file to get the check. Every file written from here on is stamped; the ones already on disk are as unguarded as they were. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                               |
| `Token file: <file> predates the .id stamp, so its id width cannot be checked against this checkpoint`                    | the same, from `eval-loss`, which checks the id width and not the tokenizer                                                                                         | not an error: the run proceeds. `eval-loss` has no tokenizer it can compare, since a GGUF-derived export is not guaranteed equal to a json-derived one. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                                                                                              |
| `<file> is N bytes and its stamp was written for M`                                                                       | something rewrote or truncated the `.tokens` without restamping it                                                                                                  | rebuild both. Every writer here drops the stamp before writing, so this means the file changed by some other route: an external truncation, an interrupted copy, a restore from backup, or an `.id` moved beside a different file. `docs/correctness.md`, "Catch it when the file opens"                                                                                                                   |
| `cannot read data card <file>.card.json`                                                                                  | the card beside a corpus part was truncated or hand-edited; `tokenize` reads the parts' cards before encoding                                                       | fix it, or remove it so the token card records the part with `card: null`; rerunning `corpus` writes it again                                                                                                                                                                                                                                                                                              |
| `cannot read the Hub metadata of <id> for its data card`                                                                  | `corpus` reads each dataset's license and main commit before downloading, and the Hub did not answer                                                                | check the dataset id and the network; nothing was downloaded yet, so rerun when the Hub answers                                                                                                                                                                                                                                                                                                            |
| `cannot list the data files of <id> [<config>/<split>]`                                                                   | `corpus` lists every source's data files before downloading, and the Datasets Server or the Hub refused the listing, or did not answer it                           | pick another dataset; nothing was downloaded yet. A 501 that says "Dataset scripts are no longer supported" is a dataset that ships a loading script, which the Datasets Server no longer converts to Parquet                                                                                                                                                                                              |
| `id N at position M is not an integer in [0,V)`                                                                           | the `.tokens` file was built with a different vocab than the checkpoint, caught on the input side                                                                   | retokenize the corpus with the checkpoint's own tokenizer; invariant 1. This fires one step before the target check, since the inputs reach the embedding table first. Before it, the reference returned a NaN row and the GPU a row of zeros: `docs/correctness.md`, "Validate above the backend dispatch"                                                                                                |
| `teacher id N at slot J of row T is not an integer in [0,V)`                                                              | the KL-anchor teacher file was built against a different vocab than the checkpoint                                                                                  | rebuild the teacher logits with the checkpoint's own tokenizer. Before this check the reference refused and the GPU did not: `docs/correctness.md`, "Validate above the backend dispatch"                                                                                                                                                                                                                  |
| `target N at position M is not -1 (ignore) or an integer in [0,V)`                                                        | the `.tokens` file was built with a different vocab than the checkpoint                                                                                             | retokenize the corpus with the checkpoint's own tokenizer; invariant 1. Before this check both backends read the next row's logits and reported a plausible loss rather than stopping: `docs/correctness.md`, "Validate above the backend dispatch"                                                                                                                                                        |
| `rollout parity failed: mean absolute log-prob difference A, p95 B`                                                       | `grpo`: llama.cpp and this engine disagree about the probability of the tokens llama.cpp sampled                                                                    | a different chat template between the prompt and the export, a tokenizer mismatch, or a forward that disagrees with llama.cpp. The message names the first prompt row that disagrees; score that checkpoint with both before training through it: `docs/correctness.md`, "The four instruments"                                                                                                            |
| `only N of M updates had a usable reward signal: check the reward and the task`                                           | `grpo`: every group in `--max-rounds` rounds scored all equal, so there was nothing to learn                                                                        | the model cannot yet answer any of the prompts, or the reward never fires. Check `--reward` against a few rows by hand; with `--zero-on-truncation` on, a model that never stops inside `--max-new-tokens` scores 0 everywhere, so raise it or start from a checkpoint that ends its answers                                                                                                               |
| `cannot find llama-server`                                                                                                | `grpo` runs its rollouts in llama.cpp's server and could not find it                                                                                                | install llama.cpp, or set `GGUF_TRAINER_LLAMA_SERVER` to the binary's path                                                                                                                                                                                                                                                                                                                                 |
| `reward <spec> returned X for row ...; a reward must be a finite number`, or `row has no usable answer field`             | `grpo`: a custom reward returned NaN, Infinity or a non-number, or a built-in found no `answer` in the row                                                          | fix the reward or the data; the row is printed                                                                                                                                                                                                                                                                                                                                                             |
| an export that never finishes, and a disk filling up                                                                      | fixed: `writeFileSync` wrote without bound past 2^31 bytes on Deno 2.9.1                                                                                            | `writeFileBytes` chunks under that now; an f32 GGUF crosses it at ~537M params. Under Bun a typed array also stops at 2^32 bytes, so checkpoints and optimizer sidecars are written and read in pieces and no single buffer reaches that size: `docs/correctness.md`, "Writing a large file"                                                                                                               |

## Hardware reality

Measured on Deno (wgpu), before the move to Bun, on one AMD Strix Halo APU (128 GB unified
memory), f32. The two paragraphs after the table are Deno numbers too.

| Model | Shape              | Throughput                              | Peak GPU |
| ----- | ------------------ | --------------------------------------- | -------- |
| 94.7M | batch 8 x seq 2048 | 1588 tokens/s                           | 39.3 GB  |
| 94.7M | batch 8 x seq 2048 | 903 tokens/s (pre-2026-08-18 kernels)   | 39.3 GB  |
| 94.7M | batch 8 x seq 1024 | ~1050 tokens/s (pre-2026-08-18 kernels) | 28.9 GB  |

The 2026-08-18 kernel rewrite vectorized attention, GEMM and cross-entropy: 903 -> 1588 tok/s on
Strix (1.76x) and 2.40x on an M1 Max. 1588 is the SUSTAINED rate inside a real run; the same shape
measured 2651 tok/s over 150 steps on an idle GPU, and that 1.7x gap is not yet attributed (see
`docs/performance.md`, "Where the step goes"). Run `bench` on the machine in front of you before planning around
any of these.

`bench --suite shapes` does that for whole training shapes: the app's Tiny and 95M recipes, the 95M
shape at 8192 context and a 411M shape, plus a custom cell from `--hidden`, `--layers` and the other
shape flags. Each cell trains a few steps at batch 1 and reports the measured rate and peak memory,
then a verdict for its own batch (fits, tight or does not fit, with the buffer or total that binds)
from `src/train/memory-budget.ts`, the one memory budget for a shape, fed those numbers and the
adapter's limits. A cell whose estimate is over an adapter limit, or over half the free memory, is
not measured. On the Strix Halo with no other GPU process at start or end (2026-12-22): 95M at seq 2048 trained at 2440 tok/s at batch 1
with 6.5 GiB peak, and 411M at 501 tok/s; the 411M verdict at batch 8 was does not fit (127.9 GiB).

The published model was trained on the pre-rewrite kernels, so its 1.95B tokens cost about 25 days
of wall clock; at 1588 tok/s the same run is about 14.
Plan in those units: a "quick experiment" is 100M tokens and a day. This is not a CUDA cluster and
no flag makes it one. Sub-100M models are the honest target.

The first numbers on Bun with Dawn, against Deno with wgpu. On the Strix Halo: 94.7M at batch 8 x
seq 2048, 60 steps per arm, the arms alternating, the rate read at step 59. Other processes shared
the GPU during both pairs, so these numbers are contaminated:

| Pair | Deno (wgpu) | Bun (Dawn) |
| ---- | ----------- | ---------- |
| 1    | 0.061 st/s  | 0.185 st/s |
| 2    | 0.070 st/s  | 0.088 st/s |

The loss was the same to four decimals at all 60 steps, in both pairs. The sustained gain on an
idle Strix GPU is not measured yet.

On the M1 Max (32 GB): 94.7M at batch 8 x seq 2048, 25 steps, one pair of arms, on an idle GPU (no
other GPU process). Each rate is from the run's own `Training: ... tok/s` summary line:

| Runtime     | Throughput | Peak GPU |
| ----------- | ---------- | -------- |
| Deno (wgpu) | 192 tok/s  | 39278 MB |
| Bun (Dawn)  | 181 tok/s  | 39278 MB |

The peak is more than the machine's 32 GB in both arms, so both were memory-bound, and this is not
a kernel comparison. The loss at step 0 was the same in both (10.4074), and the largest difference
over the 25 steps was 0.0002.

Per kernel, `bench` wall time, Bun with Dawn against Deno with wgpu (above 1.00x, Bun is faster).
The M1 Max column is the minimum over two alternating runs. The Strix Halo column was measured on a
GPU shared with other processes, so it is contaminated too:

| Kernel          | M1 Max | Strix Halo (shared GPU) |
| --------------- | -----: | ----------------------: |
| attention-swa   |  1.09x |                   0.72x |
| attention-dense |  1.08x |                   0.63x |
| gemm-qkv        |  3.33x |                   1.01x |
| gemm-ffn-up     |  2.52x |                   0.83x |
| gemm-readout    |  1.56x |                   1.40x |
| cross-entropy   |  1.36x |                   2.08x |
| rmsnorm         |  5.68x |                   1.44x |

The runtime is Bun, and WebGPU comes from dawn.node, the Dawn team's native addon in the `webgpu`
npm package. `bun install` fetches it. `src/cli/gpu.ts` loads it the first time a command asks for
a GPU adapter, so a command that needs no GPU never loads it. Bun is the only runtime this repo
supports. Until November 2026 it was Deno, which ships WebGPU natively (wgpu). On 2026-10-09 the
Deno team announced one more year of bug-fix releases for the runtime and then the end of its
development ([deno.com](https://deno.com/blog/cloudflare)), so the repo moved.

## Repository map

```
cli.ts              the only entry point
app/                the desktop app (Electrobun): a window that runs the CLI, one child per job
src/cli/            flag parsing, help, the command registry, the dawn.node loader
src/commands/       one module per subcommand; the CLI is the only caller
src/model/          autograd, the architecture contract, the registry
src/arch/           one file per architecture: config, forward, GGUF names
src/backend/        WebGPU: WGSL kernels, device-resident training loop, GPU optimizers
src/train/          optimizers (Muon, AdamW), LR schedule, the trainer loop
src/gguf/           GGUF reader and writer, quantizers
src/export/         model to GGUF, GGUF back to model
src/tokenizer/      byte-level BPE
src/data/           token files, chat templates, HF dataset fetching and parsing, HF model download
tests/              gradcheck (finite differences), gpu-parity (kernels vs the reference), pure-logic checks
docs/               design, performance, correctness, evaluation, how to add an architecture
docs/notes/         point-in-time records of the Minueza-3 run, kept as evidence
scripts/            the eval batteries and corpus builders, plus the historical Minueza-3 run scripts
```

## Already measured and rejected

Before optimizing a kernel, read the ruled-out table in `docs/performance.md`. It records what was tried, measured (on Deno with wgpu) and abandoned, with the numbers: f16 compute (0.98x), f16 storage
for Q/K/V (1.02-1.06x), split-K attention (0.4-0.7x), QT query-register tiling (0.80-0.94x at QT=2, 0.48-0.68x at QT=3), a
larger GEMM tile (0.93x on an idle GPU), lazy host tensor storage (removes 98.9% of host allocation,
moves throughput <1%), and why WMMA, subgroup matrices and bf16 are not reachable from WGSL here.
Each of those cost hours to establish. Re-deriving one is the most common way to waste a day in this
repo.

## Rules for changing this code

- Any new autograd op needs a finite-difference gradient check in `tests/gradcheck.ts`, and any new
  WGSL kernel needs a parity check in `tests/gpu-parity.ts`. A kernel that declares
  `var<workgroup>` storage also needs an entry in `tests/kernel-limits.ts`, which asserts the
  emitted WGSL stays under WebGPU's 16 KiB portable floor: no runtime here validates that limit, so
  nothing else will tell you. `bun run test` must pass; it type-checks the tree first
  (`bun run check`) because `bun` runs a file without type-checking it. Then
  `scripts/run-tests.ts` runs every `.ts` (not `.d.ts`) in `tests/` outside `tests/fixtures/`, in name order,
  each with `--no-install`, and stops at the first that fails: a new test file needs no list
  entry, and a helper that is not a test goes in `src/` or `tests/fixtures/`. `bun run fmt:check` and
  `bun run lint` must pass too. CI runs all three on Linux and Windows. Two environment
  variables change the suite: `GGUF_TRAINER_REQUIRE_GPU=1` turns the GPU suites' no-adapter SKIP
  into a FAIL (and the `grpo` suite's missing-`llama-server` SKIP too, so that mode needs llama.cpp
  installed), and `GGUF_TRAINER_BIG_IO=1` adds the file tests past 4 GiB (`docs/correctness.md`).
- The engine stays dependency-free: two npm packages belong to data fetching and chat templating,
  and the third, `webgpu`, is imported only by `src/cli/gpu.ts`. None of them may reach
  `src/model/`, `src/arch/`, `src/train/`, `src/gguf/`, `src/tokenizer/`, `src/export/` or
  `src/backend/`.
- The `gemma3` tensor names and metadata keys are a contract with llama.cpp. Changing them breaks
  every published checkpoint.
- New workflows are subcommands in `src/commands/`, registered in `src/cli/registry.ts`. Do not add
  loose scripts; a workflow that is not in `help` does not exist.
- Every flag carries its own `describe` string. That text is the documentation, for people and for
  `help --json` alike.
