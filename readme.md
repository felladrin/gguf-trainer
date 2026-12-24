# Felladrin's GGUF Trainer

Train a language model from scratch, in TypeScript, straight to GGUF.

![The desktop app continues training Minueza-3-95M-Base on a text file: it downloads the model, tokenizes the text, trains for 50 steps while the loss chart draws, then shows a sample of the text the model writes.](docs/media/app-demo.gif)

What you can do with it:

- Train a new model from raw text, or continue training a published GGUF on your own text.
- Fine-tune a base model for chat, score it on held-out text and on benchmarks (ARC, HellaSwag, PIQA), and talk to it.
- Load every checkpoint in [llama.cpp](https://github.com/ggml-org/llama.cpp) as it is: the weights live in a GGUF file from the first step to the last.
- Work from the CLI, or from the desktop app above, which runs the same commands and shows the command line of each step.

This one is for web developers: the whole trainer is WGSL compute shaders (forward and backward) on WebGPU, so the same code runs on AMD, Apple Silicon and NVIDIA. It runs on [Bun](https://bun.com).

I trained [Minueza-3-95M-Base](https://huggingface.co/Felladrin/Minueza-3-95M-Base) with it: 94.7M parameters, 1.95B tokens, one APU.

## Requirements

Bun (CI uses 1.5.0), and one install step: `bun install`. Bun has no WebGPU of its own, so that step fetches it as a native addon: dawn.node, from the [`webgpu`](https://github.com/dawn-gpu/node-webgpu) npm package, built by the Dawn team. On Linux, dawn.node also needs the Vulkan loader. There's no build step.

Looking for the version that runs on Deno? It's [v1.0.0](https://github.com/felladrin/gguf-trainer/releases/tag/v1.0.0), the code that trained Minueza-3.

**A GPU adapter.** Every command that computes needs one, and there's no CPU fallback. If a CPU is all you have, check [If you only have a CPU](#if-you-only-have-a-cpu) below.

Memory scales with `seq-len x batch`, which at real shapes means tens of GB. Three flags change that trade, all measured on Deno (wgpu) before the move to Bun, in [docs/performance.md](docs/performance.md):

| flag            | what it does                                                      | measured                                                   |
| :-------------- | :---------------------------------------------------------------- | :--------------------------------------------------------- |
| `--recompute`   | replays each layer in backward instead of storing its activations | 4.6x less pool, and faster here rather than slower         |
| `--lora-rank N` | freezes the base, trains rank-N adapters, merges them on export   | optimizer state 4495 MB to 63 MB, for ~14% less throughput |
| `--reclaim`     | frees each micro-batch's activations as it goes                   | 39.3 GB to 7.0 GB peak, for 23% less throughput            |

## Quickstart

```sh
bun install         # the dependencies, including the native WebGPU addon
bun cli.ts demo     # trains a tiny model on the GPU, exports 3 GGUFs, verifies them
bun cli.ts help     # every command
```

`bun install` ends with `Blocked 1 postinstall`, and that's expected. It's the `webgpu` package's script: on macOS it removes the quarantine flag (`com.apple.quarantine`) from `dawn.node` when the file has one, and on Linux and Windows it does nothing.

To continue training a published model on your own text (`data/your.txt`):

```sh
bun cli.ts fetch-model --repo Felladrin/Minueza-3-95M-Base --file Minueza-3-95M-Base.F32.gguf --out-dir base
bun cli.ts inspect --model base/Minueza-3-95M-Base.F32.gguf
mkdir -p data out
cat agents.md docs/*.md > data/your.txt   # a sample to try it with (this repo's docs), or put your own text there
bun cli.ts tokenize --text data/your.txt --tokenizer base/tokenizer.json --out data/your
bun cli.ts pretrain --data data/your.tokens --out out/continued.gguf \
  --resume base/Minueza-3-95M-Base.F32.gguf \
  --hidden 640 --layers 12 --steps 5000 --seq-len 2048 --batch 8
```

The sample is about 43K tokens, so 5000 steps go over it about 1900 times. It's also too small for the held-out score (1% of it is shorter than one 2048-token window), so `pretrain` prints `Baseline: cannot score` and trains on. Stop it whenever you like with Ctrl+C: it finishes the current step and writes a checkpoint first.

## Desktop app

A window over the same CLI, with step-by-step guides for the common workflows (the recipes in [agents.md](agents.md)): check your setup, train a new model, continue training, fine-tune for chat, evaluate, and publish. Every step shows the exact command line it runs, and an "Advanced" list has a form for every command. The Chat page keeps the conversation in the session, sends every turn to one `generate --chat --session` job per model that keeps the model loaded while the page is open, and shows whether the checkpoint's own template or the default ChatML template is in use.

To run it from a checkout, after the `bun install` above:

```sh
cd app
bun install                          # Electrobun's npm bootstrap and Bun's types
bunx electrobun dev                  # builds the app and opens its window
bunx electrobun build --env=stable   # the packaged app, in app/build/stable-<system>/
```

The first `bunx electrobun` downloads Electrobun's toolchain into `~/.hutch`. The build writes the app to `app/build/stable-linux-x64/`, `stable-win-x64/` or `stable-macos-arm64/`, and its installer to `app/artifacts/` (a `.dmg` on macOS).

Its limits, for now. On Linux, the app's self-test (`bun run selftest dev` and `packaged` in `app/`) passes for the dev app and the packaged build, headless under Xvfb with WebKitGTK. The packaged Linux app installs itself under `~/.local/share` the first time it opens, with a shortcut in the applications menu, and one on the Desktop when `~/Desktop` exists. The Windows build is made in CI, where its bundled engine runs, but it has not been opened yet. macOS arm64 was verified with v3.1.0 on a GitHub-hosted Apple Silicon runner (macOS 15.8.3, an Apple M1 virtual machine with its Metal GPU): the CLI's checks and both self-tests pass there, and that runner builds the release's disk image. The checks on pull requests still leave macOS out. The packaged app is not signed with a developer certificate: on macOS it has an ad-hoc signature, with no Developer ID and no notarization, so its first open says "Not Opened", and after Done, System Settings > Privacy & Security shows Open Anyway, Apple's way past it ([support.apple.com](https://support.apple.com/guide/mac-help/mh40616/15.0/mac/15.0)). On the runner, clicking it brought a second dialog, Open "GGUF Trainer"?, with Move to Trash, Open Anyway and Done; its Open Anyway and any password prompt were not tried. What opened the app there: `xattr -dr com.apple.quarantine "/Applications/GGUF Trainer.app"` in Terminal (it removes the download mark), then opening the app again. The app does not train in its own process: each job is a CLI child process (`bun --no-install cli.ts <command> <flags>`), so a crash or an out-of-memory error ends that job and nothing else, and only one job that needs the GPU runs at a time.

## Base models to fine-tune

Any published checkpoint works as a starting point if it clears two gates.

**It has to convert to one of the three architectures.** `inspect` reads `general.architecture` out of the GGUF and looks it up in the registry, so `gemma3`, `llama` and `qwen3` load, and nothing else does. The name on the model card isn't a guide: Qwen2 and Qwen2.5 convert to a `qwen2` arch, and SmolLM3 converts to `smollm3`, so neither loads here (even though Qwen3 and SmolLM2 both do).

**For chat or roleplay fine-tuning, it also needs ChatML in its vocab.** `chat-corpus` stops unless `<|im_start|>`, `<|im_end|>` and `<|endoftext|>` each encode as a single token. A base without them is still fine for continued pretraining with `pretrain --resume`; it just can't go through the SFT path.

Verified against the Hugging Face API on 2026-08-25, smallest first. All Apache-2.0, none gated.

| Model                                                                               | `--arch` | Params | Chat fine-tune | Good for                                                                                        |
| :---------------------------------------------------------------------------------- | :------- | -----: | :------------- | :---------------------------------------------------------------------------------------------- |
| [Minueza-3-95M-Base](https://huggingface.co/Felladrin/Minueza-3-95M-Base)           | `gemma3` |  94.7M | yes            | the fastest loop, and no conversion step (it ships as GGUF, with its optimizer state beside it) |
| [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)                   | `llama`  |   135M | yes            | the best-trained tiny base, and the shape measured here at 424 tokens/s on Deno (wgpu)          |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | `llama`  |   135M | yes            | same weights and vocab, already following turns, so SFT teaches a voice instead of the format   |
| [LittleLamb](https://huggingface.co/MultiverseComputingCAI/LittleLamb)              | `qwen3`  |   293M | yes            | the small `qwen3` option, heavily trained for its size                                          |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)                   | `llama`  |   362M | yes            | the step up when 135M stops improving, and still an overnight run                               |
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base)                      | `qwen3`  |   596M | yes            | an untouched base that already carries ChatML, near the practical size ceiling                  |

Three models went end to end with this repo, one per architecture: [Minueza-3-95M-RP](https://huggingface.co/Felladrin/Minueza-3-95M-RP) from Minueza-3-95M-Base (`gemma3`), [LittleLamb-293M-RP](https://huggingface.co/Felladrin/LittleLamb-293M-RP) from LittleLamb (`qwen3`), and [SmolLM2-135M-Heretic-RP](https://huggingface.co/Felladrin/SmolLM2-135M-Heretic-RP) from an abliterated fork of SmolLM2-135M-Instruct (`llama`).

What rules a model out, in the order worth checking. **Architecture** first, since it's the only fatal one, and the name misleads: OLMo 2 converts to `olmo2`, Granite 4 to `granitehybrid`, StableLM 2 to `stablelm`, LFM2 to `lfm2`, Pythia to `gptneox`. Then **access and license**: Google's Gemma 3 checkpoints are genuine `gemma3` and would otherwise fit, but they need an access request and carry the Gemma license, and StableLM 2 and LFM2 attach commercial conditions. Then **size**, since much past 1B stops being practical on one consumer GPU.

Checking one that's not listed takes a single command. Convert it with llama.cpp's `convert_hf_to_gguf.py`, then:

```sh
mkdir -p data
bun cli.ts inspect --model your-base.gguf --dump-tokenizer data/your-base.tokenizer.json
```

That prints the architecture, the exact `--resume` flags the checkpoint needs, and whether the vocab can drive `chat-corpus`.

## Commands

|                               |                                                                                                                  |
| :---------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| `corpus`                      | download and shuffle a pretraining corpus from Hugging Face, with a data card per part                           |
| `fetch-model`                 | download a GGUF from a public Hugging Face model repo, with its `.optstate` and `tokenizer.json`                 |
| `preview`                     | print the first documents of a text or `.tokens` corpus, to read before training on it                           |
| `tokenize`                    | text corpus to binary token stream with an existing tokenizer, plus its data card and an optional held-out tail  |
| `chat-corpus`                 | chat dataset to SFT tokens, plus an assistant-only loss mask                                                     |
| `compare-corpora`             | a short run on each of two corpora, to pick one by held-out loss                                                 |
| `pretrain`                    | train a base model, or continue one with `--resume`                                                              |
| `finetune`                    | fine-tune on chat data, supervising only the assistant turns                                                     |
| `grpo`                        | improve a checkpoint with rollouts scored by verifiable rewards                                                  |
| `rerun`                       | run a job again from its `<out>.run.json` manifest, or export the manifest to share                              |
| `eval-loss`                   | held-out validation loss on fixed windows                                                                        |
| `eval-choice`                 | ARC-Challenge / ARC-Easy / HellaSwag / PIQA / perplexity                                                         |
| `generate`                    | completion or chat without llama.cpp, greedy by default with optional seeded sampling                            |
| `battery`                     | the same prompt list over several checkpoints, side by side                                                      |
| `inspect`                     | a GGUF's metadata, shape, and the flags needed to resume it                                                      |
| `export`                      | re-export under a release name, with quants                                                                      |
| `archs`                       | list the architectures this build can train                                                                      |
| `bench`                       | time kernels before and after a change; `--suite shapes` reports what this machine can train                     |
| `demo`                        | the install check                                                                                                |
| `style-seed`, `style-restyle` | optional: build a chat corpus rewritten in one author's voice (needs the [pi](https://pi.dev/) coding agent CLI) |

Every command has `--help`, and `bun cli.ts help --json` dumps the whole CLI as a schema.

[agents.md](agents.md) is the full manual: the recipe for every workflow, the invariants that waste a run when broken, and what each failure message means. It's written for a coding agent, which happens to make it the fastest read for a person too.

## Architectures

Three: `gemma3` (GQA + QK-norm, sandwich norms, GeGLU, sliding-window attention), `llama` (pre-norm GQA, SwiGLU, full attention, the SmolLM2 shape) and `qwen3` (llama plus per-head QK-RMSNorm).

Pick one with `--arch`. A checkpoint records its own, so resuming never needs it.

Each architecture is a single file in `src/arch/` plus one line in the registry, and it gets the gradient checks and the export round-trip test for free. Adding one is documented in [docs/adding-an-architecture.md](docs/adding-an-architecture.md).

## What works

- GGUF v3 writer and reader, spec-faithful metadata and tensor layout, with F16/Q8_0/Q4_0 quantizers matching the ggml block layout.
- Muon (Newton-Schulz orthogonalized momentum) and AdamW, both GPU-resident, with MuonClip, muP init transfer and a WSD schedule.
- The whole op set as WGSL, forward and backward, including flash-style and sliding-window attention and a fused cross-entropy.
- Checkpoint resume through GGUF plus an optimizer-state sidecar, so a long run survives an interruption.
- `bun run test` type-checks the tree, then runs finite-difference gradient checks on every op (with a negative control, so the harness is known to catch a wrong backward) and GPU-vs-reference parity on every kernel. [docs/correctness.md](docs/correctness.md) is what those checks are for.

## Results

Scored with `eval-choice` on the Open SLM Leaderboard's four tasks, full sets, 0-shot, acc_norm. [Minueza-3-95M-Base](https://huggingface.co/Felladrin/Minueza-3-95M-Base), the published 94.7M model trained with this repo, gets PIQA 61.26, ARC-Easy 40.53, ARC-Challenge 23.81, HellaSwag 30.14. Combined the way that board combines them, that's an **Intelligence Index of 10.67**, against 25-27 at the top of the board.

Two qualifiers that matter. This is a self-computed index, not a submitted entry: the scoring matches lm-eval-harness on the query construction and on normalizing acc_norm by character length, which is what makes the numbers comparable at all, but nobody else ran them. And the board's fifth task (ArithMark-3) isn't implemented here, so it's assumed at chance; omitting the term instead gives 12.98, making the honest range 10.7-13.0.

At 94.7M parameters on one consumer APU, the cohort above it on that board is trained on 14 to 700 times more tokens per parameter. [docs/evaluation.md](docs/evaluation.md) covers what they do differently, and why tokens-per-parameter, not anything in this codebase, is the ceiling on quality.

## Honest limits

- **A model this size is a demonstration, not a product.** At 94.7M and 20.6 tokens per parameter it produces locally fluent text and can't hold a conversation: it doesn't carry facts across turns, and it will confabulate an answer to anything factual. The index above measures the trainer working, not a model you'd deploy.
- **Single-digit to low-hundreds of millions of parameters.** At 94.7M on one APU it did 1588 tokens/s on Deno (wgpu), so the published model's 1.95B tokens is about 14 days. On the Strix Halo, the sustained rate on Bun with Dawn is not measured yet on an idle GPU. On an M1 Max (32 GB) with an idle GPU, the same shape ran 25 steps at 192 tokens/s on Deno (wgpu) and 181 on Bun (Dawn), but it needed 39278 MB of GPU memory, more than the machine has, so both runs were memory-bound and this is not a kernel comparison. A CUDA cluster is still a different league, and no flag here changes that.
- **Training keeps float master weights and quantizes at export**, so you can't really train in Q4_0.
- **Context hits a WebGPU buffer limit before compute becomes the problem**, and the buffer that binds is the logits tensor (`seq-len x vocab x 4` bytes), not attention. At a 32768 vocab, 8192 needs 1 GiB and works on an adapter that grants its full buffer size; one that falls back to the WebGPU default of 128 MiB stops at 1024. `--loss-chunk N` lifts that cap by streaming the readout and the loss in vocab chunks. Training and both eval commands take it.
- **The GGUF output is structurally verified here**, but check it against `llama-cli` before trusting a specific build.

## If you only have a CPU

This trainer won't do it, and that's a decision rather than a gap. Every command that computes needs a WebGPU device, `demo` included, and they all stop without one. The reference implementation in `src/model/autograd.ts` is single-threaded and exists to be the oracle the GPU kernels are checked against, so wiring it up would give you a flag that accepts your run and then never finishes.

**Use [`transformers`](https://huggingface.co/docs/transformers) with [`peft`](https://huggingface.co/docs/peft) instead.** Measured on Qwen3-0.6B-Base at seq 512, batch 1, 10 threads: LoRA gives 118 tokens/s at 6.1 GB peak, a full fine-tune 82 tokens/s at 12.8 GB, so both fit in 32 GB.

```sh
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers peft
```

[Issue #41](https://github.com/felladrin/gguf-trainer/issues/41) is the long form of this answer, asked about a specific machine and answered with the numbers.

## Contributing

See [contributing.md](.github/contributing.md). The short version: keep the engine dependency-free, cover any new autograd op with a finite-difference gradient check, and don't break GGUF loadability in llama.cpp (the tensor names and metadata keys are a contract).

## License

MIT, see [license.txt](license.txt).
