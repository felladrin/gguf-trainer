// Rollout generation through the installed llama.cpp server.
//
// The training forward and llama.cpp must see the same token ids. The completion
// endpoint accepts a prompt id array directly, and with logprobs/n_probs set it
// returns the sampled ids and their log probabilities. Keeping that interface
// small lets a future in-repo KV-cache engine replace this one without changing
// the GRPO loop.

import { createServer } from "node:net";
import type { AddressInfo } from "node:net";
import process from "node:process";

export interface RolloutSample {
  /** Sampled completion ids only, including EOS when the server emitted it. */
  ids: number[];
  /** Natural-log probabilities aligned with ids. */
  logprobs: number[];
  /** True when generation ended at EOS rather than at max-new-tokens. */
  finished: boolean;
}

export interface RolloutEngine {
  generate(
    promptIds: number[],
    samples: number,
    maxNew: number,
    seed: number,
    temperature?: number,
  ): Promise<RolloutSample[]>;
  /** Optional batched form: one server process for all prompts. */
  generateBatch?(
    promptIds: number[][],
    samples: number,
    maxNew: number,
    seed: number,
    temperature?: number,
  ): Promise<RolloutSample[][]>;
}

/** Use an engine's batched form when available, otherwise preserve its simple API. */
export async function generateRolloutBatch(
  engine: RolloutEngine,
  prompts: number[][],
  samples: number,
  maxNew: number,
  seed: number,
  temperature = 1,
): Promise<RolloutSample[][]> {
  if (engine.generateBatch) {
    return engine.generateBatch(prompts, samples, maxNew, seed, temperature);
  }
  const out: RolloutSample[][] = [];
  for (let i = 0; i < prompts.length; i++) {
    out.push(await engine.generate(prompts[i], samples, maxNew, seed + i * samples, temperature));
  }
  return out;
}

export interface LlamaServerRolloutOptions {
  modelPath: string;
  maxSeq: number;
  eosId: number;
  /** Override for a non-PATH installation or a test double. */
  binary?: string;
  host?: string;
  port?: number;
  startupTimeoutMs?: number;
  requestTimeoutMs?: number;
}

async function freePort(): Promise<number> {
  const server = createServer();
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => resolve());
  });
  const address = server.address() as AddressInfo;
  const port = address.port;
  await new Promise<void>((resolve) => server.close(() => resolve()));
  return port;
}

// Servers this process started and has not stopped yet. A stop request that
// exits at once (process.exit) or a SIGTERM/SIGHUP skips the finally that stops
// them, so these handlers kill them instead of leaving one holding the GPU.
const liveServers = new Set<Bun.Subprocess>();
let exitHandlersInstalled = false;

function killLiveServers(): void {
  for (const child of liveServers) {
    try {
      child.kill("SIGKILL");
    } catch {
      // Already gone.
    }
  }
  liveServers.clear();
}

function installExitHandlers(): void {
  if (exitHandlersInstalled) return;
  exitHandlersInstalled = true;
  process.on("exit", killLiveServers);
  for (const signal of ["SIGTERM", "SIGHUP"] as const) {
    process.once(signal, () => {
      killLiveServers();
      // With this one-shot listener gone, the signal's default action ends the process.
      process.kill(process.pid, signal);
    });
  }
}

async function stopChild(child: Bun.Subprocess): Promise<void> {
  liveServers.delete(child);
  if (child.exitCode !== null) return;
  try {
    child.kill("SIGTERM");
  } catch {
    // The process exited between the check and the signal.
  }
  await Promise.race([child.exited, Bun.sleep(2000)]);
  if (child.exitCode === null) {
    try {
      child.kill("SIGKILL");
    } catch {
      // Already gone.
    }
    await child.exited;
  }
}

async function waitForHealth(
  url: string,
  child: Bun.Subprocess,
  timeoutMs: number,
): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  let lastError = "no response";
  while (Date.now() < deadline) {
    if (child.exitCode !== null) {
      throw new Error(`llama-server exited with code ${child.exitCode} before becoming healthy`);
    }
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(1000) });
      if (response.ok) return;
      lastError = `HTTP ${response.status}`;
    } catch (e) {
      lastError = e instanceof Error ? e.message : String(e);
    }
    await Bun.sleep(50);
  }
  throw new Error(`llama-server did not become healthy within ${timeoutMs} ms: ${lastError}`);
}

interface CompletionProbability {
  id?: unknown;
  logprob?: unknown;
}

/** Parse and validate one /completion response, independently of HTTP. */
export function parseCompletionPayload(
  payload: unknown,
  eosId: number,
): RolloutSample {
  const body = payload as {
    completion_probabilities?: CompletionProbability[];
    tokens_predicted?: unknown;
    stop_type?: unknown;
  } | null;
  const probabilities = body?.completion_probabilities;
  if (!Array.isArray(probabilities) || probabilities.length === 0) {
    throw new Error("llama-server /completion returned no completion_probabilities");
  }
  if (body?.tokens_predicted !== undefined && body.tokens_predicted !== probabilities.length) {
    throw new Error(
      `llama-server /completion tokens_predicted ${String(body.tokens_predicted)} ` +
        `does not match ${probabilities.length} probability rows`,
    );
  }
  const ids: number[] = [];
  const logprobs: number[] = [];
  for (let i = 0; i < probabilities.length; i++) {
    const p = probabilities[i];
    if (!p || typeof p.id !== "number" || !Number.isInteger(p.id) || p.id < 0) {
      throw new Error(`llama-server /completion probability row ${i} has no valid token id`);
    }
    if (typeof p.logprob !== "number" || !Number.isFinite(p.logprob)) {
      throw new Error(`llama-server /completion probability row ${i} has no finite logprob`);
    }
    ids.push(p.id);
    logprobs.push(p.logprob);
  }
  // TEST-ONLY: the CLI parity test sets this to make the engine disagree with
  // the training forward on purpose. It is inert in every normal run.
  if (process.env.GGUF_TRAINER_TEST_GRPO_CORRUPT_LOGPROBS === "1") {
    for (let i = 0; i < logprobs.length; i++) logprobs[i] += 0.75;
  }
  const last = ids[ids.length - 1];
  return {
    ids,
    logprobs,
    finished: body?.stop_type === "eos" || last === eosId,
  };
}

/** A RolloutEngine backed by one spawned llama-server per generate call. */
export class LlamaServerRolloutEngine implements RolloutEngine {
  private readonly options: LlamaServerRolloutOptions;

  constructor(options: LlamaServerRolloutOptions) {
    this.options = options;
  }

  async generate(
    promptIds: number[],
    samples: number,
    maxNew: number,
    seed: number,
    temperature = 1,
  ): Promise<RolloutSample[]> {
    const groups = await this.generateBatch([promptIds], samples, maxNew, seed, temperature);
    return groups[0];
  }

  async generateBatch(
    promptIdsList: number[][],
    samples: number,
    maxNew: number,
    seed: number,
    temperature = 1,
  ): Promise<RolloutSample[][]> {
    if (!Number.isInteger(samples) || samples < 1) {
      throw new Error(`rollout samples must be a positive integer, got ${samples}`);
    }
    if (!Number.isInteger(maxNew) || maxNew < 1) {
      throw new Error(`rollout maxNew must be a positive integer, got ${maxNew}`);
    }
    if (!Number.isInteger(seed)) throw new Error(`rollout seed must be an integer, got ${seed}`);
    if (!Number.isFinite(temperature) || temperature < 0) {
      throw new Error(`rollout temperature must be finite and non-negative, got ${temperature}`);
    }
    if (promptIdsList.length === 0) return [];
    for (const promptIds of promptIdsList) {
      if (promptIds.length === 0) throw new Error("rollout prompt has no token ids");
      if (promptIds.some((id) => !Number.isInteger(id) || id < 0)) {
        throw new Error("rollout prompt contains an invalid token id");
      }
    }

    const { modelPath, maxSeq, eosId } = this.options;
    const binary = this.options.binary ?? process.env.GGUF_TRAINER_LLAMA_SERVER ?? "llama-server";
    const host = this.options.host ?? "127.0.0.1";
    const port = this.options.port ?? (await freePort());
    installExitHandlers();
    const child = Bun.spawn({
      cmd: [
        binary,
        "-m",
        modelPath,
        "-c",
        String(maxSeq),
        "-np",
        "1",
        "--host",
        host,
        "--port",
        String(port),
        "--log-disable",
      ],
      stdin: "ignore",
      stdout: "ignore",
      stderr: "pipe",
      // Its own session, so a terminal Ctrl+C reaches only this process: the
      // first request must let the current update finish its rollouts.
      detached: true,
    });
    liveServers.add(child);
    const stderr = new Response(child.stderr).text();
    const result: RolloutSample[][] = [];
    let failure: unknown = null;
    try {
      await waitForHealth(
        `http://${host}:${port}/health`,
        child,
        this.options.startupTimeoutMs ?? 120_000,
      );
      for (let prompt = 0; prompt < promptIdsList.length; prompt++) {
        const group: RolloutSample[] = [];
        for (let sample = 0; sample < samples; sample++) {
          const response = await fetch(`http://${host}:${port}/completion`, {
            method: "POST",
            headers: { "content-type": "application/json" },
            signal: AbortSignal.timeout(this.options.requestTimeoutMs ?? 300_000),
            body: JSON.stringify({
              prompt: promptIdsList[prompt],
              n_predict: maxNew,
              temperature,
              top_k: 0,
              top_p: 1,
              min_p: 0,
              typical_p: 1,
              top_n_sigma: -1,
              repeat_penalty: 1,
              repeat_last_n: 0,
              presence_penalty: 0,
              frequency_penalty: 0,
              dry_multiplier: 0,
              xtc_probability: 0,
              mirostat: 0,
              dynatemp_range: 0,
              seed: seed + prompt * samples + sample,
              logprobs: true,
              n_probs: 1,
              stream: false,
            }),
          });
          const text = await response.text();
          if (!response.ok) {
            throw new Error(
              `llama-server /completion HTTP ${response.status}: ${text.slice(0, 500)}`,
            );
          }
          let payload: unknown;
          try {
            payload = JSON.parse(text);
          } catch {
            throw new Error(
              `llama-server /completion returned invalid JSON: ${text.slice(0, 500)}`,
            );
          }
          group.push(parseCompletionPayload(payload, eosId));
        }
        result.push(group);
      }
    } catch (e) {
      failure = e;
    } finally {
      await stopChild(child);
    }
    if (failure) {
      const details = (await stderr).trim().split("\n").slice(-4).join(" | ");
      const message = failure instanceof Error ? failure.message : String(failure);
      throw new Error(`${message}${details ? `; server: ${details}` : ""}`);
    }
    return result;
  }
}
