// WebGPU for a runtime that has none of its own. Bun ships no WebGPU, so
// dawn.node (npm `webgpu`) provides it. Imported for its side effect: it puts a
// lazy `navigator.gpu` on the global, and dawn.node loads on the first
// `requestAdapter`, not at import. A command that never asks for an adapter
// (help, inspect, tokenize, archs) never loads the native addon, so a broken or
// missing addon cannot stop it.
//
// This is the only module that imports "webgpu": src/backend stays free of npm
// imports and talks to whatever `navigator.gpu` it finds.
import process from "node:process";

let loadAttempts = 0;
let loadError: Error | null = null;
let runtime: Promise<GPU | null> | null = null;

async function loadDawn(): Promise<GPU | null> {
  loadAttempts++;
  try {
    const { create, globals } = await import("webgpu");
    Object.assign(globalThis, globals);
    return create([]);
  } catch (e) {
    loadError = e instanceof Error ? e : new Error(String(e));
    // Printed here because initWebGPU only sees the null that follows, and its
    // "no GPU adapter found" would otherwise hide why there is none.
    process.stderr.write(
      `error: could not load the WebGPU runtime (dawn.node): ${loadError.message}\n`,
    );
    return null;
  }
}

/** Why dawn.node failed to load, or null if it loaded or was never asked for. */
export function gpuRuntimeLoadError(): Error | null {
  return loadError;
}

/** How many times dawn.node has been loaded: 0 or 1, since the load is cached. */
export function gpuRuntimeLoadAttempts(): number {
  return loadAttempts;
}

const g = globalThis as { navigator?: { gpu?: unknown } };
if (!g.navigator?.gpu) {
  const gpu = {
    requestAdapter(options?: GPURequestAdapterOptions): Promise<GPUAdapter | null> {
      runtime ??= loadDawn();
      return runtime.then((r) => (r ? r.requestAdapter(options) : null));
    },
  };
  if (g.navigator) g.navigator.gpu = gpu;
  else {
    Object.defineProperty(globalThis, "navigator", {
      value: { gpu },
      configurable: true,
      writable: true,
    });
  }
}
