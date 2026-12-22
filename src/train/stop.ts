// SIGINT and stop-file handling shared by training commands.

import { existsSync, readFileSync, statSync } from "node:fs";
import process from "node:process";
import { UsageError } from "../cli/args.ts";
import { STOP_FILE_ENV, STOP_LINE } from "./progress.ts";

/** How often the stop file is checked: well inside one step, at one stat per poll. */
export const STOP_POLL_MS = 250;

/** A stop request before training starts has nothing to save, so exit at once. */
function earlyStop(): never {
  console.error("error: stop requested before training started: exiting, nothing to save");
  process.exit(2);
}

export interface StopState {
  requested: boolean;
  /** The training loop is about to run, or runs: a request now saves a checkpoint. */
  training: boolean;
  /** The step whose checkpoint was written after the request, if any. */
  savedAt: number | null;
  trainingDone: boolean;
  dispose: () => void;
}

/**
 * Turn SIGINT, or the stop file, into a stop request. The first asks the
 * training loop to finish its step and save a checkpoint; the second exits at
 * once. A stale stop file is a usage error rather than a request for this run.
 */
export function watchStopRequests(
  stopFile: string | undefined = process.env[STOP_FILE_ENV] || undefined,
): StopState {
  if (stopFile && existsSync(stopFile)) {
    // Written after this process started: a stop that came before the run got
    // this far. Written before: a leftover from another run.
    if (statSync(stopFile).mtimeMs >= performance.timeOrigin) earlyStop();
    throw new UsageError(
      `the stop file ${stopFile} (${STOP_FILE_ENV}) is older than this run, so it is left over ` +
        `from another one. Remove it, or point ${STOP_FILE_ENV} at a path that does not exist yet.`,
    );
  }
  const state: StopState = {
    requested: false,
    training: false,
    savedAt: null,
    trainingDone: false,
    dispose: () => {},
  };
  const exitNow = (why: string) => {
    console.error(
      `error: ${why}: exiting now. The last [ckpt @ N] line names the checkpoint on disk`,
    );
    process.exit(2);
  };
  const request = (again: string) => {
    if (!state.training) earlyStop();
    state.requested = true;
    console.log(
      state.trainingDone
        ? `${STOP_LINE}: training is done, finishing the final export. ${again}`
        : `${STOP_LINE}: finishing this step and saving a checkpoint. ${again}`,
    );
  };
  const onSigint = () =>
    state.requested ? exitNow("interrupted again") : request("Press Ctrl+C again to exit at once.");
  process.on("SIGINT", onSigint);
  let timer: ReturnType<typeof setInterval> | undefined;
  if (stopFile) {
    timer = setInterval(() => {
      if (!existsSync(stopFile)) return;
      let text = "";
      try {
        text = readFileSync(stopFile, "utf8");
      } catch {
        // It exists, so it is a request either way; only `now` needs the text.
      }
      if (text.trim() === "now") exitNow(`${stopFile} says now`);
      else if (!state.requested) request(`Write "now" to ${stopFile} to exit at once.`);
    }, STOP_POLL_MS);
    timer.unref();
  }
  state.dispose = () => {
    process.off("SIGINT", onSigint);
    clearInterval(timer);
  };
  return state;
}
