// The messages between the main process and the window. Types only: both sides
// import it, and it emits no code.

import type { FailureRow } from "./failures.ts";
import type { RPCSchema } from "electrobun/view";
import type { ChatMessage, JobState, LogLine } from "./jobs.ts";
import type { PreflightResult } from "./preflight.ts";
import type { ModelFile } from "./models.ts";
import type { Preset, RecipeState } from "./recipes.ts";
import type { ScoreRead } from "./compare.ts";
import type { Checkpoint, HeldOutSeries, RunAgainPlan, RunShape, Series } from "./runs.ts";
import type { CliSchema, PathKind } from "./schema.ts";

export type { LogLine };

export interface AppInfo {
  workspace: string;
  runsDir: string;
  engineDir: string;
  /** "bundle" inside the packaged app, "repo" for a dev build run from the checkout. */
  engineSource: "bundle" | "repo";
  /** Where the children's PATH came from: the login shell, or the app's own environment. */
  pathSource: string;
  /** The app runs its self-test (GGUF_TRAINER_APP_SELFTEST): the window reports to it. */
  selftest: boolean;
}

/** One self-test step's outcome, with the text it read off the page. `pass` null: reported only. */
export interface SelftestStep {
  id: string;
  name: string;
  pass: boolean | null;
  evidence: string;
}

export type AppRPC = {
  bun: RPCSchema<{
    requests: {
      getSchema: { params: {}; response: CliSchema };
      getInfo: { params: {}; response: AppInfo };
      chooseWorkspace: { params: {}; response: AppInfo };
      pickPath: { params: { kind: PathKind; current: string }; response: { path: string | null } };
      startJob: { params: { command: string; argv: string[] }; response: { id: string } };
      runAgainPlan: { params: { id: string }; response: RunAgainPlan };
      /**
       * Send a chat turn, with the whole conversation, to the model's session
       * job, which starts when the model has none. The reply is that job's
       * stdout line for `turn`.
       */
      sendChatTurn: {
        params: { model: string; messages: ChatMessage[]; maxTokens?: number };
        response: { id: string; turn: number };
      };
      /** End the model's chat session: the Chat page closed. */
      endChat: { params: { model: string }; response: { ok: boolean } };
      cancelJob: { params: { id: string }; response: { ok: boolean } };
      listRuns: { params: {}; response: JobState[] };
      /** The tail of a run's log, and how many lines the log had in total. */
      getRunLog: {
        params: { id: string; tail: number };
        response: { lines: LogLine[]; total: number };
      };
      /** A training run's loss curve and checkpoints, from its whole log. */
      getRunSeries: {
        params: { id: string };
        response: {
          series: Series;
          /** The `[eval @ N]` scores (--eval-every), of the latest eval set. */
          heldOut: HeldOutSeries;
          /** The CLI's startup Run line, or null before it is printed. */
          run: RunShape | null;
          checkpoints: (Checkpoint & { at: number | null })[];
        };
      };
      /** Every eval run's recorded result, for the comparison. */
      listScores: { params: {}; response: ScoreRead[] };
      /** For a failed run: the agents.md failure-table row its last error matches, or null. */
      getRunFailure: { params: { id: string }; response: FailureRow | null };
      /** Whether a path exists on disk, for naming a branch output that is still free. */
      pathExists: { params: { path: string }; response: boolean };
      /** Delete a checkpoint GGUF and its .optstate sidecar. */
      deleteCheckpoint: {
        params: { id: string; path: string };
        response: { ok: boolean; deleted: string[] };
      };
      /** A quick CLI query (inspect --json) that is not recorded as a run. Commands that need the GPU are refused. */
      runQuick: {
        params: { args: string[] };
        response: { code: number | null; stdout: string; stderr: string };
      };
      /**
       * A Train or Fine-tune step's argv as a dry run, a quick query that is not
       * recorded as a run: with this machine's report it opens no GPU adapter.
       */
      preflight: { params: { command: string; argv: string[] }; response: PreflightResult };
      /** Every .gguf under the workspace folder, with its run manifest, for the Models page. */
      listModels: {
        params: {};
        response: {
          workspace: string;
          files: ModelFile[];
          skipped: { path: string; error: string }[];
        };
      };
      /** A project's `<workspace>/<project>/notes.md`, "" when it has none yet. */
      readNotes: { params: { project: string }; response: { text: string } };
      /** Write a project's notes.md as given. Refuses a path outside the workspace. */
      writeNotes: { params: { project: string; text: string }; response: { ok: boolean } };
      /** The presets folder and each .json in it, parsed or with why it could not be. */
      listPresets: {
        params: {};
        response: { dir: string; files: { file: string; data?: unknown; error?: string }[] };
      };
      /** Write a preset; saved is false, and nothing is written, when its file exists and not replace. */
      savePreset: {
        params: { preset: Preset; replace: boolean };
        response: { path: string; saved: boolean };
      };
      listRecipes: { params: {}; response: RecipeState[] };
      saveRecipe: { params: { state: RecipeState }; response: { ok: boolean } };
      deleteRecipe: { params: { id: string }; response: { ok: boolean } };
    };
    messages: {
      /** Self-test only: the window has loaded and can be driven. */
      selftestReady: {};
      selftestStep: SelftestStep;
      selftestDone: {};
    };
  }>;
  webview: RPCSchema<{
    requests: {};
    messages: {
      jobUpdate: JobState;
      /** Lines `from` to `from + lines.length` of the job's log, counted from 0. */
      jobLines: { id: string; from: number; lines: LogLine[] };
    };
  }>;
};
