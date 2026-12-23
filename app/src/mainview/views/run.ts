// One run: its status, progress, loss chart, checkpoints and log, and the
// actions that start it again.

import { displayCommand } from "../../shared/argv.ts";
import {
  BATTERY_COMMAND,
  batteryArgv,
  batteryDecoding,
  batteryHeadings,
  parseBatteryReport,
  readsAsBattery,
} from "../../shared/battery.ts";
import { isChatSession, type JobState, stepsAtRisk, stopAcknowledged } from "../../shared/jobs.ts";
import type { LogLine } from "../../shared/rpc.ts";
import {
  argvToValues,
  branchOut,
  type Checkpoint,
  checkpointPrune,
  checkpointRowsStale,
  flagValue,
  optimizerSidecarPath,
  parseRunLine,
  resumeArgv,
  RUN_SECTION_LABELS,
  type RunSection,
  runSections,
  type RunShape,
  stepStats,
  timeAnchors,
} from "../../shared/runs.ts";
import {
  type EvalLine,
  parseCkptLine,
  parseEvalLine,
  parseStepLine,
} from "../../../../src/train/progress.ts";
import { go, listen, rpc, state } from "../app.ts";
import { LossChart } from "../chart.ts";
import { badge, basename, button, el, kids, note, when } from "../dom.ts";

/** Log lines kept in the DOM. Older lines stay in the run's record on disk (log.jsonl). */
const LOG_LINES = 2000;
const TRAINS = new Set(["pretrain", "finetune"]);

export function statusText(r: JobState): string {
  if (r.status === "failed" && r.exitCode !== null) {
    const why = r.exitCode === 1
      ? "a flag or an input was wrong"
      : r.exitCode === 2
      ? "it stopped partway"
      : "";
    return `failed (exit ${r.exitCode}${why ? `: ${why}` : ""})`;
  }
  if (r.status === "failed" && r.signal) return `failed (stopped by ${r.signal})`;
  if (r.status === "queued") return r.gpu ? "waiting for the GPU" : "queued";
  if (r.status === "ended") return "ended (outcome unknown, see its files)";
  if (r.status === "running" && r.adopted) return "still running from a previous session";
  return r.status;
}

/** The step a training run is at, out of its --steps, for the progress bars. */
export function progress(r: JobState): { step: number; total: number } | null {
  const total = Number(flagValue(r.argv, "steps"));
  if (!r.lastStep || !(total > 0)) return null;
  return { step: r.lastStep.step, total };
}

export function progressBar(r: JobState): HTMLElement | null {
  const p = progress(r);
  if (!p) return null;
  const bar = el("progress", { className: "progress", max: p.total, value: p.step });
  bar.setAttribute("aria-label", `step ${p.step} of ${p.total}`);
  return bar;
}

function stat(label: string, value: string) {
  return el(
    "div",
    { className: "stat" },
    el("div", { className: "stat-label", textContent: label }),
    el("div", { className: "stat-value", textContent: value || "–" }),
  );
}

export function renderRun(id: string, main: HTMLElement, section?: RunSection): () => void {
  const head = el("div");
  const actions = el("div", { className: "actions-row wrap" });
  const chartBox = el("section", { className: "section run-section", id: "run-loss" });
  const ckptBox = el("section", { className: "section run-section", id: "run-checkpoints" });
  const batteryBox = el("section", { className: "section run-section", id: "run-battery" });
  const log = el("div", { className: "log mono", role: "log" });
  const failureBox = el("div");
  const boxes: Record<RunSection, HTMLElement> = {
    overview: el("section", { className: "run-section", id: "run-overview" }, head, actions),
    loss: chartBox,
    checkpoints: ckptBox,
    battery: batteryBox,
    log: el(
      "section",
      { className: "section run-section", id: "run-log" },
      el("h2", { textContent: "Log" }),
      failureBox,
      log,
    ),
  };
  // Anchors, not tabs: the chart and the log both update while a run goes, and
  // every section stays on the page; the bar only scrolls to one.
  const bar = el("nav", { className: "section-bar", ariaLabel: "Sections of this run" });
  const has = { loss: false, checkpoints: false, battery: false };
  // Overview is the page's top, the bar included; any other section stops below the bar.
  const jump = (s: RunSection, behavior: ScrollBehavior) =>
    s === "overview"
      ? main.scrollTo({ top: 0, behavior })
      : boxes[s].scrollIntoView({ behavior, block: "start" });
  const renderBar = () =>
    bar.replaceChildren(
      ...runSections(has).map((s) =>
        button(RUN_SECTION_LABELS[s], () => jump(s, "smooth"), "button small")
      ),
    );
  const mark = (k: keyof typeof has, v: boolean) => {
    if (has[k] === v) return;
    has[k] = v;
    renderBar();
  };
  const logState = { total: 0, loading: true };
  let chart: LossChart | null = null;
  /** The CLI's Run line, for the chart's units and phase markers: from the whole log, or live. */
  let runShape: RunShape | null = null;
  // Points that arrive while the whole-log series loads; replayed after it, past its last step.
  let early: ({ step: number; loss: number; ckpt: boolean } | EvalLine)[] | null = [];
  let checkpoints: (Checkpoint & { at: number | null })[] = [];
  /** Checkpoint paths picked for the prompt battery; kept across redraws of the table. */
  const picked = new Set<string>();

  main.append(
    el(
      "div",
      { className: "page" },
      bar,
      boxes.overview,
      chartBox,
      ckptBox,
      batteryBox,
      boxes.log,
    ),
  );

  const r0 = state.runs.get(id);
  if (!r0) {
    bar.hidden = true;
    head.append(
      el("p", { className: "empty", textContent: "This run is not in the list any more." }),
    );
    return () => {};
  }
  const runOut = flagValue(r0.argv, "out");
  let current = r0;

  /**
   * A failed run's matching row of the agents.md failure table, above the log.
   * No match shows nothing: the log alone, as before.
   */
  const renderFailure = async (r: JobState) => {
    if (r.status !== "failed") return failureBox.replaceChildren();
    // The table's cells mark flags and file names with backticks.
    const inline = (text: string) =>
      text.split("`").map((part, i) => (i % 2 ? el("code", { textContent: part }) : part));
    try {
      const row = await rpc.request.getRunFailure({ id });
      failureBox.replaceChildren(...kids(
        row && el(
          "div",
          { className: "callout error failure-fix" },
          el(
            "dl",
            {},
            el("dt", { textContent: "What it means" }),
            el("dd", {}, ...inline(row.meaning)),
            el("dt", { textContent: "Fix" }),
            el("dd", {}, ...inline(row.fix)),
          ),
          el("p", { className: "note", textContent: 'From agents.md, "When something fails".' }),
        ),
      ));
    } catch (e) {
      failureBox.replaceChildren(
        note(`The failure table could not be read: ${(e as Error).message}`, "warn"),
      );
    }
  };

  const renderHead = (r: JobState) => {
    const step = r.lastStep;
    const active = r.status === "queued" || r.status === "running";
    const risk = stepsAtRisk(r);
    const p = progress(r);
    // A training run answers Cancel (its stop file) by saving a checkpoint at the
    // current step, says so with the CLI's stop line, and is left to finish
    // however long that takes; a second press (Stop now) makes it exit at once.
    // Steps are lost only then, or when a job that never acknowledged was
    // ended with SIGTERM.
    const acked = stopAcknowledged(r);
    const canPress = !r.cancelRequested || (acked && !r.escalated);
    const cancel = button(
      !r.cancelRequested ? (r.adopted ? "Stop" : "Cancel") : canPress ? "Stop now" : "Stopping…",
      () => void rpc.request.cancelJob({ id: r.id }),
      "button danger",
    );
    cancel.disabled = !canPress;
    const lost = !risk
      ? ""
      : ` ${risk} step${risk === 1 ? "" : "s"} since ${
        r.lastCkpt ? `the checkpoint at step ${r.lastCkpt.step}` : "the start"
      } ${risk === 1 ? "is" : "are"} lost.`;
    const riskText = r.escalated === "SIGTERM" || r.escalated === "SIGKILL"
      ? `It did not answer Cancel in time and was ended with ${r.escalated}.${lost}`
      : r.escalated === "SIGINT"
      ? `Stopping at once, keeping the last checkpoint that was fully written.${lost}`
      : r.cancelRequested && acked
      ? "Saving a checkpoint at the current step, then it stops. On a big model this can take minutes. Stop now ends it at once and keeps the last checkpoint that was fully written."
      : r.cancelRequested
      ? risk === null
        ? "Stopping."
        : "Stopping: asking it to finish this step and save a checkpoint."
      : risk !== null || (r.adopted && acked)
      ? `${r.adopted ? "Stop" : "Cancel"} saves a checkpoint at the current step before it stops.`
      : "";
    head.replaceChildren(...kids(
      el(
        "div",
        { className: "page-head" },
        el("h1", { textContent: r.command }),
        badge(r.status, statusText(r)),
      ),
      el("p", {
        className: "summary",
        textContent: `Queued ${when(r.queuedAt)}${
          r.startedAt ? `, started ${when(r.startedAt)}` : ""
        }${r.endedAt ? `, ended ${when(r.endedAt)}` : ""}.${r.note ? ` ${r.note}.` : ""}`,
      }),
      el("code", {
        className: "command-line",
        textContent: displayCommand("bun cli.ts", r.command, r.argv),
      }),
      step
        ? el(
          "div",
          { className: "stats" },
          ...stepStats(step, p?.total ?? null).map(([label, value]) => stat(label, value)),
        )
        : null,
      active ? progressBar(r) : null,
      active
        ? el("div", { className: "cancel-row" }, cancel, el("span", { textContent: riskText }))
        : null,
      el(
        "details",
        { className: "section" },
        el("summary", { textContent: "Files and folders" }),
        el(
          "dl",
          { className: "paths" },
          ...r.paths.flatMap((
            x,
          ) => [
            el("dt", { textContent: `--${x.flag}` }),
            el("dd", {
              className: "mono",
              textContent: x.value + (x.fromDefault ? "  (default)" : ""),
            }),
          ]),
          el("dt", { textContent: "working folder" }),
          el("dd", { className: "mono", textContent: r.cwd }),
        ),
      ),
    ));
    renderActions(r);
  };

  const renderActions = (r: JobState) => {
    const cmd = state.schema?.commands.find((c) => c.name === r.command);
    const ended = r.status !== "queued" && r.status !== "running";
    const items: HTMLElement[] = [];
    // A chat session answers the turns its Chat page writes: started again from here, it
    // would hold the GPU with no page to send it turns, so only the Chat page starts one.
    const chatSession = isChatSession(r);
    const chatModel = chatSession ? r.paths.find((p) => p.flag === "model")?.value : undefined;
    if (chatModel) {
      items.push(button("Chat with this model", () => go({ kind: "chat", model: chatModel })));
    }
    if (
      TRAINS.has(r.command) &&
      (r.status === "cancelled" || r.status === "failed" || r.status === "ended")
    ) {
      const plan = resumeArgv(r.command, r.argv, r.lastCkpt?.step ?? null);
      const b = button("Resume from the last checkpoint", async () => {
        if (!plan.ok) return;
        const { id: next } = await rpc.request.startJob({ command: r.command, argv: plan.argv });
        go({ kind: "run", id: next });
      }, "button primary");
      b.disabled = !plan.ok;
      items.push(b);
      if (!plan.ok) items.push(el("span", { className: "note", textContent: plan.reason }));
    }
    if (ended && !chatSession) {
      const againNote = el("span", { className: "note" });
      items.push(
        button("Run again", async () => {
          const plan = await rpc.request.runAgainPlan({ id: r.id });
          if (!plan.ok) {
            againNote.textContent = plan.reason;
            return;
          }
          const { id: next } = await rpc.request.startJob({
            command: plan.command,
            argv: plan.argv,
          });
          go({ kind: "run", id: next });
        }),
        againNote,
      );
    }
    if (cmd && !chatSession) {
      items.push(
        button(
          "Edit and run",
          () => go({ kind: "command", name: r.command, values: argvToValues(cmd, r.argv) }),
        ),
      );
    }
    if (r.status === "succeeded" && TRAINS.has(r.command) && runOut) {
      items.push(button("Open the model", () => go({ kind: "model", path: runOut })));
    }
    actions.replaceChildren(...items);
  };

  const deleteCheckpoint = async (c: Checkpoint) => {
    const canonical = runOut !== null && c.path === runOut;
    const sidecarText = canonical
      ? `${
        optimizerSidecarPath(runOut)
      }\n\nThis moves nothing to Trash; it deletes the GGUF and its .optstate sidecar.`
      : `any .optstate sidecar beside it\n\nThis moves nothing to Trash; it deletes the GGUF and any .optstate sidecar beside it. A kept checkpoint normally has no sidecar.`;
    const msg = `Delete this checkpoint?\n\n${c.path}\n${sidecarText}`;
    if (!confirm(msg)) return;
    await rpc.request.deleteCheckpoint({ id, path: c.path });
    await refreshSeries();
  };

  const resumeIntoNewFile = async (c: Checkpoint) => {
    if (!runOut) return;
    const next = branchOut(runOut, c.step);
    if (await rpc.request.pathExists({ path: next })) {
      alert(
        `${next} already exists. A branch needs a fresh file, so delete it or resume from another step.`,
      );
      return;
    }
    const hasSidecar = await rpc.request.pathExists({ path: optimizerSidecarPath(c.path) });
    const plan = resumeArgv(current.command, current.argv, c.step, c.path, next);
    if (!plan.ok) return;
    const msg =
      `Resume from step ${c.step} into a new file?\n\n${c.path}\n\nThe branch writes to ${next} instead of ${runOut}, so the parent run's files stay as they are.${
        hasSidecar
          ? ""
          : `\n\nThis file has no .optstate beside it, so the branch starts with a cold optimizer.`
      }`;
    if (!confirm(msg)) return;
    const { id: nextId } = await rpc.request.startJob({
      command: current.command,
      argv: plan.argv,
    });
    go({ kind: "run", id: nextId });
  };

  const resumeFrom = async (c: Checkpoint) => {
    const plan = resumeArgv(current.command, current.argv, c.step, c.path);
    if (!plan.ok) return;
    const newest = Math.max(...checkpoints.filter((x) => x.exists).map((x) => x.step));
    const keep = current.argv.includes("--keep-checkpoints");
    const msg =
      `Resume from step ${c.step}?\n\n${c.path}\n\nThe resumed run saves its checkpoints to ${runOut} again, replacing the file there${
        keep ? " and each kept step file it reaches again" : ""
      }. Copy aside any newer checkpoint you want to keep.`;
    if (c.step < newest && !confirm(msg)) return;
    const { id: next } = await rpc.request.startJob({ command: current.command, argv: plan.argv });
    go({ kind: "run", id: next });
  };

  const pruneAllButLatest = async () => {
    const { latest, doomed, reason } = checkpointPrune(checkpoints, runOut);
    if (reason || !latest || doomed.length === 0) return;
    const kept = runOut && latest.path === runOut
      ? `The kept checkpoint is ${runOut}; its .optstate sidecar stays.`
      : `The kept checkpoint is ${latest.path}.`;
    const msg = `Delete ${doomed.length} checkpoint${
      doomed.length === 1 ? "" : "s"
    } and keep only the latest (step ${latest.step})?\n\n${kept} Deleting a step file also deletes any .optstate sidecar beside it.`;
    if (!confirm(msg)) return;
    for (const c of doomed) await rpc.request.deleteCheckpoint({ id, path: c.path });
    await refreshSeries();
  };

  const refreshSeries = async () => {
    const s = await rpc.request.getRunSeries({ id });
    checkpoints = s.checkpoints;
    chart?.set(s.series, s.checkpoints.map((c) => c.step), s.heldOut);
    renderCheckpoints();
  };

  /** Start the battery over the picked checkpoints, in the table's step order. */
  const batteryRow = () => {
    for (const p of picked) {
      if (!checkpoints.some((c) => c.exists && c.path === p)) picked.delete(p);
    }
    const paths = checkpoints.filter((c) => c.exists && picked.has(c.path)).map((c) => c.path);
    const error = el("span", { className: "note" });
    const start = button(
      paths.length === 2 ? "Compare these two on the prompt battery" : "Run the prompt battery",
      async () => {
        if (start.disabled) return;
        start.disabled = true;
        try {
          const argv = batteryArgv(paths);
          const { id: next } = await rpc.request.startJob({ command: BATTERY_COMMAND, argv });
          go({ kind: "run", id: next });
        } catch (e) {
          error.textContent = (e as Error).message;
          start.disabled = false;
        }
      },
    );
    start.disabled = paths.length === 0;
    return el(
      "div",
      { className: "actions-row" },
      start,
      el("span", {
        className: "note",
        textContent: paths.length === 0
          ? "Tick checkpoints to read them side by side on the same prompts: two make an A/B."
          : `${paths.length} picked. It queues behind any running GPU job.`,
      }),
      error,
    );
  };

  /** A finished battery: each prompt in a row, each checkpoint's completion in a column. */
  const renderBattery = async (r: JobState) => {
    if (!readsAsBattery(r) || r.status !== "succeeded") return;
    const { lines } = await rpc.request.getRunLog({ id, tail: 1_000_000 });
    try {
      const report = parseBatteryReport(
        lines.filter((l: LogLine) => l.stream === "out").map((l: LogLine) => l.text).join("\n"),
      );
      mark("battery", true);
      batteryBox.replaceChildren(
        el("h2", { textContent: "Side by side" }),
        el("p", { className: "note", textContent: batteryDecoding(report) }),
        el(
          "table",
          { className: "table side-by-side" },
          el(
            "thead",
            {},
            el(
              "tr",
              {},
              ...["prompt", ...batteryHeadings(report)].map((t) => el("th", { textContent: t })),
            ),
          ),
          el(
            "tbody",
            {},
            ...report.prompts.map((p, i) =>
              el(
                "tr",
                {},
                el("td", { className: "prompt", textContent: p }),
                ...report.checkpoints.map((c) => el("td", { textContent: c.completions[i] })),
              )
            ),
          ),
        ),
      );
    } catch (e) {
      mark("battery", false);
      batteryBox.replaceChildren(
        note(`The battery output could not be read: ${(e as Error).message}`, "error"),
      );
    }
  };

  const renderCheckpoints = () => {
    if (!TRAINS.has(r0.command)) return;
    mark("checkpoints", checkpoints.length > 0);
    const prune = checkpointPrune(checkpoints, runOut);
    const ended = current.status !== "queued" && current.status !== "running";
    const rows = checkpoints.map((c) =>
      el(
        "tr",
        {},
        el(
          "td",
          {},
          c.exists
            ? el("input", {
              type: "checkbox",
              checked: picked.has(c.path),
              title: "pick for the prompt battery",
              onchange: (e: Event) => {
                if ((e.target as HTMLInputElement).checked) picked.add(c.path);
                else picked.delete(c.path);
                renderCheckpoints();
              },
            })
            : null,
        ),
        el("td", { textContent: String(c.step) }),
        el("td", { className: "mono", textContent: basename(c.path), title: c.path }),
        el("td", { textContent: c.exists ? `${c.sizeMB} MB` : "–" }),
        el("td", { textContent: c.loss === null ? "–" : c.loss.toFixed(3) }),
        el("td", { textContent: when(c.at) || "–" }),
        el(
          "td",
          {},
          ...kids(
            c.exists
              ? button("Open", () => go({ kind: "model", path: c.path }), "button small")
              : null,
            c.exists && ended && !c.final
              ? button("Resume", () => void resumeFrom(c), "button small")
              : null,
            c.exists && ended && !c.final
              ? button("Resume into a new file", () => void resumeIntoNewFile(c), "button small")
              : null,
            c.exists
              ? button("Delete", () => void deleteCheckpoint(c), "button small danger")
              : el("span", { className: "note", textContent: "overwritten by a later one" }),
          ),
        ),
      )
    );
    ckptBox.replaceChildren(...kids(
      el("h2", { textContent: "Checkpoints" }),
      rows.length
        ? el(
          "table",
          { className: "table" },
          el(
            "thead",
            {},
            el(
              "tr",
              {},
              ...["", "step", "file", "size", "loss", "time", ""].map((t) =>
                el("th", { textContent: t })
              ),
            ),
          ),
          el("tbody", {}, ...rows),
        )
        : el("p", {
          className: "note",
          textContent: "No checkpoint yet. A run writes one every --checkpoint-every steps.",
        }),
      rows.length ? batteryRow() : null,
      prune.reason ? note(prune.reason) : prune.doomed.length > 0
        ? el(
          "div",
          { className: "actions-row" },
          button("Delete all but the latest", () => void pruneAllButLatest(), "button danger"),
        )
        : null,
      rows.length && !r0.argv.includes("--keep-checkpoints")
        ? note(
          "Each checkpoint overwrites the same file, so only the latest can be opened. Add --keep-checkpoints before the run to keep every one. Each kept save adds one GGUF copy; the single .optstate sidecar is overwritten in place.",
        )
        : null,
      rows.length && r0.argv.includes("--keep-checkpoints")
        ? note(
          "Each kept save adds one GGUF copy; the single .optstate sidecar is overwritten in place. Deleting the canonical output also removes its sidecar; a step file has no sidecar unless one was placed beside it. Files copied aside with the same name pattern also appear here.",
        )
        : null,
    ));
  };

  const appendLog = (lines: LogLine[]) => {
    const atBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 24;
    for (const l of lines) {
      log.append(el("div", { className: l.stream === "err" ? "err" : "", textContent: l.text }));
    }
    while (log.childElementCount > LOG_LINES) log.firstElementChild!.remove();
    if (atBottom) log.scrollTop = log.scrollHeight;
  };

  renderHead(r0);
  renderBar();
  /** What the page loads when it opens; a link's section is scrolled to once they are in. */
  const loads: Promise<unknown>[] = [renderBattery(r0), renderFailure(r0)];
  if (TRAINS.has(r0.command)) {
    chart = new LossChart();
    chartBox.append(el("h2", { textContent: "Loss" }), chart.element);
    if (r0.lastStep) mark("loss", true);
    const seriesLoaded = rpc.request.getRunSeries({ id }).then((s) => {
      if (s.series.steps.length > 0) mark("loss", true);
      checkpoints = s.checkpoints;
      runShape ??= s.run;
      chart!.setRun(runShape, timeAnchors(state.runs.get(id) ?? r0));
      chart!.set(s.series, s.checkpoints.map((c) => c.step), s.heldOut);
      const last = s.series.steps.at(-1) ?? -Infinity;
      const lastCkpt = s.checkpoints.at(-1)?.step ?? -Infinity;
      const lastEval = s.heldOut.steps.at(-1) ?? -Infinity;
      for (const p of early ?? []) {
        if ("baseline" in p) {
          if (p.step > lastEval) chart!.addHeldOut(p);
        } else if (p.ckpt && p.step > lastCkpt) chart!.addCheckpoint(p.step);
        else if (!p.ckpt && p.step > last) chart!.add(p.step, p.loss);
      }
      early = null;
      renderCheckpoints();
    });
    loads.push(seriesLoaded);
  }

  const stop = listen({
    jobUpdate: (job) => {
      if (job?.id !== id) return;
      const before = current;
      current = job;
      chart?.setRun(runShape, timeAnchors(job));
      if (job.status !== before.status) void renderFailure(job);
      renderHead(job);
      // Row Resume buttons appear only once the run has ended.
      if (job.status !== before.status && TRAINS.has(job.command)) renderCheckpoints();
      if (job.status !== before.status) void renderBattery(job);
      if (TRAINS.has(job.command) && checkpointRowsStale(checkpoints.length, before, job)) {
        void rpc.request.getRunSeries({ id }).then((s) => {
          checkpoints = s.checkpoints;
          renderCheckpoints();
        });
      }
    },
    jobLines: (jobId, from, lines) => {
      if (jobId !== id || logState.loading) return;
      // Lines already in the tail fetched when the view opened are skipped.
      const fresh = lines.slice(Math.max(0, logState.total - from));
      logState.total = Math.max(logState.total, from + lines.length);
      appendLog(fresh);
      for (const l of fresh) {
        const s = parseStepLine(l.text);
        if (s && chart) mark("loss", true);
        const c = parseCkptLine(l.text);
        const e = parseEvalLine(l.text);
        if (early && s) early.push({ step: s.step, loss: s.loss, ckpt: false });
        else if (early && c) early.push({ step: c.step, loss: c.loss, ckpt: true });
        else if (early && e) early.push(e);
        else if (s) chart?.add(s.step, s.loss);
        else if (c) chart?.addCheckpoint(c.step);
        else if (e) chart?.addHeldOut(e);
        else if (!runShape) {
          runShape = parseRunLine(l.text);
          if (runShape) chart?.setRun(runShape, timeAnchors(state.runs.get(id) ?? r0));
        }
      }
    },
  });

  const logLoaded = rpc.request.getRunLog({ id, tail: LOG_LINES }).then(({ lines, total }) => {
    appendLog(lines);
    logState.total = total;
    logState.loading = false;
    log.scrollTop = log.scrollHeight;
  });
  loads.push(logLoaded);

  let open = true;
  // A section the run does not have leaves the page at the top, as with none.
  if (section) {
    void Promise.allSettled(loads).then(() => {
      if (open && runSections(has).includes(section)) jump(section, "auto");
    });
  }

  return () => {
    open = false;
    stop();
    chart?.dispose();
  };
}
