// The generate box: each prompt runs one `generate` job and shows its output.

import type { JobState } from "../../shared/jobs.ts";
import { go, listen, rpc, state } from "../app.ts";
import { basename, button, el, kids, note } from "../dom.ts";

interface Turn {
  prompt: string;
  jobId: string;
  output: string | null;
  error: string | null;
}

/** The session's prompts and outputs per model, kept while the app runs. */
const sessions = new Map<string, Turn[]>();

export function renderChat(model: string, container: HTMLElement, withTitle = true): () => void {
  const turns = sessions.get(model) ?? [];
  sessions.set(model, turns);
  const genFlags = state.schema!.commands.find((c) => c.name === "generate")!.flags;
  const maxDefault = String(genFlags.find((f) => f.name === "max-tokens")?.default ?? "60");

  const list = el("ol", { className: "turns", "ariaLive": "polite" });
  const prompt = el("textarea", {
    id: "chat-prompt",
    className: "prompt",
    rows: 4,
    placeholder: "Once upon a time",
  });
  const max = el("input", {
    id: "chat-max",
    type: "text",
    inputMode: "numeric",
    value: maxDefault,
  });
  const error = el("span", { className: "form-error", role: "alert" });
  const send = el("button", {
    className: "button primary",
    type: "submit",
    textContent: "Generate",
  });

  const renderTurns = () => {
    list.replaceChildren(
      ...turns.map((t) => {
        const run = state.runs.get(t.jobId);
        const waiting = run?.status === "queued"
          ? "Waiting for the GPU: another job is using it."
          : "Loading the model and writing…";
        return el(
          "li",
          { className: "turn" },
          el("div", { className: "turn-prompt", textContent: t.prompt }),
          t.error ? el("div", { className: "turn-error", textContent: t.error }) : el("div", {
            className: t.output === null ? "turn-output pending" : "turn-output",
            textContent: t.output ?? waiting,
          }),
          button("Open the run", () => go({ kind: "run", id: t.jobId }), "link small"),
        );
      }),
    );
  };

  const finish = async (job: JobState) => {
    const t = turns.find((x) => x.jobId === job.id);
    if (!t || t.output !== null || t.error !== null) return;
    if (job.status === "succeeded") {
      const { lines } = await rpc.request.getRunLog({ id: job.id, tail: 10_000 });
      t.output = lines.filter((l) => l.stream === "out").map((l) => l.text).join("\n");
    } else if (job.status === "failed" || job.status === "cancelled" || job.status === "ended") {
      t.error = `The run ${
        job.status === "cancelled" ? "was cancelled" : job.status === "ended" ? "ended" : "failed"
      }. Open it to see why.`;
    } else return;
    renderTurns();
  };

  const form = el(
    "form",
    { className: "chat-form" },
    el("label", { htmlFor: "chat-prompt", textContent: "Prompt" }),
    prompt,
    el(
      "div",
      { className: "actions-row wrap" },
      el("label", { htmlFor: "chat-max", className: "inline-label", textContent: "Max tokens" }),
      max,
      send,
      error,
    ),
  );
  form.onsubmit = async (e) => {
    e.preventDefault();
    const text = prompt.value;
    if (!text.trim()) {
      error.textContent = "Type a prompt first.";
      prompt.focus();
      return;
    }
    if (!/^\d+$/.test(max.value.trim()) || Number(max.value) < 1) {
      error.textContent = "Max tokens is a whole number, 1 or more.";
      max.focus();
      return;
    }
    error.textContent = "";
    // Inline, so a prompt that starts with "--" stays the prompt.
    const argv = ["--model", model, `--prompt=${text}`, "--completion-only"];
    if (max.value.trim() !== maxDefault) argv.push("--max-tokens", max.value.trim());
    const { id } = await rpc.request.startJob({ command: "generate", argv });
    turns.push({ prompt: text, jobId: id, output: null, error: null });
    prompt.value = "";
    renderTurns();
  };
  prompt.onkeydown = (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) form.requestSubmit();
  };

  container.append(...kids(
    withTitle
      ? el(
        "div",
        { className: "page-head" },
        el("h1", { textContent: "Chat" }),
        el("span", { className: "badge", textContent: "uses the GPU" }),
      )
      : null,
    el("p", { className: "summary mono", textContent: basename(model), title: model }),
    note(
      "Each prompt runs the generate command once, and each run loads the model again, so the first words take a moment. It is greedy: the same prompt gives the same text.",
    ),
    list,
    form,
  ));
  renderTurns();
  for (const t of turns) {
    const run = state.runs.get(t.jobId);
    if (run) void finish(run);
  }
  return listen({
    jobUpdate: (job) => {
      if (!job || !turns.some((t) => t.jobId === job.id)) return;
      renderTurns();
      void finish(job);
    },
  });
}
