// The chat box: turns accumulate per model session, each request sends the whole
// conversation, and one `generate --chat --session` job per model answers the
// turns with the model loaded once, rendering each with the checkpoint's chat
// template or the default ChatML template.

import type { ChatMessage, JobState } from "../../shared/jobs.ts";
import { go, listen, rpc, state } from "../app.ts";
import { basename, button, el, kids, note } from "../dom.ts";

interface Turn {
  prompt: string;
  /** The session job that answers it, and the turn's number there. */
  jobId: string;
  turn: number;
  /** What it sent, to send again when its session ended before reading it. */
  conversation: ChatMessage[];
  maxTokens?: number;
  resent: boolean;
  output: string | null;
  error: string | null;
}

/** A session's stdout line for one turn (`generate --chat --session`). */
type ReplyLine = { turn: number; reply: string } | { turn: number; error: string };

interface ChatSession {
  turns: Turn[];
  /** Completed user/assistant turns; a failed turn leaves no assistant reply behind. */
  messages: ChatMessage[];
}

/** The session's conversation per model, kept while the app runs. */
const sessions = new Map<string, ChatSession>();
/** Guards against reading one turn's reply twice while another update arrives. */
const resolving = new Set<string>();
/** How many Chat pages each model has open: its session ends when none is left. */
const open = new Map<string, number>();

export function renderChat(model: string, container: HTMLElement, withTitle = true): () => void {
  const session = sessions.get(model) ?? { turns: [], messages: [] };
  sessions.set(model, session);
  const { turns, messages } = session;
  const genFlags = state.schema!.commands.find((c) => c.name === "generate")!.flags;
  const maxDefault = String(genFlags.find((f) => f.name === "max-tokens")?.default ?? "60");
  const idleMinutes = Number(genFlags.find((f) => f.name === "idle-seconds")?.default) / 60;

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
  let starting = false;
  const awaitingReply = () => starting || turns.some((t) => t.output === null && t.error === null);

  const renderTurns = () => {
    send.disabled = awaitingReply();
    list.replaceChildren(
      ...turns.map((t) => {
        const run = state.runs.get(t.jobId);
        const waiting = run?.status === "queued"
          ? "Waiting for the GPU: another job is using it."
          : t.turn === 1
          ? "Loading the model and writing…"
          : "Writing…";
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
    const t = turns.find((x) => x.jobId === job.id && x.output === null && x.error === null);
    const key = `${job.id}#${t?.turn}`;
    if (!t || resolving.has(key)) return;
    resolving.add(key);
    try {
      const { lines } = await rpc.request.getRunLog({ id: job.id, tail: 10_000 });
      const line = lines
        .filter((l) => l.stream === "out" && l.text.startsWith('{"turn":'))
        .map((l) => JSON.parse(l.text) as ReplyLine)
        .find((l) => l.turn === t.turn);
      if (line && "reply" in line) {
        t.output = line.reply;
        messages.push(
          { role: "user", content: t.prompt },
          { role: "assistant", content: t.output },
        );
      } else if (line) {
        t.error = `The model could not read this turn: ${line.error}`;
      } else if (job.status === "succeeded" && !t.resent) {
        // The session ended (idle, or another GPU job queued) as this turn
        // arrived, so it never read it: a new session answers it.
        const r = await rpc.request.sendChatTurn({
          model,
          messages: t.conversation,
          ...(t.maxTokens === undefined ? {} : { maxTokens: t.maxTokens }),
        });
        Object.assign(t, { jobId: r.id, turn: r.turn, resent: true });
      } else if (job.status !== "queued" && job.status !== "running") {
        t.error = `The run ${
          job.status === "cancelled"
            ? "was cancelled"
            : job.status === "failed"
            ? "failed"
            : "ended before it answered"
        }. Open it to see why.`;
      } else return;
    } finally {
      resolving.delete(key);
    }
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
    if (awaitingReply()) {
      error.textContent = "Wait for the current reply before sending another prompt.";
      return;
    }
    // The main process writes the complete conversation to a turn file in the
    // session's run folder, so a long session never grows one argv element.
    const conversation: ChatMessage[] = [...messages, { role: "user", content: text }];
    const maxTokens = max.value.trim() !== maxDefault ? Number(max.value.trim()) : undefined;
    starting = true;
    renderTurns();
    try {
      const { id, turn } = await rpc.request.sendChatTurn({
        model,
        messages: conversation,
        ...(maxTokens === undefined ? {} : { maxTokens }),
      });
      turns.push({
        prompt: text,
        jobId: id,
        turn,
        conversation,
        ...(maxTokens === undefined ? {} : { maxTokens }),
        resent: false,
        output: null,
        error: null,
      });
      prompt.value = "";
    } catch (e) {
      error.textContent = `Could not start the run: ${(e as Error).message}`;
    } finally {
      starting = false;
      renderTurns();
    }
  };
  prompt.onkeydown = (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) form.requestSubmit();
  };

  const templateNote = note("Reading the checkpoint's chat template…");
  void rpc.request.runQuick({ args: ["inspect", "--model", model, "--json", "--full"] }).then(
    ({ code, stdout }) => {
      if (code !== 0) {
        templateNote.textContent =
          "Chat template: could not read the checkpoint's metadata; generate will report why.";
        return;
      }
      try {
        const info = JSON.parse(stdout) as { metadata?: Record<string, unknown> };
        const template = info.metadata?.["tokenizer.chat_template"];
        templateNote.textContent = typeof template === "string" && template.trim()
          ? "Chat template: tokenizer.chat_template from the checkpoint"
          : "Chat template: default ChatML from src/data/chat.ts (the checkpoint carries none)";
      } catch {
        templateNote.textContent = "Chat template: inspect printed unreadable JSON.";
      }
    },
    (e) => {
      templateNote.textContent = `Chat template: could not read it (${(e as Error).message}).`;
    },
  );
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
    templateNote,
    note(
      `Each turn sends the whole conversation to one generate --chat session for this model, which loads the model once and keeps it while this page is open. The session ends after ${idleMinutes} minutes without a turn, when you leave the page, or when another GPU job is queued, and the next turn loads the model again. It is greedy: the same conversation gives the same text.`,
    ),
    list,
    form,
  ));
  renderTurns();
  for (const t of turns) {
    const run = state.runs.get(t.jobId);
    if (run) void finish(run);
  }
  const stopListening = listen({
    jobUpdate: (job) => {
      if (!job || !turns.some((t) => t.jobId === job.id)) return;
      renderTurns();
      void finish(job);
    },
  });
  open.set(model, (open.get(model) ?? 0) + 1);
  return () => {
    stopListening();
    open.set(model, open.get(model)! - 1);
    // A page that renders again (a guide that moves on) disposes and renders
    // in one go: the session ends only when no Chat page for the model is left.
    setTimeout(() => {
      if (!open.get(model)) void rpc.request.endChat({ model });
    }, 0);
  };
}
