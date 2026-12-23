// Compare evals: the recorded results of every eval-loss and eval-choice run,
// one row per checkpoint and one column per eval set, plus the trend of one set
// over steps. It reads what the runs printed; it never starts an eval.

import { compareScores, EVAL_COMMANDS, type EvalScore, trend } from "../../shared/compare.ts";
import { go, listen, rpc } from "../app.ts";
import { TrendChart } from "../chart.ts";
import { basename, button, el, kids, note, when } from "../dom.ts";

const format = (s: Pick<EvalScore, "command">, v: number) =>
  s.command === "eval-loss" ? v.toFixed(4) : `${(v * 100).toFixed(1)}%`;

export function renderCompare(main: HTMLElement) {
  const body = el("div");
  main.append(
    el(
      "div",
      { className: "page" },
      el("h1", { textContent: "Compare evals" }),
      el("p", {
        className: "summary",
        textContent:
          "Every eval-loss and eval-choice run's recorded result, side by side. A column holds only scores from the same eval set (same data, holdout, windows, length and seed; or the same task, shots and items), so each column is a fair comparison.",
      }),
      body,
    ),
  );
  let chart: TrendChart | null = null;
  let disposed = false;

  const load = async () => {
    const reads = await rpc.request.listScores({});
    if (disposed) return;
    chart?.dispose();
    chart = null;
    const scores = reads.flatMap((r) => (r.ok ? [r.score] : []));
    const skipped = reads.flatMap((r) => (r.ok ? [] : [r]));
    const c = compareScores(scores);

    const table = c.rows.length
      ? el(
        "table",
        { className: "table" },
        el(
          "thead",
          {},
          el(
            "tr",
            {},
            el("th", { textContent: "checkpoint file" }),
            el("th", { textContent: "step" }),
            ...c.sets.map((s) =>
              el("th", {
                textContent: `${s.label} ${
                  s.higherIsBetter ? "(higher is better)" : "(lower is better)"
                }`,
              })
            ),
          ),
        ),
        el(
          "tbody",
          {},
          ...c.rows.map((r) =>
            el(
              "tr",
              {},
              el("td", { className: "mono", title: r.model, textContent: basename(r.model) }),
              el("td", { textContent: r.step === null ? "unknown" : String(r.step) }),
              ...c.sets.map((set) => {
                const s = r.cells[set.key];
                if (!s) return el("td", { textContent: "–" });
                const best = set.scored > 1 && s.value === set.best;
                // The value opens the run that recorded it, at the log that printed it.
                const b = button(
                  `${format(s, s.value)}${best ? " (best)" : ""}`,
                  () => go({ kind: "run", id: s.jobId, section: "log" }),
                  `link${best ? " best" : ""}`,
                );
                b.title = `${r.model}, scored ${when(s.at)}`;
                return el("td", {}, b);
              }),
            )
          ),
        ),
      )
      : el("p", {
        className: "note",
        textContent:
          "No eval results yet. Run eval-loss or eval-choice with --json (the Evaluate guide does) and they appear here.",
      });

    const trendSets = c.sets.filter((s) => trend(c, s.key).length > 0);
    let trendBox: HTMLElement | null = null;
    if (trendSets.length) {
      chart = new TrendChart();
      const pick = el(
        "select",
        { id: "compare-set" },
        ...trendSets.map((s) => el("option", { value: s.key, textContent: s.label })),
      );
      const show = () => {
        const set = trendSets.find((s) => s.key === pick.value)!;
        chart!.set(trend(c, set.key), set.label, (v) => format(set, v));
      };
      pick.onchange = show;
      trendBox = el(
        "section",
        { className: "section" },
        el("h2", { textContent: "Over steps" }),
        el(
          "div",
          { className: "field" },
          el("label", { htmlFor: "compare-set", textContent: "Eval set" }),
          pick,
        ),
        chart.element,
      );
      queueMicrotask(show);
    }

    body.replaceChildren(...kids(
      c.noCommonSet
        ? note(
          "These checkpoints were scored on different eval sets, so no column compares two of them. Score them with the same settings to compare.",
          "warn",
        )
        : null,
      c.replaced
        ? note(
          `${c.replaced} score${
            c.replaced === 1 ? " was" : "s were"
          } replaced by a later score of the same checkpoint on the same set. The table shows the latest; the earlier runs are still in the run list.`,
        )
        : null,
      c.rows.some((r) => r.step === null)
        ? note(
          "A step reads unknown when the checkpoint has no run record (a downloaded model, or a run older than the record). Its file may have been overwritten since, so each such score is its own row and stays off the chart.",
        )
        : null,
      table,
      trendBox,
      skipped.length
        ? el(
          "section",
          { className: "section" },
          el("h2", { textContent: "Not compared" }),
          el(
            "ul",
            { className: "list" },
            ...skipped.map((s) =>
              el(
                "li",
                {},
                button(
                  `${s.command}, ${when(s.at)}`,
                  () => go({ kind: "run", id: s.jobId, section: "log" }),
                  "link",
                ),
                el("span", { className: "note", textContent: `  ${s.reason}` }),
              )
            ),
          ),
        )
        : null,
    ));
  };

  void load();
  const off = listen({
    jobUpdate: (j) => {
      if (EVAL_COMMANDS.has(j.command) && j.endedAt !== null) void load();
    },
  });
  return () => {
    disposed = true;
    off();
    chart?.dispose();
  };
}
