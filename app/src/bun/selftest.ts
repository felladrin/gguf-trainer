// The self-test: the app drives its own window through the real UI, the way a
// person would, and writes what it saw to a results file. Inert unless
// GGUF_TRAINER_APP_SELFTEST names that file. app/scripts/selftest.ts runs it.
//
// The main process cannot read the page, and executeJavascript returns nothing,
// so the driver below is sent into the window as source and reports each step
// back over the app's own RPC (the selftest* messages). It clicks the buttons a
// person clicks and types where a person types; nothing calls the view code.

import { appendFileSync, mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { SelftestStep } from "../shared/rpc.ts";

export interface Selftest {
  /** The results file: one JSON object per line. */
  results: string;
  /** A fresh folder for the app's own data (runs, recipes, settings). */
  userData: string;
  /** A fresh workspace folder, never the owner's Documents. */
  workspace: string;
  /** The small .txt the scratch guide trains on, written into the workspace. */
  corpus: string;
  /**
   * About 60 tokens, too few for one training window, so a guide's Train step fails on it
   * when it runs. Its 240 bytes are more than a window, so a dry run that bounds an
   * untokenized .txt by its bytes still passes it, and the guide leaves Run on.
   */
  tinyCorpus: string;
}

/** The self-test's folders and its corpus, or null when the app runs normally. */
export function selftestSetup(results: string | undefined): Selftest | null {
  if (!results) return null;
  const base = mkdtempSync(join(tmpdir(), "gguf-trainer-selftest-"));
  const userData = join(base, "userdata");
  const workspace = join(base, "workspace");
  mkdirSync(userData, { recursive: true });
  mkdirSync(workspace, { recursive: true });
  // A file inspect cannot read, for the Models page to list with its error.
  writeFileSync(join(workspace, "broken.gguf"), "not a GGUF file");
  // Plain words in varied order: enough for a vocabulary and a few hundred
  // training windows, small enough that every step takes seconds.
  const words =
    "the cat sat on a mat while the dog ran far over red hills and blue seas to find a small ball"
      .split(" ");
  let seed = 7;
  const next = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
  const corpus = join(workspace, "selftest-corpus.txt");
  writeFileSync(
    corpus,
    Array.from({ length: 60_000 }, () => words[Math.floor(next() * words.length)]).join(" "),
  );
  const tinyCorpus = join(workspace, "selftest-tiny.txt");
  writeFileSync(tinyCorpus, "the cat sat ".repeat(20));
  // Preset files a person could copy in from elsewhere, for Home to list as
  // unusable, each with its reason.
  const presets = join(userData, "presets");
  mkdirSync(presets, { recursive: true });
  const preset = (steps: object, recipe = "scratch") =>
    JSON.stringify({ format: 1, name: "copied", recipe, steps });
  writeFileSync(
    join(presets, "writes-outside.json"),
    preset({ pretrain: { out: "<project>/../../x.gguf" } }),
  );
  writeFileSync(
    join(presets, "other-base.json"),
    preset({ pretrain: { resume: "/elsewhere/other.gguf" } }, "continue"),
  );
  writeFileSync(join(presets, "too-big.json"), preset({}) + " ".repeat(300 * 1024));
  writeFileSync(results, "");
  return { results, userData, workspace, corpus, tinyCorpus };
}

/** Append one record to the results file. */
export function record(t: Selftest, entry: Record<string, unknown>) {
  appendFileSync(t.results, JSON.stringify({ at: new Date().toISOString(), ...entry }) + "\n");
}

/** How often the main process advances the driver's clock. */
export const TICK_MS = 100;
/** Sent every TICK_MS while the driver runs. */
export const TICK_JS = "window.__ggufSelftestTick?.()";

/** The JavaScript that runs the driver in the window. */
export function driverSource(cfg: DriverConfig): string {
  return `(${driver.toString()})(${JSON.stringify(cfg)});`;
}

export interface DriverConfig {
  corpus: string;
  tinyCorpus: string;
  /** Every command `help --json` lists, for the all-commands check. */
  commands: string[];
}

/**
 * Runs inside the window. Self-contained, since it is sent as source: it uses
 * nothing from outside its own body but the DOM and the hook the window
 * installs in self-test mode (index.ts).
 */
async function driver(cfg: DriverConfig): Promise<void> {
  const hook = (window as unknown as {
    __ggufSelftest: { step(s: SelftestStep): void; done(): void };
  }).__ggufSelftest;
  // The driver's clock is the main process, not setTimeout: WKWebView throttles
  // a covered or hidden window's timers until a 60 s wait never ends (measured:
  // 3 minutes with no timeout firing), while the main process's ticks
  // (TICK_JS, every TICK_MS) arrive whatever the window's state.
  const waiting: (() => void)[] = [];
  (window as unknown as { __ggufSelftestTick: () => void }).__ggufSelftestTick = () => {
    for (const resolve of waiting.splice(0)) resolve();
  };
  const sleep = () => new Promise<void>((resolve) => waiting.push(resolve));
  const text = (e: Element | null | undefined) =>
    (e?.textContent ?? "").replace(/\s+/g, " ").trim();
  const main = () => document.getElementById("main")!;
  const until = async <T>(
    what: string,
    get: () => T | null | undefined | false,
    ms = 60_000,
  ): Promise<T> => {
    const end = Date.now() + ms;
    for (;;) {
      const v = get();
      if (v) return v;
      if (Date.now() > end) {
        throw new Error(
          `timed out after ${ms / 1000}s waiting for ${what}. The page says: ${
            text(main()).slice(0, 400)
          }`,
        );
      }
      await sleep();
    }
  };
  const buttonNamed = (name: string, root: ParentNode = document) =>
    [...root.querySelectorAll("button")].find((b) => text(b) === name && !b.disabled);
  const click = async (what: string, find: () => Element | null | undefined, ms?: number) => {
    const target = await until(what, find, ms);
    (target as HTMLElement).click();
    return target;
  };
  const fill = (input: HTMLInputElement | HTMLTextAreaElement, value: string) => {
    input.value = value;
    input.dispatchEvent(new Event("input", { bubbles: true }));
  };
  const heading = () => text(main().querySelector("h1"));
  const status = () => text(main().querySelector(".page-head .badge"));
  const logLines = () => [...main().querySelectorAll(".log > div")].map((d) => d.textContent ?? "");
  const stepOf = (line: string) => {
    const m = /^\s*step\s+(\d+)\s/.exec(line);
    return m ? Number(m[1]) : null;
  };
  const panelTitle = () => text(main().querySelector(".step-panel h2"));
  const ACTIVE = new Set(["running", "queued", "waiting for the GPU"]);
  /** Wait for the open run view's job to end; how many step lines arrived while it ran. */
  const followRun = async (command: string, ms: number) => {
    await until(`the ${command} run view`, () => heading() === command);
    let live = 0;
    const end = await until(`${command} to end`, () => {
      const s = status();
      if (s === "running") {
        live = Math.max(
          live,
          logLines().filter((l) => stepOf(l) !== null).length,
        );
      }
      return s && !ACTIVE.has(s) ? s : null;
    }, ms);
    return { end, live };
  };
  /** Wait for the guide's current job step to succeed and the guide to move to `next`. */
  const stepDone = (command: string, next: string, ms: number) =>
    until(`${command} to finish and the guide to move on`, () => {
      if (panelTitle().startsWith(next)) return true;
      const s = text(main().querySelector(".run-box .badge"));
      if (/failed|cancelled|ended/.test(s)) throw new Error(`${command} ${s}`);
      return null;
    }, ms);
  /** The chart's text alternative: "...: N points ..., K checkpoints". */
  const chartCounts = () => {
    const label = main().querySelector(".chart-canvas")?.getAttribute("aria-label") ?? "";
    const points = Number(/(\d+) points?/.exec(label)?.[1] ?? 0);
    const ckpts = Number(/(\d+) checkpoints?/.exec(label)?.[1] ?? 0);
    return { label, points, ckpts };
  };

  const steps: [string, string, () => Promise<{ pass: boolean | null; evidence: string }>][] = [
    ["a", "Home renders the six guide cards and the empty state", async () => {
      const cards = await until("the guide cards", () => {
        const c = [...main().querySelectorAll(".cards .card")];
        return c.length ? c : null;
      });
      const empty = text(main().querySelector(".empty-state"));
      const titles = cards.map((c) => text(c.querySelector(".card-title")));
      return {
        pass: cards.length === 6 && /No runs yet/.test(empty) &&
          !!buttonNamed("Check my setup", main()),
        evidence: `${cards.length} cards: ${titles.join(" | ")}. Empty state: "${empty}"`,
      };
    }],

    ["b", "Check my setup runs a real demo job, live, to succeeded", async () => {
      await click(
        "Check my setup",
        () => buttonNamed("Check my setup", main().querySelector(".empty-state") ?? main()),
      );
      await click("Run this step", () => buttonNamed("Run this step", main()));
      await click("Open the run", () => buttonNamed("Open the run", main()));
      const { end, live } = await followRun("demo", 300_000);
      const steps = logLines().filter((l) => stepOf(l) !== null).map((l) => l.trim());
      return {
        pass: end === "succeeded" && live > 0,
        evidence: `ended "${end}"; ${live} step line(s) on screen while it ran; step lines: ${
          steps.join(" / ")
        }; last line: "${logLines().at(-1)?.trim()}"`,
      };
    }],

    ["c", "Advanced: all commands has a form for every command", async () => {
      const details = document.querySelector("details.advanced") as HTMLDetailsElement;
      (details.querySelector("summary") as HTMLElement).click();
      await until("the command list to open", () => details.open);
      const navs = [...details.querySelectorAll("#commands .nav-item")] as HTMLElement[];
      const missing: string[] = [];
      const noForm: string[] = [];
      for (const name of cfg.commands) {
        const b = navs.find((x) => text(x) === name);
        if (!b) {
          missing.push(name);
          continue;
        }
        b.click();
        const ok = await until(
          `the ${name} form`,
          () => !!main().querySelector("form.page") && !!buttonNamed(`Run ${name}`, main()),
          5000,
        ).catch(() => false);
        if (!ok) noForm.push(name);
      }
      return {
        pass: missing.length === 0 && noForm.length === 0 && navs.length === cfg.commands.length,
        evidence: `${cfg.commands.length} commands in help --json, ${navs.length} in the list, ` +
          `${cfg.commands.length - missing.length - noForm.length} forms with a Run button` +
          (missing.length ? `; not listed: ${missing.join(", ")}` : "") +
          (noForm.length ? `; no form: ${noForm.join(", ")}` : ""),
      };
    }],

    ["d", "Train a new model from scratch: own .txt, Tiny, train", async () => {
      await click("Home", () => buttonNamed("Home", document.getElementById("top-nav")!));
      await click(
        "the scratch guide card",
        () =>
          [...main().querySelectorAll(".card")].find((c) =>
            text(c.querySelector(".card-title")) === "Train a new model from scratch"
          ),
      );
      fill(
        await until(
          "the project name",
          () => document.getElementById("project"),
        ) as HTMLInputElement,
        "selftest",
      );
      await click("Start", () => buttonNamed("Start", main()));
      await click("Use my own .txt file", () => document.getElementById("mode-alt"));
      const txt = await until(
        "the .txt field",
        () =>
          [...main().querySelectorAll(".field")]
            .find((f) => text(f.querySelector("label")).startsWith("Text file"))
            ?.querySelector("input"),
      );
      fill(txt, cfg.corpus);
      await click("Run this step (text)", () => buttonNamed("Run this step", main()));
      await stepDone("text", "2.", 300_000);
      await click("the Tiny size", () => document.getElementById("size-tiny"));
      await click("Continue", () => buttonNamed("Continue", main()));
      await until("the train step", () => panelTitle() === "3. Train");
      const command = text(main().querySelector(".step-panel .command-line"));
      // The dry run's checks show before Run is offered (#217). The self-test never
      // measures the machine, so the plan has the CLI's own no-ETA line.
      const planShown = () => text(main().querySelector(".step-panel .preflight .plan")) || null;
      const failShown = () =>
        text(main().querySelector(".step-panel .preflight .callout.error")) || null;
      await until("the run's checks", planShown, 120_000);
      // A shape that cannot run turns Run off and shows its fix; setting it back turns Run on.
      const seqLen = await until(
        "the seq-len field",
        () => main().querySelector<HTMLInputElement>('.step-panel input[id^="f-seq-len-"]'),
      );
      fill(seqLen, "4194304");
      const fail = await until("a FAIL with its fix", failShown, 120_000);
      const runOff = buttonNamed("Run this step", main()) === undefined;
      fill(seqLen, "128");
      const plan = await until(
        "the checks to pass again",
        () => !failShown() && planShown(),
        120_000,
      );
      const checks = [...main().querySelectorAll(".step-panel .preflight .checks li")]
        .map((li) => text(li));
      await click("Run this step (train)", () => buttonNamed("Run this step", main()));
      await click("Open the run", () => buttonNamed("Open the run", main()));
      const { end, live } = await followRun("pretrain", 600_000);
      const chart = await until("the chart to show its points", () => {
        const c = chartCounts();
        return c.points > 0 ? c : null;
      }, 10_000).catch(() => chartCounts());
      const rows = main().querySelectorAll(".section table tbody tr").length;
      return {
        pass: end === "succeeded" && chart.points > 0 && chart.ckpts > 0 && rows > 0 &&
          plan.includes("no ETA: no measured rate") && checks.length > 0 && runOff &&
          fail.includes("Fix:"),
        evidence:
          `command: ${command}; with --seq-len 4194304: Run ${
            runOff ? "off" : "ON"
          }, "${fail}"; checks: ${checks.join(" | ")}; plan: ${plan}; ` +
          `ended "${end}"; ${live} step line(s) seen live; ` +
          `chart: "${chart.label}"; ${rows} checkpoint row(s)`,
      };
    }],

    ["e", "The model page shows the inspect fields, and Chat generates", async () => {
      await click("Open the model", () => buttonNamed("Open the model", main()));
      const facts = await until("the model facts", () => {
        const s = [...main().querySelectorAll(".stats.facts .stat")];
        return s.length ? s : null;
      });
      const shown = facts.map((f) =>
        `${text(f.querySelector(".stat-label"))}: ${text(f.querySelector(".stat-value"))}`
      );
      await click("Chat", () => buttonNamed("Chat", main()));
      const prompt = await until("the prompt box", () => document.getElementById("chat-prompt"));
      fill(prompt as HTMLTextAreaElement, "the cat");
      await click("Generate", () => buttonNamed("Generate", main()));
      const out = await until("the generated text", () => {
        const err = main().querySelector(".turn-error");
        if (err) throw new Error(text(err));
        const o = main().querySelector(".turn-output:not(.pending)");
        return o ? { text: text(o) } : null;
      }, 300_000);
      return {
        pass: shown.some((f) => f.startsWith("Architecture: gemma3")) &&
          shown.some((f) => /^Parameters: \d/.test(f)) && out.text.length > 0,
        evidence: `${shown.join("; ")}. Generated: "${out.text.slice(0, 200)}"`,
      };
    }],

    ["f", "Cancel saves a checkpoint, and Resume continues from it", async () => {
      // A longer run from the trained one: its run page, Edit and run, more steps.
      const runs = [...document.querySelectorAll("#runs .nav-item")] as HTMLElement[];
      await click("the pretrain run", () => runs.find((b) => text(b).startsWith("pretrain")));
      await click("Edit and run", () => buttonNamed("Edit and run", main()));
      const input = (flag: string) =>
        main().querySelector(`input[id^="f-${flag}-"]`) as HTMLInputElement | null;
      // Big enough that saving takes a moment, as it does for a real model: at
      // the Tiny shape the save and the exit beat the window's next render.
      fill(await until("the --steps field", () => input("steps")), "300");
      fill(await until("the --hidden field", () => input("hidden")), "768");
      fill(await until("the --layers field", () => input("layers")), "8");
      fill(await until("the --head-dim field", () => input("head-dim")), "64");
      fill(await until("the --out field", () => input("out")), "selftest/models/long.gguf");
      await click("Run pretrain", () => buttonNamed("Run pretrain", main()));
      await until(
        "the long run view",
        () => heading() === "pretrain" && status() === "running",
        120_000,
      );
      await until(
        "three step lines",
        () => logLines().filter((l) => stepOf(l) !== null).length >= 3,
        300_000,
      );
      // Caught as it renders: the state lasts only as long as the save does.
      let saving = "";
      const seen = new MutationObserver(() => {
        const t = text(main().querySelector(".cancel-row span"));
        if (!saving && /Saving a checkpoint/.test(t)) saving = t;
      });
      seen.observe(main(), { childList: true, subtree: true, characterData: true });
      await click(
        "Cancel",
        () => buttonNamed("Cancel", main().querySelector(".cancel-row") ?? main()),
      );
      const end = await until("the cancelled run to end", () => {
        const s = status();
        return s && !ACTIVE.has(s) ? s : null;
      }, 300_000);
      seen.disconnect();
      const ckpt = logLines().map((l) => /\[ckpt @ (\d+)\]/.exec(l)).filter((m) => m).at(-1);
      const n = ckpt ? Number(ckpt[1]) : null;
      await click(
        "Resume from the last checkpoint",
        () => buttonNamed("Resume from the last checkpoint", main()),
      );
      await until("the resumed run view", () => {
        const cmd = text(main().querySelector(".command-line"));
        return heading() === "pretrain" && cmd.includes("--start-step") && ACTIVE.has(status());
      }, 60_000);
      const resumedCmd = text(main().querySelector(".command-line"));
      const first = await until("the resumed run's first step line", () => {
        const l = logLines().find((x) => stepOf(x) !== null);
        return l ? stepOf(l)! + 1 : null; // + 1: step 0 is a real step, and 0 is falsy
      }, 300_000) - 1;
      // Stopped again so nothing is left running when the app quits.
      await click(
        "Cancel (resumed)",
        () => buttonNamed("Cancel", main().querySelector(".cancel-row") ?? main()),
      );
      const end2 = await until("the resumed run to end", () => {
        const s = status();
        return s && !ACTIVE.has(s) ? s : null;
      }, 300_000);
      return {
        // [ckpt @ n] is written after step n, so the resume trains on from n + 1.
        pass: saving !== "" && end === "cancelled" && n !== null && first === n + 1 &&
          resumedCmd.includes(`--start-step ${n}`),
        evidence: `while stopping: "${saving}"; ended "${end}" with [ckpt @ ${n}]; resumed as: ` +
          `${resumedCmd}; its first step line is step ${first}, the one after the checkpoint; ` +
          `then cancelled: "${end2}"`,
      };
    }],

    ["g", "Colors as the system theme sets them (reported, not asserted)", async () => {
      const dark = matchMedia("(prefers-color-scheme: dark)").matches;
      const bg = getComputedStyle(document.body).backgroundColor;
      const side = getComputedStyle(document.querySelector(".sidebar")!).backgroundColor;
      // How late a 50 ms timer fires in this window now, for the throttling note above.
      const t0 = Date.now();
      let fired: number | null = null;
      setTimeout(() => (fired = Date.now() - t0), 50);
      await until("a 50 ms timer", () => fired !== null || Date.now() - t0 > 10_000, 20_000);
      return {
        pass: null,
        evidence: `prefers-color-scheme: ${dark ? "dark" : "light"}; body background ${bg}; ` +
          `sidebar background ${side}; a 50 ms setTimeout fired after ${
            fired === null ? "more than 10 s" : `${fired} ms`
          }`,
      };
    }],

    [
      "h",
      "The run page's section bar jumps and stays in view; a failed guide step opens at its Log",
      async () => {
        const bar = () => main().querySelector(".section-bar");
        const barLabels = () => [...(bar()?.querySelectorAll("button") ?? [])].map(text).join(",");
        const top = (e: Element | null) => Math.round(e?.getBoundingClientRect().top ?? NaN);
        /** How far a section's top sits below the bar's bottom edge, in px. */
        const belowBar = (id: string) =>
          top(document.getElementById(id)) - Math.round(bar()!.getBoundingClientRect().bottom);
        const jumpTo = async (label: string, id: string) => {
          await click(`${label} in the bar`, () => buttonNamed(label, bar() ?? main()));
          // Smooth scrolling: settled when the section has not moved for three ticks.
          let last = NaN;
          let still = 0;
          return await until(`the ${label} section to settle`, () => {
            const b = belowBar(id);
            still = b === last ? still + 1 : 0;
            last = b;
            return still >= 3 ? { below: b, scrollTop: Math.round(main().scrollTop) } : null;
          }, 10_000);
        };
        // Step d's run: the oldest pretrain, trained to the end, with checkpoints.
        await click(
          "the trained pretrain run",
          () =>
            ([...document.querySelectorAll("#runs .nav-item")] as HTMLElement[])
              .filter((b) => text(b).startsWith("pretrain")).at(-1),
        );
        const trained = await until(
          "the bar to list the trained run's sections",
          () => barLabels() === "Overview,Loss,Checkpoints,Log" && barLabels(),
          10_000,
        ).catch(() => barLabels());
        const ckpts = await jumpTo("Checkpoints", "run-checkpoints");
        const logged = await jumpTo("Log", "run-log");
        const sticky = top(bar()) - top(main());
        const overview = await jumpTo("Overview", "run-overview");

        await click("Home", () => buttonNamed("Home", document.getElementById("top-nav")!));
        await click(
          "the scratch guide card",
          () =>
            [...main().querySelectorAll(".card")].find((c) =>
              text(c.querySelector(".card-title")) === "Train a new model from scratch"
            ),
        );
        fill(
          await until(
            "the project name",
            () => document.getElementById("project"),
          ) as HTMLInputElement,
          "fails",
        );
        await click("Start", () => buttonNamed("Start", main()));
        await click("Use my own .txt file", () => document.getElementById("mode-alt"));
        fill(
          await until(
            "the .txt field",
            () =>
              [...main().querySelectorAll(".field")]
                .find((f) => text(f.querySelector("label")).startsWith("Text file"))
                ?.querySelector("input"),
          ),
          cfg.tinyCorpus,
        );
        await click("Run this step (text)", () => buttonNamed("Run this step", main()));
        await stepDone("text", "2.", 60_000);
        await click("the Tiny size", () => document.getElementById("size-tiny"));
        await click("Continue", () => buttonNamed("Continue", main()));
        await until("the train step", () => panelTitle() === "3. Train");
        await click("Run this step (train)", () => buttonNamed("Run this step", main()));
        const failed = await until(
          "the train step to fail",
          () => /failed/.test(text(main().querySelector(".run-box .badge"))),
          300_000,
        ).catch(() => false);
        await click("Open the run", () => buttonNamed("Open the run", main()));
        await until(
          "the failed run view",
          () => heading() === "pretrain" && status().startsWith("failed"),
        );
        const scrolls = main().scrollHeight > main().clientHeight;
        // In view: the Log heading at or below the bar, and the box and the log's start above
        // the window's bottom. A page too short to scroll shows it without moving.
        const landed = await until("the page to open at its Log", () => {
          const b = belowBar("run-log");
          const bottom = Math.round(main().getBoundingClientRect().bottom);
          const inView = b >= 0 && top(document.querySelector("#run-log .log")) + 40 <= bottom;
          return inView && (!scrolls || main().scrollTop > 0)
            ? { below: b, scrollTop: Math.round(main().scrollTop) }
            : null;
        }, 10_000).catch(() => null);
        const failedBar = barLabels();
        return {
          pass: trained === "Overview,Loss,Checkpoints,Log" && ckpts.below >= 0 &&
            ckpts.below <= 24 && ckpts.scrollTop > 0 && logged.below >= 0 && sticky === 0 &&
            overview.scrollTop === 0 && failed && landed !== null && failedBar === "Overview,Log",
          evidence: `trained run's bar: ${trained}; Checkpoints lands ${ckpts.below}px below the ` +
            `bar (scrollTop ${ckpts.scrollTop}); Log ${logged.below}px below it (scrollTop ` +
            `${logged.scrollTop}), the bar ${sticky}px from the top of the page area; Overview ` +
            `back to scrollTop ${overview.scrollTop}. The guide's Train step on about 60 tokens ` +
            `${failed ? "failed" : "did not fail"}; its run opened ${
              landed
                ? `with the Log ${landed.below}px below the bar (scrollTop ${landed.scrollTop}, page ${
                  scrolls ? "scrolls" : "too short to scroll"
                })`
                : "without the Log in view"
            }; its bar: ${failedBar}`,
        };
      },
    ],
    [
      "i",
      "Models lists the workspace's files with inspect's facts, and a row opens the model page",
      async () => {
        await click("Models", () => buttonNamed("Models", document.getElementById("top-nav")!));
        const rows = await until("every row's facts", () => {
          const r = [...main().querySelectorAll(".models tbody tr")];
          return r.length && r.every((x) => !text(x).includes("…")) ? r : null;
        }, 60_000);
        const cells = (r: Element) => [...r.querySelectorAll("td")].map(text);
        const names = rows.map((r) => cells(r)[0]);
        const at = (name: string) => names.indexOf(name);
        const trained = rows[at("selftest/models/selftest.gguf")];
        const broken = rows[at("broken.gguf")];
        const t = trained ? cells(trained) : [];
        const written = trained?.querySelector("td:last-child button");
        await click("the pretrain link in the row", () => written);
        const linked = await until(
          "the run view",
          () => heading() === "pretrain" && heading(),
          10_000,
        )
          .catch(() => heading());
        await click("Models", () => buttonNamed("Models", document.getElementById("top-nav")!));
        await click(
          "the trained model's row",
          () =>
            [...main().querySelectorAll(".models tbody tr")].find((r) =>
              text(r.querySelector("td")) === "selftest/models/selftest.gguf"
            ),
        );
        const opened = await until(
          "the model page",
          () => heading() === "selftest.gguf" && heading(),
          10_000,
        )
          .catch(() => heading());
        return {
          pass: !!trained && t[1] === "gemma3" && /^\d/.test(t[2]) && t[3] === "30 of 30" &&
            /^pretrain/.test(t[6]) && !!broken?.querySelector(".model-error") &&
            at("selftest/models/long.gguf") < at("selftest/models/selftest.gguf") &&
            at("selftest/models/selftest.gguf") < at("broken.gguf") && linked === "pretrain" &&
            opened === "selftest.gguf",
          evidence:
            `${rows.length} rows, in order: ${names.join(", ")}; selftest.gguf: ${
              t.join(" | ")
            }; ` +
            `broken.gguf: ${
              broken ? cells(broken).join(" | ") : "not listed"
            }; its pretrain link opened ` +
            `"${linked}"; a click on its row opened "${opened}"`,
        };
      },
    ],

    [
      "j",
      "A project's guide page keeps notes in its notes.md; a guide without a project has no Notes box",
      async () => {
        const guide = () =>
          [...document.querySelectorAll("#guides .nav-item")].find((b) =>
            text(b).endsWith(": fails")
          );
        const notes = () =>
          until("the Notes box, read from the file", () => {
            const b = document.getElementById("notes") as HTMLTextAreaElement | null;
            return b && !b.disabled ? b : null;
          });
        const home = async () => {
          await click("Home", () => buttonNamed("Home", document.getElementById("top-nav")!));
          await until("the home page", () => main().querySelector(".cards .card"));
        };
        // A reopened page shows a failed save's text too, so each reopen also checks that the
        // box reports no failed save.
        const errors: string[] = [];
        const errorLine = () => text(main().querySelector(".notes .field-error"));
        const first = "Run 1 failed: three words are too few for one training window.";
        const second = "Next: a longer corpus.";

        await click("the failed guide in the sidebar", guide);
        let box = await notes();
        const atFirst = box.value;
        fill(box, first);
        // The window is often not focused here, so focus() and blur() would fire nothing.
        box.dispatchEvent(new FocusEvent("blur"));
        await home();
        await click("the failed guide again", guide);
        box = await notes();
        const afterBlur = box.value;
        errors.push(errorLine());
        fill(box, `${first}\n${second}`);
        await home(); // closes the guide page without leaving the box
        await click("the failed guide a third time", guide);
        box = await notes();
        const afterClose = box.value;
        errors.push(errorLine());

        const without: string[] = [];
        for (const title of ["Check my setup", "Evaluate a model"]) {
          await home();
          await click(
            `the ${title} card`,
            () =>
              [...main().querySelectorAll(".cards .card")].find((c) =>
                text(c.querySelector(".card-title")) === title
              ),
          );
          await until(`the ${title} guide page`, () => heading() === title);
          if (!document.getElementById("notes")) without.push(title);
        }
        return {
          pass: atFirst === "" && afterBlur === first && afterClose === `${first}\n${second}` &&
            without.length === 2 && errors.every((e) => e === ""),
          evidence: `a new project's box held ${JSON.stringify(atFirst)}; after typing and ` +
            `leaving the box, the reopened page read ${JSON.stringify(afterBlur)}; after one ` +
            `more line and closing the page, it read ${JSON.stringify(afterClose)}; no Notes ` +
            `box on: ${without.join(", ") || "none"}; error line after each reopen: ${
              JSON.stringify(errors)
            }`,
        };
      },
    ],

    [
      "k",
      "A guide's settings saved as a preset, listed on Home, start a new guide with them; Home says why a copied file cannot be used",
      async () => {
        const settle = async (ticks: number) => {
          for (let i = 0; i < ticks; i++) await sleep();
        };
        await click(
          "the failed guide in the sidebar",
          () =>
            [...document.querySelectorAll("#guides .nav-item")].find((b) =>
              text(b).endsWith(": fails")
            ),
        );
        await until("its Train step", () => panelTitle() === "3. Train");
        fill(
          await until(
            "the --steps field",
            () => main().querySelector('input[id^="f-steps-"]') as HTMLInputElement | null,
          ),
          "7",
        );
        await settle(10); // the guide saves its edits 400 ms after the last one
        await click("Save as preset", () => buttonNamed("Save as preset", main()));
        fill(
          await until(
            "the preset name",
            () => document.getElementById("preset-name") as HTMLInputElement | null,
          ),
          "selftest preset",
        );
        await click("Save", () => buttonNamed("Save", main()));
        const saved = await until("the saved message", () => {
          const m = text(
            main().querySelector(".save-preset [role=status], .save-preset .field-error"),
          );
          if (/^Not saved/.test(m)) throw new Error(m);
          return /^Saved in/.test(m) ? m : null;
        });

        await click("Home", () => buttonNamed("Home", document.getElementById("top-nav")!));
        const listed = await until("the preset on Home", () => {
          const li = [...main().querySelectorAll(".presets li")].find((l) =>
            text(l).startsWith("selftest preset")
          );
          return li ? text(li) : null;
        });
        const refused = [...main().querySelectorAll(".presets li.preset-error")].map(text);
        await click("the preset", () => buttonNamed("selftest preset", main()));
        const named = text(main().querySelector(".callout"));
        fill(
          await until(
            "the project name",
            () => document.getElementById("project"),
          ) as HTMLInputElement,
          "from-preset",
        );
        await click("Start", () => buttonNamed("Start", main()));
        await click("Use my own .txt file", () => document.getElementById("mode-alt"));
        fill(
          await until(
            "the .txt field",
            () =>
              [...main().querySelectorAll(".field")]
                .find((f) => text(f.querySelector("label")).startsWith("Text file"))
                ?.querySelector("input"),
          ),
          cfg.tinyCorpus,
        );
        await click("Run this step (own file)", () => buttonNamed("Run this step", main()));
        await until("the size step", () => panelTitle().startsWith("2."));
        const tiny = (document.getElementById("size-tiny") as HTMLInputElement | null)?.checked;
        await click("Continue", () => buttonNamed("Continue", main()));
        await until("the train step", () => panelTitle() === "3. Train");
        const command = text(main().querySelector(".step-panel .command-line"));
        return {
          pass: /^Saved in .*selftest-preset\.json/.test(saved) && /--steps 7/.test(listed) &&
            tiny === true && command.includes("--steps 7") &&
            command.includes(`--data ${cfg.tinyCorpus}`) &&
            command.includes("--out from-preset/models/from-preset.gguf") &&
            refused.length === 3 &&
            /^other-base\.json .*comes from an earlier step's base/.test(refused[0]) &&
            /^too-big\.json .*more than the 256 KB/.test(refused[1]) &&
            /^writes-outside\.json .*outside the new project folder/.test(refused[2]),
          evidence: `${saved} Home: "${listed}". Its start page: "${named}". The new guide's ` +
            `size step had Tiny ${tiny ? "chosen" : "not chosen"}; its Train step: ${command}. ` +
            `Home's unusable files: ${refused.map((r) => `"${r}"`).join(", ")}`,
        };
      },
    ],
  ];

  for (const [id, name, run] of steps) {
    const page = () =>
      ` [page ${document.visibilityState}${document.hasFocus() ? ", focused" : ", not focused"}]`;
    try {
      const r = await run();
      hook.step({ id, name, pass: r.pass, evidence: r.evidence + page() });
    } catch (e) {
      hook.step({ id, name, pass: false, evidence: (e as Error).message + page() });
    }
  }
  hook.done();
}
