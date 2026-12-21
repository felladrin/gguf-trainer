// The model page: what `inspect --json` says about a GGUF, and what to do with it.

import { resumeFlagsArgv } from "../../shared/recipes.ts";
import { go, rpc } from "../app.ts";
import { openModelPicker } from "./home.ts";
import { basename, button, compact, el, kids, note } from "../dom.ts";

function fact(label: string, value: string) {
  return el(
    "div",
    { className: "stat" },
    el("div", { className: "stat-label", textContent: label }),
    el("div", { className: "stat-value small", textContent: value }),
  );
}

export function renderModel(path: string, main: HTMLElement) {
  const page = el(
    "div",
    { className: "page" },
    el("div", { className: "page-head" }, el("h1", { textContent: basename(path) })),
    el("p", { className: "summary mono", textContent: path }),
    el("p", { className: "note", textContent: "Reading the file with inspect…" }),
  );
  main.append(page);
  void rpc.request.runQuick({ args: ["inspect", "--model", path, "--json"] }).then(
    ({ code, stdout, stderr }) => {
      page.lastElementChild!.remove();
      if (code !== 0) {
        page.append(
          note(stderr.trim() || `inspect exited ${code}`, "error"),
          button("Pick another file", () => void openModelPicker()),
        );
        return;
      }
      const j = JSON.parse(stdout) as {
        bytes: number;
        parameterCount: number;
        architecture?: string;
        summary?: string;
        contextLength?: number;
        vocabSize?: number;
        chatml?: boolean;
        resume?: string;
      };
      const outputs = { base: path };
      page.append(...kids(
        el(
          "div",
          { className: "stats facts" },
          fact("Architecture", j.architecture ?? "not one this build can load"),
          fact("Parameters", compact(j.parameterCount)),
          fact(
            "Vocabulary",
            j.vocabSize === undefined ? "–" : `${j.vocabSize.toLocaleString()} tokens`,
          ),
          fact(
            "Context",
            j.contextLength === undefined ? "–" : `${j.contextLength.toLocaleString()} tokens`,
          ),
          fact("File size", `${(j.bytes / 1e6).toFixed(1)} MB`),
          fact(
            "Chat fine-tune",
            j.chatml ? "yes, its vocabulary carries ChatML" : "no, its vocabulary lacks ChatML",
          ),
        ),
        j.summary ? el("p", { className: "mono note", textContent: j.summary }) : null,
        j.resume
          ? el(
            "section",
            { className: "section" },
            el("h2", { textContent: "Flags that resume it" }),
            el("code", {
              className: "command-line",
              textContent: resumeFlagsArgv(j.resume).join(" "),
            }),
            el("p", {
              className: "note",
              textContent:
                "Continuing this model needs exactly these flags. The guides below pass them for you.",
            }),
          )
          : note(
            "This build cannot resume this file: its architecture is not one of gemma3, llama or qwen3.",
            "warn",
          ),
        el(
          "div",
          { className: "actions-row wrap" },
          button(
            "Continue training",
            () => go({ kind: "new-recipe", recipe: "continue", outputs }),
            "button primary",
          ),
          Object.assign(
            button("Fine-tune for chat", () => go({ kind: "new-recipe", recipe: "chat", outputs })),
            {
              disabled: !j.chatml,
              title: j.chatml ? "" : "Its vocabulary lacks ChatML, so chat-corpus would refuse it.",
            },
          ),
          button("Evaluate", () => go({ kind: "new-recipe", recipe: "evaluate", outputs })),
          button("Chat", () => go({ kind: "chat", model: path })),
          button("Publish", () => go({ kind: "new-recipe", recipe: "publish", outputs })),
        ),
        j.chatml ? null : note(
          "Fine-tuning for chat needs ChatML (<|im_start|>, <|im_end|>, <|endoftext|>) as single tokens in the vocabulary, and this model's vocabulary does not have them. The base tokenizer must already carry them; raw-text pretrain reserves CURRICULUM_SPECIALS inline when training a new base.",
          "warn",
        ),
      ));
    },
  );
}
