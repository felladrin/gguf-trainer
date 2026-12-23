// Every command the CLI exposes, in the order they appear in `help`.
//
// Adding a command means adding its module here and nowhere else: the help
// text, the JSON schema and the dispatcher all read this list.

import type { Command } from "./args.ts";
import { corpusCommand } from "../commands/corpus.ts";
import { tokenizeCommand } from "../commands/tokenize.ts";
import { previewCommand } from "../commands/preview.ts";
import { fetchModelCommand } from "../commands/fetch-model.ts";
import { chatCorpusCommand } from "../commands/chat-corpus.ts";
import { compareCorporaCommand } from "../commands/compare-corpora.ts";
import { finetuneCommand, pretrainCommand } from "../commands/pretrain.ts";
import { grpoCommand } from "../commands/grpo.ts";
import { exportCommand } from "../commands/export.ts";
import { inspectCommand } from "../commands/inspect.ts";
import { generateCommand } from "../commands/generate.ts";
import { evalLossCommand } from "../commands/eval-loss.ts";
import { evalChoiceCommand } from "../commands/eval-choice.ts";
import { batteryCommand } from "../commands/battery.ts";
import { demoCommand } from "../commands/demo.ts";
import { archsCommand } from "../commands/archs.ts";
import { rerunCommand } from "../commands/rerun.ts";
import { benchCommand } from "../commands/bench.ts";
import { styleSeedCommand } from "../commands/style-seed.ts";
import { styleRestyleCommand } from "../commands/style-restyle.ts";

export const COMMANDS: Command[] = [
  fetchModelCommand,
  corpusCommand,
  previewCommand,
  tokenizeCommand,
  chatCorpusCommand,
  styleSeedCommand,
  styleRestyleCommand,
  compareCorporaCommand,
  pretrainCommand,
  finetuneCommand,
  rerunCommand,
  grpoCommand,
  evalLossCommand,
  evalChoiceCommand,
  batteryCommand,
  generateCommand,
  inspectCommand,
  exportCommand,
  demoCommand,
  benchCommand,
  archsCommand,
];
