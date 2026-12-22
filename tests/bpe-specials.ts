// decode() and byteLengths() drop control tokens, and only those. BPE can learn
// a regular token that starts with `<|` (both are printable bytes, and code text
// such as Haskell's `<|` repeats them), and that token is text like any other.
// Visible specials such as `<think>` are text too: llama.cpp's parsers need them
// in the output (see CURRICULUM_SPECIALS in src/data/chat.ts).
//
// Run: bun --no-install tests/bpe-specials.ts

import { BPETokenizer } from "../src/tokenizer/bpe.ts";

let failures = 0;
function check(name: string, cond: boolean, detail = "") {
  if (!cond) failures++;
  console.log(`  ${cond ? "ok  " : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`);
}

const utf8 = (s: string) => new TextEncoder().encode(s).length;
const sum = (xs: number[]) => xs.reduce((a, b) => a + b, 0);

const tok = new BPETokenizer();
tok.train("x <|y| z ".repeat(400) + "if a <| b then c ".repeat(400), 320);
check(
  "the corpus teaches a regular token `<|` that is not a special",
  tok.idOf("<|") !== undefined && !tok.specials.includes("<|"),
  JSON.stringify(tok.specials),
);

for (const text of ["<| b then c", "a\n<|y| z", "x <|y| z", "if a <| b then c"]) {
  const ids = tok.encode(text);
  const got = tok.decode(ids);
  check(
    `${JSON.stringify(text)} round-trips through encode and decode`,
    got === text,
    JSON.stringify(got),
  );
  check(
    `${JSON.stringify(text)}: byteLengths sums to its UTF-8 length`,
    sum(tok.byteLengths(ids)) === utf8(text),
    `${sum(tok.byteLengths(ids))} vs ${utf8(text)}`,
  );
}

// A punctuation run can have the control shape and still be a regular token:
// only membership in the specials tells them apart.
const pipes = new BPETokenizer();
pipes.train("<||>\nx\n".repeat(200), 270);
check(
  "the corpus teaches a regular token `<||>` that is not a special",
  pipes.idOf("<||>") !== undefined && !pipes.specials.includes("<||>"),
  JSON.stringify(pipes.specials),
);
{
  const text = "<||>\nx";
  const ids = pipes.encode(text);
  check(
    `${JSON.stringify(text)} round-trips through encode and decode`,
    pipes.decode(ids) === text,
    JSON.stringify(pipes.decode(ids)),
  );
  check(
    `${JSON.stringify(text)}: byteLengths sums to its UTF-8 length`,
    sum(pipes.byteLengths(ids)) === utf8(text),
    `${sum(pipes.byteLengths(ids))} vs ${utf8(text)}`,
  );
}

const eot = tok.idOf("<|endoftext|>")!;
const withEot = tok.encode("a b<|endoftext|>c");
check("a control special is still encoded as one token", withEot.includes(eot));
check(
  "a control special still decodes to nothing",
  tok.decode(withEot) === "a bc",
  tok.decode(withEot),
);
check("a control special still contributes no bytes", tok.byteLengths([eot])[0] === 0);

const tags = new BPETokenizer();
tags.train("x y z ".repeat(50), 280, ["<|endoftext|>", "<think>"]);
const think = tags.idOf("<think>")!;
const reasoned = tags.encode("<think>x</think>y");
check("a visible special is encoded as one token", reasoned.includes(think));
check(
  "a visible special decodes as its text",
  tags.decode(reasoned) === "<think>x</think>y",
  tags.decode(reasoned),
);
check("a visible special contributes its bytes", tags.byteLengths([think])[0] === "<think>".length);

console.log(failures === 0 ? "=== bpe specials checks passed ===" : `=== ${failures} FAILURES ===`);
if (failures > 0) throw new Error(`${failures} bpe specials failures`);
