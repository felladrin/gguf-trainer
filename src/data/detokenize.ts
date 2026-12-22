// Penn-Treebank tokenization damage: the rules that undo it, shared by
// scripts/detokenize-corpus.ts (which repairs a corpus) and `preview` (which
// counts the damage in what it shows). They live under src/ because the
// desktop app bundles only cli.ts and src/.
//
// Prose only: they strip leading indentation, which is damage in a detokenized
// story corpus and meaning in a code one.

/** One line, damage undone. Every rule is idempotent, so a re-run is a no-op. */
export function detokenizeLine(line: string): string {
  return line
    .replace(/``\s*/g, '"') // PTB open quote, plus the space it always trails
    .replace(/\s*''/g, '"') // PTB close quote
    .replace(/ n't\b/g, "n't") // could n't -> couldn't
    .replace(/\b(gon|wan) na\b/g, "$1na")
    .replace(/\bgot ta\b/g, "gotta")
    .replace(/\(\s+/g, "(")
    .replace(/\s+\)/g, ")")
    .replace(/\[\s+/g, "[")
    .replace(/\s+\]/g, "]")
    .replace(/^[ \t]+|[ \t]+$/g, "");
}

/** Whole-text form: per-line rules, then collapse the blank runs that stripping
 * a space-only line leaves behind. */
export function detokenize(text: string): string {
  return text
    .split("\n")
    .map(detokenizeLine)
    .join("\n")
    .replace(/\n{3,}/g, "\n\n");
}
