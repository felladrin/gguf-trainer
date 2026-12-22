// The "When something fails" table in agents.md, matched against a failed
// run's log. The app reads the table from the engine's own agents.md (staged
// beside cli.ts), so the fix it shows is the manual's text, not a copy.

export interface FailureRow {
  /** The Message cell: the printed message in backticks, or a symptom in words. */
  message: string;
  meaning: string;
  fix: string;
}

const HEADING = "## When something fails";

/** The table's body rows. A manual without the table is an error, not an empty table. */
export function parseFailureTable(manual: string): FailureRow[] {
  const at = manual.indexOf(`\n${HEADING}\n`);
  if (at < 0) throw new Error(`agents.md has no "${HEADING}" section`);
  const rows: FailureRow[] = [];
  for (const line of manual.slice(at + HEADING.length + 2).split("\n")) {
    if (line.startsWith("## ")) break;
    if (!line.startsWith("| ")) continue;
    const cells = line.split(/(?<!\\)\|/).slice(1, -1).map((c) => c.trim().replaceAll("\\|", "|"));
    if (cells.length !== 3) {
      throw new Error(`agents.md failure table row has ${cells.length} cells: ${line}`);
    }
    if (cells[0] === "Message" || /^-+$/.test(cells[0])) continue;
    rows.push({ message: cells[0], meaning: cells[1], fix: cells[2] });
  }
  if (rows.length === 0) throw new Error(`agents.md "${HEADING}" has no table rows`);
  return rows;
}

// The parts of a documented message that stand for values: <placeholders>,
// "...", a quoted name, example data in parentheses, numbers, and one-letter
// names like N or V. Everything between them must appear as written.
const VARIABLE = /<[^>]+>|\.\.\.|"[^"]*"|\([^)]*\)|\d+(?:\.\d+)?|\b[A-Z]\b/g;

const escape = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/**
 * One pattern per printed form in the Message cell: each backticked span that
 * reads as a message (it has a space, unlike a lone flag name). A symptom row
 * has none.
 */
export function failurePatterns(row: FailureRow): RegExp[] {
  const spans = [...row.message.matchAll(/`([^`]*)`/g)].map((m) => m[1]).filter((s) =>
    s.includes(" ")
  );
  return spans.map((span) => {
    let source = "";
    let last = 0;
    for (const m of span.matchAll(VARIABLE)) {
      source += escape(span.slice(last, m.index));
      const v = m[0];
      source += v.startsWith('"')
        ? '"[^"]*"'
        : v.startsWith("(")
        ? "\\(.*?\\)"
        : /^\d/.test(v)
        ? "\\d+(?:\\.\\d+)?"
        : /^[A-Z]$/.test(v)
        ? "\\S+?"
        : ".*?";
      last = m.index + v.length;
    }
    return new RegExp(source + escape(span.slice(last)));
  });
}

/**
 * The row for a failed run's log: the last `error:` line (the CLI prints every
 * failure that way) that matches a row. A notice row ("not an error: the run
 * proceeds") never explains a failure. Null when nothing matches, so an
 * unmatched failure shows only its log.
 */
export function matchFailure(rows: FailureRow[], lines: string[]): FailureRow | null {
  const candidates = rows
    .filter((r) => !r.fix.startsWith("not an error"))
    .map((r) => ({ row: r, patterns: failurePatterns(r) }));
  for (let i = lines.length - 1; i >= 0; i--) {
    if (!lines[i].startsWith("error:")) continue;
    const hit = candidates.find((c) => c.patterns.some((p) => p.test(lines[i])));
    if (hit) return hit.row;
  }
  return null;
}
