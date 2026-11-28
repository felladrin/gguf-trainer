// DOM helpers. Text always goes in with textContent, so nothing a job prints can
// become markup.

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  props: Partial<HTMLElementTagNameMap[K]> & { className?: string } = {},
  ...children: (Node | string | null | undefined | false)[]
): HTMLElementTagNameMap[K] {
  const node = Object.assign(document.createElement(tag), props);
  for (const c of children) if (c !== null && c !== undefined && c !== false) node.append(c);
  return node;
}

export const $ = (id: string) => document.getElementById(id)!;

/** Children for append and replaceChildren, without the empty slots of conditional ones. */
export const kids = (...xs: (Node | string | null | undefined | false)[]): (Node | string)[] =>
  xs.filter((x): x is Node | string => x !== null && x !== undefined && x !== false);

export function button(text: string, onClick: () => void, className = "button"): HTMLButtonElement {
  const b = el("button", { className, type: "button", textContent: text });
  b.onclick = onClick;
  return b;
}

export const when = (t: number | null | undefined) => (t ? new Date(t).toLocaleString() : "");

export const basename = (p: string) => p.split(/[\\/]/).filter(Boolean).pop() ?? p;

/** 1234567 -> "1.23M", for token and parameter counts. */
export function compact(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

export function badge(status: string, text = status): HTMLElement {
  return el("span", { className: `badge ${status}`, textContent: text });
}

/** A callout with a reason or a warning from agents.md. */
export function note(text: string, kind: "info" | "warn" | "error" = "info"): HTMLElement {
  return el("p", { className: `callout ${kind}`, textContent: text });
}
