// The live loss chart: a canvas, no library. Every point stays in memory; what
// is drawn is decimated to the canvas width (shared/runs.ts), so a 100k-step run
// costs the same to draw as a short one.

import type { TrendLine } from "../shared/compare.ts";
import { decimate, type Series, smooth } from "../shared/runs.ts";
import { basename, el } from "./dom.ts";

/** Round tick steps: 1, 2 or 5 times a power of ten, about `count` of them across the range. */
export function ticks(lo: number, hi: number, count: number): number[] {
  if (!(hi > lo)) return [lo];
  const raw = (hi - lo) / count;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * pow).find((s) => s >= raw)!;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    out.push(Number(v.toPrecision(12)));
  }
  return out;
}

const PAD = { left: 52, right: 16, top: 12, bottom: 28 };

export class LossChart {
  readonly element: HTMLElement;
  private canvas = el("canvas", { className: "chart-canvas" });
  private readout = el("div", { className: "chart-readout", role: "status" });
  private series: Series = { steps: [], losses: [] };
  private smoothed: number[] = [];
  private ckpts: number[] = [];
  private hover: number | null = null;
  private queued = false;
  private resize = new ResizeObserver(() => this.draw());

  constructor() {
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute("aria-label", "Training loss by step");
    this.element = el(
      "figure",
      { className: "chart" },
      this.canvas,
      this.readout,
      el(
        "figcaption",
        { className: "chart-legend" },
        el("span", { className: "key raw" }),
        "loss per step  ",
        el("span", { className: "key smooth" }),
        "smoothed  ",
        el("span", { className: "key ckpt" }),
        "checkpoint",
      ),
    );
    this.canvas.onmousemove = (e) => {
      this.hover = this.nearest(e.offsetX);
      this.schedule();
    };
    this.canvas.onmouseleave = () => {
      this.hover = null;
      this.schedule();
    };
    this.resize.observe(this.canvas);
  }

  dispose() {
    this.resize.disconnect();
  }

  set(series: Series, checkpoints: number[]) {
    this.series = series;
    this.ckpts = checkpoints;
    this.changed();
  }

  add(step: number, loss: number) {
    if (!Number.isFinite(loss)) return;
    this.series.steps.push(step);
    this.series.losses.push(loss);
    this.changed();
  }

  addCheckpoint(step: number) {
    this.ckpts.push(step);
    this.changed();
  }

  /**
   * The canvas's text alternative follows the data, not the drawing: a frame
   * is not drawn while the window is hidden, and a screen reader (or the
   * self-test) reads this instead.
   */
  private changed() {
    const { steps, losses } = this.series;
    const n = steps.length;
    this.canvas.setAttribute(
      "aria-label",
      n === 0
        ? "Training loss by step: no points yet"
        : `Training loss by step: ${n} point${n === 1 ? "" : "s"}, step ${steps[0]} to ${
          steps[n - 1]
        }, last loss ${losses[n - 1].toFixed(4)}, ${this.ckpts.length} checkpoint${
          this.ckpts.length === 1 ? "" : "s"
        }`,
    );
    this.schedule();
  }

  get size() {
    return this.series.steps.length;
  }

  private schedule() {
    if (this.queued) return;
    this.queued = true;
    requestAnimationFrame(() => {
      this.queued = false;
      this.draw();
    });
  }

  private geometry() {
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    const { steps } = this.series;
    const x0 = steps[0] ?? 0, x1 = Math.max(steps.at(-1) ?? 1, x0 + 1);
    return {
      w,
      h,
      x0,
      x1,
      sx: (x: number) => PAD.left + ((x - x0) / (x1 - x0)) * (w - PAD.left - PAD.right),
    };
  }

  private nearest(px: number): number | null {
    const { steps } = this.series;
    if (steps.length === 0) return null;
    const { w, x0, x1 } = this.geometry();
    const target = x0 + ((px - PAD.left) / (w - PAD.left - PAD.right)) * (x1 - x0);
    let lo = 0, hi = steps.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (steps[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo > 0 && Math.abs(steps[lo - 1] - target) < Math.abs(steps[lo] - target) ? lo - 1 : lo;
  }

  draw() {
    const dpr = window.devicePixelRatio || 1;
    const { w, h, x0, x1, sx } = this.geometry();
    if (w === 0 || h === 0) return;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    const g = this.canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const css = getComputedStyle(this.canvas);
    const color = (v: string) => css.getPropertyValue(v).trim();
    g.font = `11px ${getComputedStyle(document.body).fontFamily}`;

    const { steps, losses } = this.series;
    // Once per frame, not per point: O(n), and well under a millisecond at 100k.
    this.smoothed = smooth(losses);
    if (steps.length === 0) {
      g.fillStyle = color("--muted");
      g.textAlign = "center";
      g.fillText("The loss appears here once the first step finishes.", w / 2, h / 2);
      this.readout.textContent = "";
      return;
    }
    const picked = decimate(
      this.series,
      0,
      steps.length,
      Math.max(1, Math.floor(w - PAD.left - PAD.right)),
    );
    let lo = Infinity, hi = -Infinity;
    for (const i of picked) {
      lo = Math.min(lo, losses[i], this.smoothed[i]);
      hi = Math.max(hi, losses[i], this.smoothed[i]);
    }
    if (hi - lo < 1e-6) {
      lo -= 0.5;
      hi += 0.5;
    }
    const span = hi - lo;
    lo -= span * 0.05;
    hi += span * 0.05;
    const sy = (y: number) => PAD.top + (1 - (y - lo) / (hi - lo)) * (h - PAD.top - PAD.bottom);

    // Grid and ticks.
    g.strokeStyle = color("--line");
    g.fillStyle = color("--muted");
    g.lineWidth = 1;
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const t of ticks(lo, hi, 5)) {
      const y = Math.round(sy(t)) + 0.5;
      g.beginPath();
      g.moveTo(PAD.left, y);
      g.lineTo(w - PAD.right, y);
      g.stroke();
      g.fillText(t.toFixed(Math.max(0, -Math.floor(Math.log10((hi - lo) / 5)))), PAD.left - 6, y);
    }
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const t of ticks(x0, x1, Math.max(2, Math.floor(w / 110)))) {
      if (t < x0 || t > x1) continue;
      g.fillText(t >= 1e4 ? `${t / 1e3}k` : String(t), sx(t), h - PAD.bottom + 8);
    }

    // Checkpoints. Two pixels wide on a whole pixel, like the legend's key: a
    // one-pixel colored line lost its color in some image viewers, depending on
    // whether it fell on an even or an odd column, so identical markers looked
    // green or gray.
    g.strokeStyle = color("--ok");
    g.lineWidth = 2;
    g.setLineDash([4, 4]);
    for (const c of this.ckpts) {
      if (c < x0 || c > x1) continue;
      const x = Math.round(sx(c));
      g.beginPath();
      g.moveTo(x, PAD.top);
      g.lineTo(x, h - PAD.bottom);
      g.stroke();
    }
    g.setLineDash([]);
    g.lineWidth = 1;

    // Raw loss, then the smoothed line over it.
    g.strokeStyle = color("--chart-raw");
    g.lineWidth = 1;
    g.beginPath();
    picked.forEach((
      i,
      k,
    ) => (k === 0 ? g.moveTo(sx(steps[i]), sy(losses[i])) : g.lineTo(sx(steps[i]), sy(losses[i]))));
    g.stroke();
    g.strokeStyle = color("--accent");
    g.lineWidth = 2;
    g.beginPath();
    picked.forEach((
      i,
      k,
    ) => (k === 0
      ? g.moveTo(sx(steps[i]), sy(this.smoothed[i]))
      : g.lineTo(sx(steps[i]), sy(this.smoothed[i])))
    );
    g.stroke();

    // Hover.
    const i = this.hover;
    if (i !== null && i < steps.length) {
      const x = sx(steps[i]);
      g.strokeStyle = color("--muted");
      g.beginPath();
      g.moveTo(x, PAD.top);
      g.lineTo(x, h - PAD.bottom);
      g.stroke();
      g.fillStyle = color("--accent");
      g.beginPath();
      g.arc(x, sy(this.smoothed[i]), 3.5, 0, Math.PI * 2);
      g.fill();
      this.readout.textContent = `step ${steps[i]}   loss ${losses[i].toFixed(4)}   smoothed ${
        this.smoothed[i].toFixed(4)
      }`;
    } else {
      const last = steps.length - 1;
      this.readout.textContent = `${steps.length} steps   latest loss ${
        losses[last].toFixed(4)
      }   smoothed ${this.smoothed[last].toFixed(4)}`;
    }
  }
}

/** Line colors for the trend chart, in order; a sixth file reuses the first. */
const TREND_COLORS = ["--accent", "--ok", "--warn", "--bad", "--muted"];

/**
 * Recorded eval scores over steps, one line per checkpoint file: the
 * comparison view's trend. Every point is drawn with a dot, since a file
 * scored once has a line of one point.
 */
export class TrendChart {
  readonly element: HTMLElement;
  private canvas = el("canvas", { className: "chart-canvas" });
  private legend = el("figcaption", { className: "chart-legend" });
  private lines: TrendLine[] = [];
  private resize = new ResizeObserver(() => this.draw());

  constructor() {
    this.canvas.setAttribute("role", "img");
    this.element = el("figure", { className: "chart" }, this.canvas, this.legend);
    this.resize.observe(this.canvas);
  }

  dispose() {
    this.resize.disconnect();
  }

  set(lines: TrendLine[], label: string, format: (v: number) => string) {
    this.lines = lines;
    this.canvas.setAttribute(
      "aria-label",
      `${label} by step: ${
        lines.map((l) =>
          `${basename(l.model)} ${
            l.points.map((p) => `step ${p.step} ${format(p.value)}`).join(", ")
          }`
        ).join("; ")
      }`,
    );
    this.legend.replaceChildren(...lines.flatMap((l, i) => {
      const key = el("span", { className: "key" });
      key.style.borderColor = `var(${TREND_COLORS[i % TREND_COLORS.length]})`;
      return [key, `${basename(l.model)}  `];
    }));
    this.draw();
  }

  draw() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (w === 0 || h === 0) return;
    this.canvas.width = Math.round(w * dpr);
    this.canvas.height = Math.round(h * dpr);
    const g = this.canvas.getContext("2d")!;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const css = getComputedStyle(this.canvas);
    const color = (v: string) => css.getPropertyValue(v).trim();
    g.font = `11px ${getComputedStyle(document.body).fontFamily}`;

    const points = this.lines.flatMap((l) => l.points);
    if (points.length === 0) return;
    const x0 = Math.min(...points.map((p) => p.step));
    const x1 = Math.max(x0 + 1, ...points.map((p) => p.step));
    let lo = Math.min(...points.map((p) => p.value));
    let hi = Math.max(...points.map((p) => p.value));
    if (hi - lo < 1e-6) {
      lo -= 0.5;
      hi += 0.5;
    }
    const span = hi - lo;
    lo -= span * 0.05;
    hi += span * 0.05;
    const sx = (x: number) => PAD.left + ((x - x0) / (x1 - x0)) * (w - PAD.left - PAD.right);
    const sy = (y: number) => PAD.top + (1 - (y - lo) / (hi - lo)) * (h - PAD.top - PAD.bottom);

    g.strokeStyle = color("--line");
    g.fillStyle = color("--muted");
    g.lineWidth = 1;
    g.textAlign = "right";
    g.textBaseline = "middle";
    for (const t of ticks(lo, hi, 5)) {
      const y = Math.round(sy(t)) + 0.5;
      g.beginPath();
      g.moveTo(PAD.left, y);
      g.lineTo(w - PAD.right, y);
      g.stroke();
      g.fillText(t.toFixed(Math.max(0, -Math.floor(Math.log10((hi - lo) / 5)))), PAD.left - 6, y);
    }
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const t of ticks(x0, x1, Math.max(2, Math.floor(w / 110)))) {
      if (t < x0 || t > x1) continue;
      g.fillText(t >= 1e4 ? `${t / 1e3}k` : String(t), sx(t), h - PAD.bottom + 8);
    }

    this.lines.forEach((l, i) => {
      g.strokeStyle = g.fillStyle = color(TREND_COLORS[i % TREND_COLORS.length]);
      g.lineWidth = 2;
      g.beginPath();
      l.points.forEach((p, k) =>
        k === 0 ? g.moveTo(sx(p.step), sy(p.value)) : g.lineTo(sx(p.step), sy(p.value))
      );
      g.stroke();
      for (const p of l.points) {
        g.beginPath();
        g.arc(sx(p.step), sy(p.value), 3.5, 0, Math.PI * 2);
        g.fill();
      }
    });
  }
}
