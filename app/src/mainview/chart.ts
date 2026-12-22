// The live loss chart: a canvas, no library. Every point stays in memory; what
// is drawn is decimated to the canvas width (shared/runs.ts), so a 100k-step run
// costs the same to draw as a short one.

import type { EvalLine } from "../../../src/train/progress.ts";
import type { TrendLine } from "../shared/compare.ts";
import {
  addHeldOut,
  type ChartX,
  decimate,
  defaultSmoothing,
  type HeldOutSeries,
  leastSquares,
  lossAxisValue,
  type RunShape,
  type Series,
  smooth,
  smoothingAlpha,
  smoothingPosition,
  type TimeAnchor,
  wsdPhases,
  xAxis,
  xLabel,
} from "../shared/runs.ts";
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

const UNITS: [ChartX, string][] = [
  ["steps", "Steps"],
  ["tokens", "Tokens seen"],
  ["epochs", "Epochs"],
  ["time", "Wall clock"],
];
const READOUT_UNIT: Record<ChartX, string> = {
  steps: "",
  tokens: "tokens",
  epochs: "epochs",
  time: "elapsed",
};

export class LossChart {
  readonly element: HTMLElement;
  private canvas = el("canvas", { className: "chart-canvas" });
  private readout = el("div", { className: "chart-readout", role: "status" });
  private series: Series = { steps: [], losses: [] };
  private smoothed: number[] | null = [];
  /** Each point's x in the chosen unit, recomputed every frame. */
  private xs: number[] = [];
  private ckpts: number[] = [];
  private heldOut: HeldOutSeries = { set: null, steps: [], losses: [] };
  /** Each held-out score's x in the chosen unit, recomputed every frame. */
  private heldXs: number[] = [];
  private heldOutKey = el("span", { className: "chart-heldout-key" });
  private run: RunShape | null = null;
  private anchors: TimeAnchor[] = [];
  private unit: ChartX = "steps";
  private logScale = false;
  private trend = true;
  /** Null until the slider is moved: until then it follows the run-length default. */
  private smoothAt: number | null = null;
  private slider = el("input", { type: "range", min: "0", max: "100", step: "1" });
  private sliderText = el("span", { className: "chart-control-value" });
  private unitSelect = el("select", {});
  private logBox = el("input", { type: "checkbox" });
  private trendBox = el("input", { type: "checkbox", checked: true });
  private hover: number | null = null;
  private queued = false;
  private resize = new ResizeObserver(() => this.draw());

  constructor() {
    this.canvas.setAttribute("role", "img");
    this.canvas.setAttribute("aria-label", "Training loss by step");
    for (const [value, text] of UNITS) {
      this.unitSelect.append(el("option", { value, textContent: text }));
    }
    this.slider.oninput = () => {
      this.smoothAt = Number(this.slider.value);
      this.schedule();
    };
    this.logBox.onchange = () => {
      this.logScale = this.logBox.checked;
      this.schedule();
    };
    this.trendBox.onchange = () => {
      this.trend = this.trendBox.checked;
      this.schedule();
    };
    this.unitSelect.onchange = () => {
      this.unit = this.unitSelect.value as ChartX;
      this.hover = null;
      this.changed();
    };
    this.element = el(
      "figure",
      { className: "chart" },
      el(
        "div",
        { className: "chart-controls" },
        el("label", {}, "Smoothing", this.slider, this.sliderText),
        el("label", {}, this.logBox, "Log scale"),
        el("label", {}, this.trendBox, "Trendline"),
        el("label", {}, "X axis", this.unitSelect),
      ),
      this.canvas,
      this.readout,
      el(
        "figcaption",
        { className: "chart-legend" },
        el("span", { className: "key raw" }),
        "loss per step  ",
        el("span", { className: "key smooth" }),
        "smoothed  ",
        el("span", { className: "key trend" }),
        "trendline  ",
        el("span", { className: "key ckpt" }),
        "checkpoint  ",
        el("span", { className: "key phase" }),
        "schedule phase",
        this.heldOutKey,
      ),
    );
    this.heldOutKey.append("  ", el("span", { className: "key heldout" }), "held-out loss");
    this.heldOutKey.hidden = true;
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

  set(series: Series, checkpoints: number[], heldOut?: HeldOutSeries) {
    this.series = series;
    this.ckpts = checkpoints;
    if (heldOut) this.heldOut = heldOut;
    this.changed();
  }

  /** One `[eval @ N]` score: drawn as a second line, on the same axes. */
  addHeldOut(e: EvalLine) {
    this.heldOut = addHeldOut(this.heldOut, e);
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

  /** The run's Run line and known times: what the units other than steps, and the phase markers, are drawn from. */
  setRun(run: RunShape | null, anchors: TimeAnchor[]) {
    this.run = run;
    this.anchors = anchors;
    this.changed();
  }

  /** The chosen unit, or steps while the chosen one is not available for this run. */
  private axis(): { unit: ChartX; at: (step: number) => number } {
    const at = xAxis(this.unit, this.run, this.anchors);
    return typeof at === "function" ? { unit: this.unit, at } : { unit: "steps", at: (s) => s };
  }

  /**
   * The canvas's text alternative follows the data, not the drawing: a frame
   * is not drawn while the window is hidden, and a screen reader (or the
   * self-test) reads this instead.
   */
  private changed() {
    const { steps, losses } = this.series;
    const n = steps.length;
    const h = this.heldOut;
    this.heldOutKey.hidden = h.steps.length === 0;
    const heldOutText = h.steps.length
      ? `, held-out loss ${h.losses.at(-1)!.toFixed(4)} at step ${h.steps.at(-1)}`
      : "";
    this.canvas.setAttribute(
      "aria-label",
      n === 0
        ? "Training loss by step: no points yet"
        : `Training loss by step: ${n} point${n === 1 ? "" : "s"}, step ${steps[0]} to ${
          steps[n - 1]
        }, last loss ${losses[n - 1].toFixed(4)}, ${this.ckpts.length} checkpoint${
          this.ckpts.length === 1 ? "" : "s"
        }${heldOutText}`,
    );
    for (const o of this.unitSelect.options) {
      const at = xAxis(o.value as ChartX, this.run, this.anchors);
      o.disabled = typeof at === "string";
      o.title = typeof at === "string" ? at : "";
    }
    this.unitSelect.value = this.axis().unit;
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
    // A held-out score can fall outside the step lines: a resumed run's baseline
    // before the first, and the last score, labelled with the step --out records.
    const x0 = Math.min(this.xs[0] ?? 0, this.heldXs[0] ?? Infinity);
    const last = Math.max(this.xs.at(-1) ?? x0, this.heldXs.at(-1) ?? -Infinity);
    const x1 = last > x0 ? last : x0 + 1;
    return {
      w,
      h,
      x0,
      x1,
      sx: (x: number) => PAD.left + ((x - x0) / (x1 - x0)) * (w - PAD.left - PAD.right),
    };
  }

  private nearest(px: number): number | null {
    const xs = this.xs;
    if (xs.length === 0) return null;
    const { w, x0, x1 } = this.geometry();
    const target = x0 + ((px - PAD.left) / (w - PAD.left - PAD.right)) * (x1 - x0);
    let lo = 0, hi = xs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo > 0 && Math.abs(xs[lo - 1] - target) < Math.abs(xs[lo] - target) ? lo - 1 : lo;
  }

  draw() {
    const { steps, losses } = this.series;
    const { unit, at } = this.axis();
    // Once per frame, not per point: O(n), and well under a millisecond at 100k.
    this.xs = steps.map(at);
    this.heldXs = this.heldOut.steps.map(at);
    const position = this.smoothAt ?? smoothingPosition(defaultSmoothing(losses.length));
    const alpha = smoothingAlpha(position);
    this.slider.value = String(position);
    this.sliderText.textContent = alpha === null ? "off" : "";
    this.smoothed = alpha === null ? null : smooth(losses, alpha);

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
    const message = (text: string) => {
      g.fillStyle = color("--muted");
      g.textAlign = "center";
      g.fillText(text, w / 2, h / 2);
      this.readout.textContent = "";
    };

    if (steps.length === 0) return message("The loss appears here once the first step finishes.");
    const log = this.logScale;
    const ys = losses.map((l) => lossAxisValue(l, log));
    const sm = this.smoothed?.map((l) => lossAxisValue(l, log)) ?? null;
    const hys = this.heldOut.losses.map((l) => lossAxisValue(l, log));
    const picked = decimate(
      this.series,
      0,
      steps.length,
      Math.max(1, Math.floor(w - PAD.left - PAD.right)),
    );
    let lo = Infinity, hi = -Infinity;
    for (const i of picked) {
      for (const v of [ys[i], sm?.[i]]) {
        if (v === undefined || !Number.isFinite(v)) continue;
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }
    }
    for (const v of hys) {
      if (!Number.isFinite(v)) continue;
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    }
    if (!Number.isFinite(lo)) return message("No loss above 0 to draw on a log scale.");
    if (hi - lo < 1e-6) {
      lo -= 0.5;
      hi += 0.5;
    }
    const span = hi - lo;
    lo -= span * 0.05;
    hi += span * 0.05;
    const sy = (y: number) => PAD.top + (1 - (y - lo) / (hi - lo)) * (h - PAD.top - PAD.bottom);

    // Grid and ticks. On the log scale the ticks are round losses, placed at
    // their logarithm, so the labels stay readable.
    g.strokeStyle = color("--line");
    g.fillStyle = color("--muted");
    g.lineWidth = 1;
    g.textAlign = "right";
    g.textBaseline = "middle";
    const [vLo, vHi] = log ? [10 ** lo, 10 ** hi] : [lo, hi];
    const digits = Math.max(0, -Math.floor(Math.log10((vHi - vLo) / 5)));
    for (const t of ticks(vLo, vHi, 5)) {
      const v = lossAxisValue(t, log);
      if (!Number.isFinite(v)) continue;
      const y = Math.round(sy(v)) + 0.5;
      g.beginPath();
      g.moveTo(PAD.left, y);
      g.lineTo(w - PAD.right, y);
      g.stroke();
      g.fillText(t.toFixed(digits), PAD.left - 6, y);
    }
    g.textAlign = "center";
    g.textBaseline = "top";
    for (const t of ticks(x0, x1, Math.max(2, Math.floor(w / 110)))) {
      if (t < x0 || t > x1) continue;
      g.fillText(xLabel(unit, t), sx(t), h - PAD.bottom + 8);
    }

    // Lines that run past the plot (a trendline) stop at its edges.
    g.save();
    g.beginPath();
    g.rect(PAD.left, PAD.top, w - PAD.left - PAD.right, h - PAD.top - PAD.bottom);
    g.clip();
    const vertical = (x: number) => {
      g.beginPath();
      g.moveTo(x, PAD.top);
      g.lineTo(x, h - PAD.bottom);
      g.stroke();
    };

    // Schedule phases, from the run's --steps: a line where each phase starts,
    // and its name centered over the part of it on screen, when the name fits.
    if (this.run) {
      const { warmupEnd, cooldownStart } = wsdPhases(this.run.steps);
      g.strokeStyle = g.fillStyle = color("--warn");
      g.lineWidth = 2;
      g.setLineDash([2, 3]);
      g.textAlign = "center";
      for (const x of [at(warmupEnd), at(cooldownStart)]) {
        if (x >= x0 && x <= x1) vertical(Math.round(sx(x)));
      }
      g.setLineDash([]);
      const phases = [
        ["warmup", at(0), at(warmupEnd)],
        ["stable", at(warmupEnd), at(cooldownStart)],
        ["cooldown", at(cooldownStart), at(this.run.steps)],
      ] as const;
      for (const [label, from, to] of phases) {
        const left = sx(Math.max(from, x0)), right = sx(Math.min(to, x1));
        if (right - left > g.measureText(label).width + 8) {
          g.fillText(label, (left + right) / 2, PAD.top + 2);
        }
      }
    }

    // Checkpoints. Two pixels wide on a whole pixel, like the legend's key: a
    // one-pixel colored line lost its color in some image viewers, depending on
    // whether it fell on an even or an odd column, so identical markers looked
    // green or gray.
    g.strokeStyle = color("--ok");
    g.lineWidth = 2;
    g.setLineDash([4, 4]);
    for (const c of this.ckpts) {
      const x = at(c);
      if (x < x0 || x > x1) continue;
      vertical(Math.round(sx(x)));
    }
    g.setLineDash([]);

    // Raw loss, the smoothed line over it, then the trendline. A point with no
    // place on the axis (a loss at or below 0 on the log scale) breaks the line.
    const line = (vals: number[]) => {
      g.beginPath();
      let open = false;
      for (const i of picked) {
        if (!Number.isFinite(vals[i])) {
          open = false;
          continue;
        }
        if (open) g.lineTo(sx(this.xs[i]), sy(vals[i]));
        else g.moveTo(sx(this.xs[i]), sy(vals[i]));
        open = true;
      }
      g.stroke();
    };
    g.strokeStyle = color("--chart-raw");
    g.lineWidth = 1;
    line(ys);
    if (sm) {
      g.strokeStyle = color("--accent");
      g.lineWidth = 2;
      line(sm);
    }
    // Fitted on what the chart shows: x in the chosen unit, y on the chosen scale.
    const fit = this.trend ? leastSquares(this.xs, ys) : null;
    if (fit) {
      g.strokeStyle = color("--text");
      g.lineWidth = 1.5;
      g.setLineDash([6, 4]);
      g.beginPath();
      g.moveTo(sx(x0), sy(fit.intercept + fit.slope * x0));
      g.lineTo(sx(x1), sy(fit.intercept + fit.slope * x1));
      g.stroke();
      g.setLineDash([]);
    }
    // Held-out scores: few points (one per --eval-every), each with a dot, so the
    // line is told from the others by shape as well as color.
    if (hys.length) {
      g.strokeStyle = g.fillStyle = color("--chart-heldout");
      g.lineWidth = 2;
      g.beginPath();
      let open = false;
      for (const [k, v] of hys.entries()) {
        if (!Number.isFinite(v)) {
          open = false;
          continue;
        }
        if (open) g.lineTo(sx(this.heldXs[k]), sy(v));
        else g.moveTo(sx(this.heldXs[k]), sy(v));
        open = true;
      }
      g.stroke();
      for (const [k, v] of hys.entries()) {
        if (!Number.isFinite(v)) continue;
        g.beginPath();
        g.arc(sx(this.heldXs[k]), sy(v), 3, 0, Math.PI * 2);
        g.fill();
      }
    }
    g.restore();

    // Hover.
    const i = this.hover;
    const where = (k: number) =>
      `step ${steps[k]}${
        unit === "steps" ? "" : ` (${xLabel(unit, this.xs[k])} ${READOUT_UNIT[unit]})`
      }`;
    const smoothedText = (k: number) =>
      this.smoothed ? `   smoothed ${this.smoothed[k].toFixed(4)}` : "";
    if (i !== null && i < steps.length) {
      const x = sx(this.xs[i]);
      g.strokeStyle = color("--muted");
      g.lineWidth = 1;
      vertical(x);
      const dot = sm ? sm[i] : ys[i];
      if (Number.isFinite(dot)) {
        g.fillStyle = color("--accent");
        g.beginPath();
        g.arc(x, sy(dot), 3.5, 0, Math.PI * 2);
        g.fill();
      }
      this.readout.textContent = `${where(i)}   loss ${losses[i].toFixed(4)}${smoothedText(i)}`;
    } else {
      const last = steps.length - 1;
      const ho = this.heldOut;
      this.readout.textContent = `${steps.length} steps, at ${where(last)}   latest loss ${
        losses[last].toFixed(4)
      }${smoothedText(last)}${
        ho.steps.length
          ? `   held-out ${ho.losses.at(-1)!.toFixed(4)} (step ${ho.steps.at(-1)})`
          : ""
      }`;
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
