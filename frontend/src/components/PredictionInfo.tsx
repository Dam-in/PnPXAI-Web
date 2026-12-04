"use client";
import { ForecastInfo, ModelInfo, PredictionItem, TaskType } from "@/lib/types";
import { getModels } from "@/lib/api";
import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import RetryImage from "./RetryImage";

interface Props {
  dataUrl: string | null;
  predictions: PredictionItem[] | null;
  forecast?: ForecastInfo | null;
  task: TaskType;
  // The job's model id; looked up in the task's preset list for the header. Custom
  // (uploaded / Hub) models aren't in that list and fall back to the raw id.
  modelName: string;
  // Sample file the input came from, if any (typed text has none).
  dataName?: string | null;
  // Time-series only: clicking a chained forecast window re-runs the explanation
  // anchored on that window's own input instead of the default (earliest) one.
  // null clears the selection and brings the whole chain back (the Reset button).
  onWindowExplain?: (windowIndex: number | null, step?: number) => void;
  windowExplainDisabled?: boolean;
  bestVisualization?: ReactNode;
  bestHeading?: ReactNode;
  bestOptimize?: ReactNode;
  bestMetrics?: ReactNode;
}

// A label set small enough to show whole is shown whole. Cutting to the top 3 was built
// for ImageNet's 1000 classes; against a 5-level severity scale it hides two levels and,
// because the backend sorts by probability, prints the rest out of order ("5, 4, 3") — so
// a distribution over a scale reads as a ranking. Wider label sets keep the top-3 cut.
const FULL_LIST_MAX = 6;

const CHART_W = 400;
const CHART_H = 120;
const CHART_PAD = 8;
const N_X_TICKS = 5;
const N_Y_TICKS = 4;
// Above this many plotted points, per-timestep hover circles are skipped -- each one
// is a DOM node with its own tooltip. The backend already caps the back-test region to
// a modest size, so this is just a safety net, not something normally hit.
const MAX_HOVER_POINTS = 400;
// Visible dots stop earlier than hover targets do: past this density they merge into a
// solid band and stop reading as individual samples, which is the only reason to draw
// them. The lines alone carry the shape from there on.
const MAX_DOT_POINTS = 160;

// Marker sizes in *rendered* pixels, converted to user units at draw time (see `scale`).
const DOT_R = 2.2;
const TRI_W = 10;
const TRI_H = 8;
const TRI_GAP = 4;

function formatAxisValue(v: number): string {
  return v.toLocaleString(undefined, { maximumFractionDigits: 2 });
}

// Ordinal labels lead with their own level ("1 — MILD", ..., "5 — SEVERE (abusive)").
// Where every label carries a distinct
// leading integer, the rows can be laid
// out along the scale instead of by probability, which is what makes "the model is torn
// between 4 and 5" visible at a glance. Returns null for anything else — POSITIVE/NEGATIVE,
// ImageNet class names — and those keep the backend's probability order.
function ordinalLevels(items: PredictionItem[]): number[] | null {
  const levels = items.map((p) => {
    const m = /^\s*(\d+)(\b|$)/.exec(p.class_name);
    return m ? Number(m[1]) : NaN;
  });
  if (levels.some((n) => Number.isNaN(n))) return null;
  if (new Set(levels).size !== levels.length) return null;
  return levels;
}

// The toxicity preset's classes are named bands with no leading number (backend
// tasks/text.py label_map), listed here mildest first so they can sit on the same block
// strip as a numbered scale. Must match the backend strings exactly; anything else falls
// back to the probability-sorted bars, so a mismatch degrades instead of breaking.
const NAMED_SCALE = ["LESS TOXIC", "AMBIGUOUS", "TOXIC"];

function namedScaleLevels(items: PredictionItem[]): number[] | null {
  const levels = items.map((p) => NAMED_SCALE.indexOf(p.class_name.trim()) + 1);
  if (levels.some((n) => n === 0)) return null;
  if (new Set(levels).size !== levels.length) return null;
  return levels;
}

// The band a level belongs to, read off the label itself so the frontend invents no
// vocabulary: "4 — SEVERE" -> "SEVERE", "1 — MILD (clearly benign)" -> "MILD".
// The parenthetical gloss is dropped (it survives in the box's title tooltip), and a
// bare-number label yields "" so the box just shows its level.
function bandName(className: string): string {
  const m = /[—–-]\s*([^(]+)/.exec(className);
  return m ? m[1].trim() : "";
}

// Hue stops walked across the scale: green at the low end, amber through the middle,
// red at the top. Severity is carried by hue, confidence by how filled-in the box is —
// so a pale red 5 ("might be the worst") and a solid red 5 ("is the worst") stay
// distinguishable, which a single-hue ramp would flatten into one.
const SCALE_HUES = [145, 95, 45, 20, 0];

function rampHue(f: number): number {
  const x = f * (SCALE_HUES.length - 1);
  const i = Math.min(Math.floor(x), SCALE_HUES.length - 2);
  return SCALE_HUES[i] + (SCALE_HUES[i + 1] - SCALE_HUES[i]) * (x - i);
}

// `f` is the level's position along the scale (0..1), `prob` its percentage.
function levelBoxStyle(f: number, prob: number): React.CSSProperties {
  const hue = rampHue(f);
  // Raw probability would leave everything below ~30% looking uniformly blank; the
  // exponent lifts the low end enough to be read without reordering anything.
  const t = Math.pow(Math.min(Math.max(prob, 0), 100) / 100, 0.6);
  const light = 97 - 57 * t;
  const sat = 32 + 48 * t;
  // Flip to white only once the fill is genuinely dark. Switching on "probability > half"
  // instead put white text on a mid salmon at 43%, which is unreadable; the crossover
  // belongs on the rendered lightness, not on the number driving it.
  return {
    background: `hsl(${hue} ${sat}% ${light}%)`,
    borderColor: `hsl(${hue} ${sat}% ${Math.max(light - 14, 26)}%)`,
    color: light < 55 ? "#ffffff" : "#1f2937",
  };
}

// Plot the observed context and forecasts on the same time axis.
function ForecastChart({
  forecast,
  onWindowExplain,
  pointSelection,
  disabled,
}: {
  forecast: ForecastInfo;
  // null clears the selection and brings the whole chain back (the Reset button).
  onWindowExplain?: (windowIndex: number | null, step?: number) => void;
  pointSelection?: boolean;
  disabled?: boolean;
}) {
  const [channel, setChannel] = useState(forecast.attributed_channel);
  const svgRef = useRef<SVGSVGElement>(null);

  const ch = Math.min(channel, forecast.col_names.length - 1);

  // preserveAspectRatio="none" stretches the viewBox by a different factor on each axis,
  // so a circle drawn in user units renders as an ellipse and the marker triangle comes
  // out skewed -- and by how much depends on the card's current width. Measuring the
  // rendered box lets each marker be sized in real pixels and divided back into user
  // units, so it keeps its shape at any width. Lines don't need this; they already use
  // vectorEffect="non-scaling-stroke".
  const [scale, setScale] = useState({ x: 1, y: 1 });
  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const update = () => {
      const box = el.getBoundingClientRect();
      if (box.width > 0 && box.height > 0) {
        setScale({ x: box.width / CHART_W, y: box.height / CHART_H });
      }
    };
    update();
    const ro = new ResizeObserver(update);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  // Hover state (updated on every mousemove) must not re-derive all of this every
  // time, so it's memoized on the data itself (forecast + channel) and nothing else.
  const chart = useMemo(() => {
    const context = forecast.context.map((row) => row[ch]);
    const contextLength = context.length;
    const fullPredicted = forecast.predicted.map((row) => row[ch]);
    const fullActual = forecast.actual ? forecast.actual.map((row) => row[ch]) : null;
    const fullHorizonLabels = forecast.horizon_labels ?? [];

    // `predicted` is a chain of `windowLen`-sized forecasts, each re-fed the real
    // context right before it, covering the back-test region the backend computed.
    const windowLen =
      forecast.window_len && forecast.window_len > 0 ? forecast.window_len : fullPredicted.length;
    const totalWindows = windowLen > 0 ? Math.round(fullPredicted.length / windowLen) : 1;
    // The default view shows the forecast chain. A selection shows one horizon.
    const absoluteExplainedIdx = Math.min(forecast.explained_window_index ?? 0, totalWindows - 1);
    const trimStart = absoluteExplainedIdx * windowLen;
    const selected = forecast.window_selected ?? false;
    const trimEnd = selected ? trimStart + windowLen : fullPredicted.length;
    const predicted = fullPredicted.slice(trimStart, trimEnd);
    const actual = fullActual ? fullActual.slice(trimStart, trimEnd) : null;
    const horizonLabels = fullHorizonLabels.slice(trimStart, trimEnd);
    // How many windows remain visible after trimming -- the explained one is always
    // display-relative window 0 now.
    const maxWindows = selected ? 1 : totalWindows - absoluteExplainedIdx;

    const n = contextLength + predicted.length;

    const allValues = [...context, ...predicted, ...(actual ?? [])];
    const min = Math.min(...allValues);
    const max = Math.max(...allValues);
    const range = max - min || 1;

    const plotWidth = CHART_W - CHART_PAD * 2;
    const split = contextLength > 0 && predicted.length > 0;
    const boundaryIndex = contextLength - 0.5;
    const inputWidth = plotWidth * 0.58;
    const boundaryX = CHART_PAD + inputWidth;
    const outputStep = split ? (plotWidth - inputWidth) / (predicted.length - 0.5)
      : plotWidth / Math.max(n - 1, 1);
    const xAt = (i: number) => {
      if (!split) return CHART_PAD + i * outputStep;
      return i < boundaryIndex
        ? CHART_PAD + i / boundaryIndex * inputWidth
        : boundaryX + (i - boundaryIndex) * outputStep;
    };
    const yAt = (v: number) => CHART_H - CHART_PAD - ((v - min) / range) * (CHART_H - CHART_PAD * 2);
    const pt = (i: number, v: number) => `${xAt(i)},${yAt(v)}`;

    const contextPoints = context.map((v, i) => pt(i, v)).join(" ");
    const predPoints = predicted.map((v, i) => pt(contextLength + i, v)).join(" ");
    const actualPoints = actual?.map((v, i) => pt(contextLength + i, v)).join(" ");
    const windowBoundaries = Array.from({ length: maxWindows - 1 }, (_, i) => contextLength + (i + 1) * windowLen);

    const labels = [...(forecast.context_labels ?? []), ...horizonLabels];
    const hasLabels = labels.length === n;
    const xTickIndices = split
      ? Array.from(new Set([0, Math.floor(contextLength / 2), contextLength, contextLength + Math.floor(predicted.length / 2), n - 1]))
      : Array.from({ length: N_X_TICKS }, (_, i) => Math.round((i * (n - 1)) / (N_X_TICKS - 1)));
    const yTickValues = Array.from({ length: N_Y_TICKS }, (_, i) => max - (i * range) / (N_Y_TICKS - 1));

    // Scored over the *whole* back-test chain, not just what's currently displayed --
    // otherwise trimming to a later window (or clicking around) would change the
    // number shown, when it's meant to read as "how good is this model overall,"
    // the same regardless of which window happens to be selected.
    let mae: number | null = null;
    let mape: number | null = null;
    if (fullActual) {
      const errors = fullActual.map((v, i) => v - fullPredicted[i]);
      mae = errors.reduce((s, e) => s + Math.abs(e), 0) / fullActual.length;
      mape =
        (fullActual.reduce((s, v, i) => s + (v !== 0 ? Math.abs(errors[i] / v) : 0), 0) / fullActual.length) * 100;
    }

    return {
      predicted, actual, contextLength, windowLen, maxWindows, absoluteExplainedIdx, selected, n,
      outputStep, xAt, yAt, contextPoints, predPoints, actualPoints, windowBoundaries, labels, hasLabels,
      xTickIndices, yTickValues, mae, mape,
    };
  }, [forecast, ch]);
  const {
    predicted, actual, contextLength, windowLen, maxWindows, absoluteExplainedIdx, selected, n,
    outputStep, xAt, yAt, contextPoints, predPoints, actualPoints, windowBoundaries, labels, hasLabels,
    xTickIndices, yTickValues, mae, mape,
  } = chart;

  // Converts a pointer's clientX into a window index by way of the SVG's rendered
  // bounding box -- one overlay covering every window, rather than one per window.
  // Nothing left to pick once a window is selected -- the chart is showing that one
  // window alone, and clicking it would just re-run the identical job. Reset is the way
  // back, and it stays enabled.
  const resettable = !!onWindowExplain && !disabled;
  const clickable = resettable && (pointSelection || !selected);
  const selectedStep = Math.min(forecast.explained_step ?? 0, predicted.length - 1);
  const forecastIndexAt = (clientX: number) => {
    const box = svgRef.current?.getBoundingClientRect();
    if (!box?.width) return null;
    const vbX = (clientX - box.left) / box.width * CHART_W;
    return (vbX - xAt(contextLength)) / outputStep;
  };
  const pointAt = (clientX: number) => {
    const relative = forecastIndexAt(clientX);
    if (relative === null) return null;
    const index = Math.round(relative);
    return index >= 0 && index < predicted.length ? index : null;
  };
  const explainPoint = (index: number) => {
    const window = absoluteExplainedIdx + Math.floor(index / windowLen);
    const step = index % windowLen;
    if (clickable && (index !== selectedStep || window !== absoluteExplainedIdx)) {
      onWindowExplain?.(window, step);
    }
  };
  const windowIndexAt = (clientX: number): number | null => {
    const relative = forecastIndexAt(clientX);
    if (relative === null) return null;
    const window = Math.floor(relative / windowLen);
    return window >= 0 && window < maxWindows ? window : null;
  };
  const forecastBoundary = xAt(contextLength - 0.5);
  const showPointHovers = predicted.length <= MAX_HOVER_POINTS;
  const showDots = predicted.length <= MAX_DOT_POINTS;

  // Round dots and an unskewed triangle, in user units (see `scale` above).
  const dotRx = DOT_R / scale.x;
  const dotRy = DOT_R / scale.y;

  // The attribution target is one selected predicted value.
  const marker = useMemo(() => {
    if (ch !== forecast.attributed_channel || predicted.length === 0) return null;
    const cx = xAt(contextLength + selectedStep);
    const py = yAt(predicted[selectedStep]);
    const halfW = TRI_W / 2 / scale.x;
    const h = TRI_H / scale.y;
    const gap = TRI_GAP / scale.y;
    // Sitting above the point would clip it off the top whenever that point is the
    // series maximum -- which, for a forecast's first step, is not unusual. Flip below
    // and point up instead; either way the tip touches the datum.
    const above = py - gap - h >= 0;
    const tipY = above ? py - gap : py + gap;
    const baseY = above ? tipY - h : tipY + h;
    return {
      points: `${cx - halfW},${baseY} ${cx + halfW},${baseY} ${cx},${tipY}`,
      value: predicted[selectedStep],
      label: hasLabels ? labels[contextLength + selectedStep] : `t=${selectedStep}`,
    };
  }, [ch, forecast.attributed_channel, predicted, selectedStep, contextLength, xAt, yAt, scale, hasLabels, labels]);

  return (
    <div className="flex h-full min-h-0 w-full flex-col">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 mb-1.5 text-sm text-gray-600">
        {contextLength > 0 && (
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-1 w-4 bg-gray-400" /> Input
          </span>
        )}
        {actual && (
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-4 h-1 bg-gray-900" /> Actual
          </span>
        )}
        <span className="flex items-center gap-1.5">
          <span className="inline-block w-4 h-0 border-t-2 border-dashed border-red-500" aria-hidden />
          Predicted
        </span>
        {marker && (
          <span
            className="flex items-center gap-1.5"
            title="The forecast value explained by the attribution results below"
          >
            <span className="text-blue-600 leading-none text-[0.625rem]" aria-hidden>▼</span>
            Attribution target
          </span>
        )}
        <span className="text-gray-300">|</span>
        <span>
          seq_len = <span className="font-bold text-gray-900">{forecast.context.length}</span>
        </span>
        <span>
          pred_len = <span className="font-bold text-gray-900">{windowLen}</span>
        </span>
        {maxWindows > 1 && (
          <span>
            windows = <span className="font-bold text-gray-900">{maxWindows}</span>
          </span>
        )}
        {mae !== null && mape !== null && (
          <>
            <span className="text-gray-300">|</span>
            <span>
              MAE <span className="font-bold text-gray-900">{formatAxisValue(mae)}</span>
            </span>
            <span>
              MAPE <span className="font-bold text-gray-900">{mape.toFixed(1)}%</span>
            </span>
          </>
        )}
        {selected && (
          <button
            onClick={() => { if (resettable) onWindowExplain!(null); }}
            disabled={!resettable}
            title="Show every forecast window again, so a different one can be picked"
            className="flex items-center gap-1 rounded border border-gray-300 bg-white px-1.5 py-0.5 text-sm text-gray-600 hover:bg-gray-50 disabled:opacity-50 disabled:cursor-not-allowed"
          >
            <svg className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden>
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 4v5h5M4 9a8 8 0 1 1 2 5.3" />
            </svg>
            Reset
          </button>
        )}
        <select
          value={ch}
          onChange={(e) => setChannel(Number(e.target.value))}
          className="ml-auto rounded border border-gray-300 bg-white px-1.5 py-0.5 text-sm"
        >
          {forecast.col_names.map((name, i) => (
            <option key={name} value={i}>
              {name}
              {i === forecast.attributed_channel ? " (explained)" : ""}
            </option>
          ))}
        </select>
      </div>

      {pointSelection && marker && (
        <div className="mb-2 flex flex-wrap items-center gap-x-2 gap-y-1 text-xs text-gray-600">
          <label className="flex items-center gap-1.5">
            Explain point
            <select aria-label="Forecast point to explain" value={selectedStep} disabled={!clickable}
              onChange={(event) => explainPoint(Number(event.target.value))} className="rounded border px-1 py-0.5">
              {predicted.map((_, index) => (
                <option key={index} value={index}>{hasLabels ? labels[contextLength + index] : index + 1}</option>
              ))}
            </select>
          </label>
          <span>Predicted {formatAxisValue(marker.value)} mV</span>
          {actual && <span>Actual {formatAxisValue(actual[selectedStep])} mV</span>}
        </div>
      )}

      <div className="flex min-h-[140px] flex-1 gap-1.5">
        <div className="mb-[1.125rem] flex shrink-0 flex-col justify-between py-0.5 text-xs text-gray-500">
          {yTickValues.map((v, i) => (
            <span key={i}>{formatAxisValue(v)}</span>
          ))}
        </div>
        <div className="flex min-w-0 flex-1 flex-col">
          <svg ref={svgRef} viewBox={`0 0 ${CHART_W} ${CHART_H}`} preserveAspectRatio="none" className="block h-0 min-h-0 w-full flex-1">
            {contextLength > 0 && predicted.length > 0 && (
              <g pointerEvents="none" aria-hidden="true">
                <rect x={forecastBoundary} y={0} width={CHART_W - forecastBoundary} height={CHART_H} fill="#DBEAFE" />
                <line x1={forecastBoundary} x2={forecastBoundary} y1={0} y2={CHART_H}
                  stroke="#64748B" strokeDasharray="4 3" vectorEffect="non-scaling-stroke" />
              </g>
            )}
            {/* Boundaries between chained pred_len windows within the forecast. */}
            {windowBoundaries.map((idx) => (
              <line
                key={`wb${idx}`}
                x1={xAt(idx)} y1={0} x2={xAt(idx)} y2={CHART_H}
                stroke="#E5E7EB" strokeWidth="1" strokeDasharray="2,2" vectorEffect="non-scaling-stroke"
              />
            ))}
            <polyline points={contextPoints} fill="none" stroke="#6B7280" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
            {actualPoints && (
              <polyline points={actualPoints} fill="none" stroke="#111827" strokeWidth="1.3" vectorEffect="non-scaling-stroke" />
            )}
            <polyline points={predPoints} fill="none" stroke="#FF0000" strokeWidth="2.0" strokeDasharray="4,3" vectorEffect="non-scaling-stroke" />
            {/* Sample dots, in each line's own colour. The dashed predicted line in
                particular hides where one step ends and the next begins; the dots put
                the individual timesteps back. pointerEvents off so they never take a
                click meant for the window overlay below. */}
            {showDots && (
              <g pointerEvents="none">
                {actual?.map((v, i) => (
                  <ellipse key={`ad${i}`} cx={xAt(contextLength + i)} cy={yAt(v)} rx={dotRx} ry={dotRy} fill="#111827" />
                ))}
                {predicted.map((v, i) => (
                  <ellipse key={`pd${i}`} cx={xAt(contextLength + i)} cy={yAt(v)} rx={dotRx} ry={dotRy} fill="#FF0000" />
                ))}
              </g>
            )}
            {/* Everything hit-testable lives under this group, and the window
                click handler sits on the group rather than on the overlay rect.
                The per-point tooltip targets below are wide enough (r=6 against a
                ~5-unit step) to blanket the predicted region, and they paint after the
                overlay -- so SVG hit-testing hands them the click. As siblings of the
                rect they would swallow it; as children of this group they bubble into
                the same handler and clicking a window keeps working anywhere in the
                region, tooltip or not. */}
            <g
              onClick={(e) => {
                if (pointSelection) {
                  const index = pointAt(e.clientX);
                  if (index !== null) explainPoint(index);
                  return;
                }
                const w = windowIndexAt(e.clientX);
                // windowIndexAt is relative to what's currently displayed (already
                // trimmed to start at absoluteExplainedIdx) -- convert back to an
                // absolute window index before asking to re-explain it.
                if (w !== null && clickable) onWindowExplain!(absoluteExplainedIdx + w);
              }}
            >
              {/* Base hit area for the gaps between points. */}
              <rect
                x={xAt(contextLength)} y={0} width={Math.max(xAt(n - 1) - xAt(contextLength), 0)} height={CHART_H}
                fill="transparent"
                pointerEvents={clickable ? "all" : "none"}
                style={{ cursor: clickable ? "pointer" : "default" }}
              />
              {/* Transparent hover targets: a transparent fill is not hit-tested unless
                  pointerEvents is forced on. */}
              {showPointHovers && predicted.map((v, i) => (
                <circle
                  key={`p${i}`} cx={xAt(contextLength + i)} cy={yAt(v)} r="6" fill="transparent"
                  pointerEvents="all" style={{ cursor: clickable ? "pointer" : "default" }}
                >
                  <title>
                    {`${hasLabels ? labels[contextLength + i] : `t=${i}`}\nPredicted: ${formatAxisValue(v)}` +
                      (actual ? `\nActual: ${formatAxisValue(actual[i])}` : "")}
                  </title>
                </circle>
              ))}
              {/* Drawn last so it stays legible over the lines and the window highlight. */}
              {marker && (
                <polygon
                  points={marker.points} fill="#2563EB" stroke="#FFFFFF" strokeWidth="0.5"
                  pointerEvents="all" style={{ cursor: clickable ? "pointer" : "default" }}
                >
                  <title>
                    {`Attribution target\n${marker.label}\n` +
                      `Predicted ${forecast.col_names[ch]}: ${formatAxisValue(marker.value)}\n\n` +
                      `The explanation methods below use this point as their target.`}
                  </title>
                </polygon>
              )}
            </g>
          </svg>
          <div className="relative mt-0.5 h-4 shrink-0 text-xs text-gray-500">
            {xTickIndices.map((idx, i) => (
              <span key={i} className="absolute -translate-x-1/2 whitespace-nowrap"
                style={{ left: `${xAt(idx) / CHART_W * 100}%` }}>{hasLabels ? labels[idx] : idx}</span>
            ))}
          </div>
        </div>
      </div>
      {!actual && (
        <p className="mt-1 text-xs text-gray-400">
          Forecast runs past the end of the uploaded data — no observed values to compare against.
        </p>
      )}
    </div>
  );
}

const SECTION_LABEL_STYLE = "font-semibold text-gray-600 uppercase tracking-wide";
export const SECTION_LABEL = `text-xs ${SECTION_LABEL_STYLE}`;

// Header of the panel: which model produced the Input/Output below it.
export function ModelHeader({ task, modelName, displayName, modelTypeLabel, dataName, explainer, optimize }: {
  task: TaskType;
  modelName: string;
  displayName?: string;
  modelTypeLabel?: string;
  dataName?: string | null;
  explainer?: ReactNode;
  optimize?: ReactNode;
}) {
  const [models, setModels] = useState<ModelInfo[] | null>(null);

  useEffect(() => {
    let alive = true;
    getModels(task).then((m) => alive && setModels(m)).catch(() => alive && setModels([]));
    return () => { alive = false; };
  }, [task]);

  const info = models?.find((m) => m.name === modelName);
  // Hold the name back until the list arrives, so a preset doesn't flash its raw id first.
  const title = displayName ?? info?.display_name ?? (models ? modelName : "");

  return (
    <div className="flex items-center gap-3 pb-3 mb-3 border-b border-gray-100">
      <div className="w-8 h-8 flex-shrink-0 rounded-lg bg-gradient-to-br from-blue-500 to-indigo-500 text-white flex items-center justify-center shadow-sm">
        <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden>
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.75}
            d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
        </svg>
      </div>
      <div className={`min-w-0 ${explainer ? "" : "flex-1"}`}>
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-[0.625rem] font-semibold text-gray-400 uppercase tracking-wide mr-0.5">Model</span>
          <h3 title={displayName ? info?.description : undefined} className={`truncate font-semibold text-gray-800 ${task === "image" ? "text-lg" : "text-base"}`}>{title || "\u00a0"}</h3>
          {modelTypeLabel && <span className="shrink-0 text-xs font-medium text-gray-500">{modelTypeLabel}</span>}
        </div>
      </div>
      {explainer && (
        <div className="flex min-w-0 flex-wrap items-center gap-x-1.5 border-l border-gray-200 pl-3">
          <span className="text-[0.625rem] font-semibold uppercase tracking-wide text-gray-400">Best Explainer</span>
          {explainer}
        </div>
      )}
      {optimize && <div className="ml-auto shrink-0">{optimize}</div>}
      {task === "timeseries" && dataName && (
        <span
          className="flex-shrink-0 max-w-[16rem] inline-flex items-center gap-1.5 rounded-full border border-gray-200 bg-gray-50 px-2.5 py-1 text-xs text-gray-600"
          title={dataName}
        >
          <svg className="w-3.5 h-3.5 flex-shrink-0 text-gray-400" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden>
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
          </svg>
          <span className="truncate font-medium">{dataName}</span>
        </span>
      )}
    </div>
  );
}

export function PredictionDistribution({ predictions, fill = false, classOrder }: {
  predictions: PredictionItem[];
  fill?: boolean;
  classOrder?: readonly string[];
}) {
  const showAll = predictions.length <= FULL_LIST_MAX;
  const shown = showAll ? predictions : predictions.slice(0, 3);
  const numbered = showAll && !classOrder ? ordinalLevels(shown) : null;
  const levels = classOrder
    ? shown.map(({ class_name }) => classOrder.indexOf(class_name))
    : numbered ?? (showAll ? namedScaleLevels(shown) : null);
  const ordered = levels
    ? shown
        .map((p, i) => ({ p, level: levels[i] }))
        .sort((a, b) => a.level - b.level)
    : shown.map((p) => ({ p, level: 0 }));
  const rows = ordered.map((x) => x.p);
  // Once the rows are in scale order the first one is no longer the prediction,
  // so the highlight has to follow the actual argmax.
  const topIdx = rows.reduce(
    (best, p, i) => (p.probability > rows[best].probability ? i : best), 0);
  return (
    <>
      {levels ? (
        // A scale is a scale: laying the levels out left-to-right as one strip
        // reads as "where on 1-5 does this sit", which stacked bars never did.
        <div
          className={`grid gap-1.5 ${fill ? "h-full grid-rows-1" : ""}`}
          style={{ gridTemplateColumns: `repeat(${ordered.length}, minmax(0, 1fr))` }}
        >
          {ordered.map(({ p: pred, level }, i) => {
            const band = bandName(pred.class_name);
            const f = ordered.length > 1 ? i / (ordered.length - 1) : 0;
            const isTop = i === topIdx;
            return (
              <div
                key={i}
                title={pred.class_name}
                className={`rounded-lg border px-1 text-center transition-colors ${fill ? "flex min-h-0 min-w-0 flex-col justify-center overflow-hidden [container-type:size]" : "py-1.5"}`}
                style={fill && !isTop
                  ? { background: `hsl(${rampHue(f)} 25% 98%)`, borderColor: "#e5e7eb", color: "#475569" }
                  : levelBoxStyle(f, pred.probability)}
              >
                {numbered ? (
                  <>
                    <div className={`font-bold leading-none ${fill ? "text-[clamp(0.875rem,30cqh,1.5rem)]" : "text-base"}`}>{level}</div>
                    {band && (
                      <div className={`mt-1 break-words font-semibold uppercase leading-tight opacity-90 ${fill ? "text-[clamp(0.5625rem,min(18cqh,10cqw),0.8125rem)]" : "text-[0.5rem]"}`}>
                        {band}
                      </div>
                    )}
                    <div className={`mt-1 font-semibold leading-none tabular-nums ${fill ? "text-[clamp(0.75rem,min(23cqh,16cqw),1.125rem)]" : "text-[0.6875rem]"}`}>
                      {pred.probability.toFixed(1)}%
                    </div>
                  </>
                ) : (
                  // A named band has no number to lead with, so the name takes the
                  // top line and the probability gets the big type instead.
                  <>
                    <div className={`break-words font-semibold uppercase leading-tight ${fill ? "text-[clamp(0.6875rem,min(23cqh,11cqw),1rem)]" : "text-[0.625rem]"}`}>
                      {pred.class_name}
                    </div>
                    <div className={`mt-1 font-bold leading-none tabular-nums ${fill ? "text-[clamp(1rem,min(36cqh,18cqw),1.625rem)]" : "text-base"}`}>
                      {pred.probability.toFixed(1)}%
                    </div>
                  </>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        rows.map((pred, i) => (
          <div key={i} className="flex items-center gap-2">
            <div className="flex-1">
              <div className="flex justify-between text-sm">
                <span className={i === topIdx ? "font-semibold text-blue-700" : "text-gray-700"}>
                  {pred.class_name}
                </span>
                <span className="text-gray-500 shrink-0 pl-2">{pred.probability.toFixed(1)}%</span>
              </div>
              <div className="mt-0.5 h-1.5 rounded-full bg-gray-100 overflow-hidden">
                <div
                  className={`h-full rounded-full ${i === topIdx ? "bg-blue-500" : "bg-gray-300"}`}
                  style={{ width: `${Math.min(pred.probability, 100)}%` }}
                />
              </div>
            </div>
          </div>
        ))
      )}
    </>
  );
}

export default function PredictionInfo({ dataUrl, predictions, forecast, task, modelName, dataName, onWindowExplain, windowExplainDisabled, bestVisualization, bestHeading, bestOptimize, bestMetrics }: Props) {
  const [textContent, setTextContent] = useState<string | null>(null);

  useEffect(() => {
    if (task === "text" && dataUrl) {
      fetch(dataUrl).then((r) => r.text()).then(setTextContent).catch(() => setTextContent(null));
    }
  }, [task, dataUrl]);

  if (task === "image" || task === "text") {
    const ranked = [...(predictions ?? [])]
      .sort((a, b) => b.probability - a.probability)
      .slice(0, 3);

    const sectionLabel = `text-[clamp(0.75rem,1.1vw,0.875rem)] ${SECTION_LABEL_STYLE}`;

    return (
      <div className="flex h-full min-h-0 flex-col overflow-hidden rounded-xl border-2 border-[#6519AC] bg-white px-4 py-3 shadow-[0_3px_14px_rgba(101,25,172,0.10)]">
        <ModelHeader task={task} modelName={modelName} dataName={dataName} explainer={bestHeading} optimize={bestOptimize} />
        <div className={`grid min-h-0 flex-1 gap-3 ${task === "text" ? "grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)] grid-rows-[minmax(0,1fr)_minmax(0,1fr)_minmax(0,2fr)]" : "grid-cols-3"}`}>
          <section className={`flex min-h-0 min-w-0 flex-col gap-1.5 ${task === "text" ? "col-start-1 row-start-1" : ""}`}>
            {task === "text" ? (
              <div className="flex min-h-0 min-w-0 flex-1 items-stretch gap-2 overflow-hidden">
                <h3 className={`${sectionLabel} w-14 shrink-0 pt-2`}>Input</h3>
                <p
                  title={textContent ?? "Loading..."}
                  className="min-h-0 min-w-0 flex-1 overflow-y-auto whitespace-pre-wrap break-words rounded-md border bg-gray-50 px-2.5 py-2 font-hand font-light leading-snug text-gray-800"
                  style={{ fontSize: "clamp(0.9375rem, min(1.15vw, 1.6dvh), 1.2rem)" }}
                >
                  {textContent ?? "Loading..."}
                </p>
              </div>
            ) : (
              <>
                <h3 className={sectionLabel}>Input</h3>
                {dataUrl && <RetryImage src={dataUrl} alt="Original" className="min-h-0 w-full flex-1 rounded-lg bg-gray-50 object-contain" />}
              </>
            )}
          </section>
          <section className={`flex min-h-0 min-w-0 flex-col gap-1.5 border-l border-gray-200 pl-3 ${task === "text" ? "col-start-2 row-span-3 row-start-1" : ""}`}>
            <h3 className={sectionLabel}>Best Explainer</h3>
            {bestVisualization}
          </section>
          <div className={task === "text" ? "contents" : "grid min-h-0 min-w-0 grid-rows-2 gap-2 border-l border-gray-200 pl-3"}>
            <section className={`flex min-h-0 min-w-0 flex-col gap-1 ${task === "text" ? "col-start-1 row-start-2 border-t border-gray-100 pt-1" : ""}`}>
              {task === "text" ? (
                <div className="flex min-h-0 min-w-0 flex-1 items-stretch gap-2 overflow-hidden">
                  <h3 className={`${sectionLabel} w-14 shrink-0 pt-2`}>Output</h3>
                  <div className="grid min-h-0 min-w-0 flex-1 grid-cols-3 gap-1.5 overflow-hidden">
                    {NAMED_SCALE.map((className) => {
                      const prediction = predictions?.find((item) => item.class_name.trim().toUpperCase() === className);
                      const isTop = prediction && prediction.probability === Math.max(...(predictions ?? []).map((item) => item.probability));
                      return (
                        <span
                          key={className}
                          title={`${className}: ${prediction ? `${prediction.probability.toFixed(1)}%` : "n/a"}`}
                          className={`flex min-h-0 min-w-0 flex-col items-center justify-center overflow-hidden rounded-md border px-1.5 py-1 text-center text-[clamp(0.6875rem,min(0.8vw,1.5dvh),0.9375rem)] font-semibold leading-tight ${isTop ? "border-blue-200 bg-blue-50 text-blue-800" : "border-gray-200 bg-gray-50 text-gray-600"}`}
                        >
                          <span className="max-w-full truncate">{className}</span>
                          <span className="mt-1 tabular-nums">{prediction ? `${prediction.probability.toFixed(1)}%` : "—"}</span>
                        </span>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <>
                <h3 className={sectionLabel}>Output</h3>
                <ol className="grid min-h-0 flex-1 grid-rows-3 gap-1" aria-label="Top image predictions">
                  {ranked.map((prediction, index) => (
                    <li
                      key={prediction.class_name}
                      className={`flex min-h-0 min-w-0 items-center gap-1.5 overflow-hidden rounded-lg px-2 ring-1 ring-inset [container-type:size] ${index === 0 ? "bg-blue-50 ring-blue-200" : "bg-gray-50 ring-gray-100"}`}
                    >
                      <span className={`grid h-[min(75cqh,1.4rem)] w-[min(75cqh,1.4rem)] shrink-0 place-items-center rounded-md text-[clamp(0.5rem,46cqh,0.875rem)] font-semibold leading-none tabular-nums ${index === 0 ? "bg-blue-600 text-white" : "bg-white text-gray-600"}`}>
                        {index + 1}
                      </span>
                      <span title={prediction.class_name} className={`min-w-0 flex-1 truncate text-[clamp(0.625rem,min(53cqh,8cqw),1.125rem)] leading-tight ${index === 0 ? "font-semibold text-blue-950" : "text-gray-700"}`}>
                        {prediction.class_name}
                      </span>
                      <span className={`shrink-0 text-[clamp(0.625rem,min(48cqh,7cqw),1rem)] font-semibold leading-none tabular-nums ${index === 0 ? "text-blue-700" : "text-gray-600"}`}>
                        {prediction.probability.toFixed(1)}%
                      </span>
                    </li>
                  ))}
                </ol>
                </>
              )}
            </section>
            <section className={`flex min-h-0 min-w-0 flex-col gap-1 border-t border-gray-100 pt-1 ${task === "text" ? "col-start-1 row-start-3" : ""}`}>
              <h3 className={sectionLabel}>Evaluation Metrics</h3>
              {bestMetrics}
            </section>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col overflow-hidden rounded-xl border-2 border-[#6519AC] bg-white px-4 py-3 shadow-[0_3px_14px_rgba(101,25,172,0.10)]">
      <ModelHeader task={task} modelName={modelName} dataName={dataName} />
      <div className={`flex gap-4 ${forecast ? "min-h-0 flex-1 flex-col" : ""}`}>
        {forecast ? (
          <div className="min-h-0 w-full flex-1 rounded-lg border bg-gray-50 p-2">
            <ForecastChart forecast={forecast} onWindowExplain={onWindowExplain} pointSelection={modelName === "moment"} disabled={windowExplainDisabled} />
          </div>
        ) : (
          <div className="flex h-24 w-56 shrink-0 items-center justify-center rounded-lg border bg-gray-50 text-xs text-gray-400">
            Time-series data loaded
          </div>
        )}

        {!!predictions?.length && (
          <div className="flex min-w-0 flex-1 flex-col gap-1.5">
            <p className={SECTION_LABEL}>{predictions.length <= FULL_LIST_MAX ? "Predictions" : "Top-3 Predictions"}</p>
            <PredictionDistribution predictions={predictions} />
          </div>
        )}
      </div>
    </div>
  );
}
