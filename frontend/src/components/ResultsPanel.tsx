"use client";
import { ECG_RANKING_METRICS, isEcgDiagnosisModel, rankEcgResults } from "@/lib/ecg-diagnosis";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { ExplainerResult, JobStatus, TaskType } from "@/lib/types";
import {
  DEFAULT_METRIC_WEIGHTS, MetricDef, getMetricValues, metricsForTask,
} from "@/lib/metrics";
import ResultCard, { type ResultCardLayout } from "./ResultCard";
import ProgressIndicator from "./ProgressIndicator";

interface Props {
  results: ExplainerResult[];
  task: TaskType;
  rankingMetric: string;
  job: JobStatus | null;
  loading: boolean;
  hiddenExplainers?: string[];
  metricWeights?: Record<string, number>;
  onWeightChange?: (metric: string, value: number) => void;
  onResetWeights?: () => void;
  className?: string;
  featuredPredictionPanel?: ResultCardLayout;
}

/** Weighted average over the metrics available for the task.
 *
 * A metric the backend could not compute counts as 0 (getMetricValues), rather than being
 * dropped from the average — dropping it used to give an explainer with no metrics at all
 * an empty average, i.e. a score of 0, which beat every real (sign-flipped, hence
 * negative) Robustness/Compactness score and floated it to rank 1.
 */
function getRankScore(
  r: ExplainerResult,
  weights: Record<string, number>,
  task: TaskType,
): number {
  const values = getMetricValues(r, task);
  let sum = 0, total = 0;
  for (const { key } of metricsForTask(task)) {
    const w = weights[key] ?? 0;
    if (w <= 0) continue;
    sum += values[key] * w;
    total += w;
  }
  return total > 0 ? sum / total : 0;
}

// The expanded text grid scrolls independently and keeps a full-height heatmap per card.
const TEXT_CARD_HEIGHT = "clamp(24rem, 68dvh, 38rem)";

function rerank(results: ExplainerResult[], weights: Record<string, number>, task: TaskType): ExplainerResult[] {
  const completed = results.filter((r) => r.status === "completed").map((r) => ({ ...r }));
  completed.sort((a, b) => getRankScore(b, weights, task) - getRankScore(a, weights, task));
  completed.forEach((r, i) => { r.rank = i + 1; });
  return [...completed, results.filter((r) => r.status !== "completed")].flat();
}

interface WeightControlsProps {
  metricWeights: Record<string, number>;
  onWeightChange: (metric: string, value: number) => void;
  onResetWeights: () => void;
  metricDefs: Pick<MetricDef, "key" | "label">[];
}

function WeightControls({ metricWeights, onWeightChange, onResetWeights, metricDefs }: WeightControlsProps) {
  const [gearOpen, setGearOpen] = useState(false);
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [editingVal, setEditingVal] = useState("");
  const gearRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!gearOpen) return;
    const handler = (e: MouseEvent) => {
      if (gearRef.current && !gearRef.current.contains(e.target as Node)) setGearOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [gearOpen]);

  const activeCount = metricDefs.filter(({ key }) => (metricWeights[key] ?? 0) > 0).length;
  const total = metricDefs.reduce((s, { key }) => s + (metricWeights[key] ?? 0), 0);

  return (
    <div className="flex items-center gap-2">
      {/* One toggle per metric available for the task */}
      <div className="flex gap-1">
        {metricDefs.map(({ key, label }) => {
          const active = (metricWeights[key] ?? 0) > 0;
          const isLast = active && activeCount === 1;
          return (
            <button
              key={key}
              onClick={() => { if (!isLast) onWeightChange(key, active ? 0 : 1); }}
              disabled={isLast}
              title={isLast ? "At least one metric required" : undefined}
              className={`flex items-center gap-1 text-[0.6875rem] font-semibold px-2.5 py-1 rounded-lg border transition-all ${
                active
                  ? isLast
                    ? "bg-blue-50 border-blue-200 text-blue-400 cursor-not-allowed"
                    : "bg-blue-50 border-blue-300 text-blue-600"
                  : "bg-white border-gray-200 text-gray-400 hover:border-blue-200 hover:text-blue-400"
              }`}
            >
              {label}
              <svg className="w-2.5 h-2.5 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2.5} d="M12 19V5M5 12l7-7 7 7" />
              </svg>
            </button>
          );
        })}
      </div>

      {/* Gear */}
      <div ref={gearRef} className="relative">
        <button
          onClick={() => setGearOpen((o) => !o)}
          className={`w-6 h-6 flex items-center justify-center rounded transition-colors ${
            gearOpen ? "text-blue-500 bg-blue-50" : "text-gray-400 hover:text-blue-500 hover:bg-gray-100"
          }`}
          title="Adjust weights"
        >
          <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
              d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
          </svg>
        </button>

        {gearOpen && (
          <div className="absolute right-0 top-8 z-30 w-56 bg-white border border-gray-200 rounded-xl shadow-lg p-3">
            <div className="flex items-center justify-between mb-2.5">
              <span className="text-[0.625rem] font-semibold text-gray-500 uppercase tracking-wide">Adjust Weights</span>
              <button onClick={onResetWeights} className="text-[0.625rem] text-gray-400 hover:text-blue-600 transition-colors">reset</button>
            </div>
            <div className="flex flex-col gap-2.5">
              {metricDefs.map(({ key, label }) => {
                const w = metricWeights[key] ?? 0;
                const pct = total > 0 ? Math.round((w / total) * 100) : 0;
                return (
                  <div key={key} className="flex flex-col gap-1">
                    <div className="flex items-center gap-2">
                      <span className={`text-[0.6875rem] flex-1 truncate ${w > 0 ? "text-gray-600" : "text-gray-300"}`}>{label}</span>
                      <span className={`text-[0.625rem] font-mono tabular-nums w-7 text-right ${w > 0 ? "text-blue-500" : "text-gray-300"}`}>
                        {w > 0 ? `${pct}%` : "—"}
                      </span>
                      <div className="flex items-center gap-1">
                        <button
                          onClick={() => onWeightChange(key, Math.max(0, Math.round((w - 0.1) * 10) / 10))}
                          disabled={w <= 0.1 && activeCount === 1}
                          className="w-5 h-5 rounded border border-gray-200 text-gray-400 hover:text-gray-700 hover:border-gray-300 flex items-center justify-center text-xs leading-none transition-colors disabled:opacity-30 disabled:cursor-not-allowed"
                        >−</button>
                        {editingKey === key ? (
                          <input
                            autoFocus
                            type="number"
                            min={0} max={9} step={0.1}
                            value={editingVal}
                            onChange={(e) => setEditingVal(e.target.value)}
                            onBlur={() => {
                              const parsed = parseFloat(editingVal);
                              const clamped = Math.round(Math.min(9, Math.max(0, isNaN(parsed) ? w : parsed)) * 10) / 10;
                              if (!(clamped === 0 && activeCount === 1)) onWeightChange(key, clamped);
                              setEditingKey(null);
                            }}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                              if (e.key === "Escape") setEditingKey(null);
                            }}
                            className="w-8 text-center text-xs font-mono border border-blue-300 rounded outline-none bg-white text-gray-800"
                          />
                        ) : (
                          <span
                            onClick={() => { setEditingKey(key); setEditingVal(String(w)); }}
                            className={`w-8 text-center text-xs font-mono tabular-nums cursor-text rounded hover:bg-gray-100 px-0.5 ${w > 0 ? "text-gray-700" : "text-gray-300"}`}
                          >
                            {w.toFixed(1)}
                          </span>
                        )}
                        <button
                          onClick={() => onWeightChange(key, Math.min(9, Math.round((w + 0.1) * 10) / 10))}
                          className="w-5 h-5 rounded border border-gray-200 text-gray-400 hover:text-gray-700 hover:border-gray-300 flex items-center justify-center text-xs leading-none transition-colors"
                        >+</button>
                      </div>
                    </div>
                    <div className="h-1 rounded-full bg-gray-100 overflow-hidden">
                      <div className="h-full rounded-full bg-blue-300 transition-all duration-300" style={{ width: `${pct}%` }} />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default function ResultsPanel({ results, task, job, loading, hiddenExplainers = [], metricWeights = DEFAULT_METRIC_WEIGHTS, onWeightChange, onResetWeights, className, featuredPredictionPanel }: Props) {
  const [expanded, setExpanded] = useState(false);

  const handleWeightChange = onWeightChange ?? (() => {});
  const handleResetWeights = onResetWeights ?? (() => {});

  // Only the metrics the backend computes for this task can be ranked on or labelled —
  // ECG forecasts rank methods with metrics computed on waveform groups.
  const heartRate = job?.heart_rate;
  const isHeartRate = isEcgDiagnosisModel(job?.model_name);
  const isGroupedForecast = job?.model_name === "moment" && Boolean(job?.forecast);
  const metricDefs = isHeartRate ? ECG_RANKING_METRICS : metricsForTask(task);
  const activeMetrics = metricDefs
    .filter(({ key }) => (metricWeights[key] ?? 0) > 0)
    .map(({ key }) => key);

  const rankLabel = activeMetrics.length === 0
    ? "no metrics"
    : activeMetrics.length === metricDefs.length && metricDefs.length > 1
    ? "weighted avg"
    : metricDefs.filter(({ key }) => activeMetrics.includes(key)).map(({ label }) => label).join(", ");

  // Only show completed/failed/not_supported as real cards — pending ones are not yet visible
  const visibleResults = results
    .filter((r) => !hiddenExplainers.includes(r.explainer_name))
    .filter((r) => r.status === "completed" || r.status === "failed" || r.status === "not_supported");

  // Show a single placeholder for the currently running (or first pending) explainer
  const currentExplainerName = loading
    ? (results.find((r) => r.status === "running") ?? results.find((r) => r.status === "pending"))?.explainer_name
    : undefined;
  const currentPlaceholder: ExplainerResult[] = currentExplainerName && !hiddenExplainers.includes(currentExplainerName)
    ? [{
        explainer_name: currentExplainerName,
        display_name: currentExplainerName,
        status: "pending" as const,
        rank: null, visualization_url: null,
        mu_fidelity: null, abpc: null, sensitivity: null, complexity: null,
        not_supported_reason: null, error_message: null,
        token_attributions: null, current_step: null,
      }]
    : [];

  const rankedResults = [
    ...(isHeartRate
      ? rankEcgResults(visibleResults, metricWeights).filter((result) => !(heartRate && result.rank === 1 && result.wave_attribution))
      : rerank(visibleResults, metricWeights, task).filter((r) => r.status !== "failed")),
    ...currentPlaceholder,
  ];

  const topExplainer = featuredPredictionPanel && rankedResults[0]?.status === "completed"
    ? rankedResults[0]
    : null;
  const candidates = topExplainer ? rankedResults.slice(1) : rankedResults;


  if (expanded) {
    return (
      <div className="fixed inset-0 z-50 bg-white overflow-y-auto">
        <div className="sticky top-0 bg-white border-b border-gray-200 px-6 py-3 flex items-center justify-between z-10">
          <div className="flex items-center gap-3 min-w-0">
            <h3 className="text-lg font-semibold text-gray-800 flex-shrink-0">
              {isHeartRate ? "OTHER EXPLAINERS" : "Explanation Results"}
              {!isHeartRate && <span className="font-normal text-gray-400 ml-1 text-base">(ranked by {rankLabel})</span>}
            </h3>
          </div>
          <div className="flex items-center gap-4">
            <WeightControls
              metricWeights={metricWeights}
              onWeightChange={handleWeightChange}
              onResetWeights={handleResetWeights}
              metricDefs={metricDefs}
            />
            <button
              onClick={() => setExpanded(false)}
              className="flex items-center gap-1 text-sm text-gray-500 hover:text-gray-700 border border-gray-300 rounded-lg px-3 py-1.5"
            >
              <svg className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
              </svg>
              Close
            </button>
          </div>
        </div>
          <div className="p-6 overflow-y-auto" style={{ height: "calc(100vh - 61px)" }}>
          {/* A time-series attribution is a wide strip chart, so it gets three per row
              where an image gets five — a fifth of the width turned it into a tall narrow
              column that object-contain then letterboxed into a sliver. Both wrap onto the
              next row, with rows sized so two of them fill the viewport — except text,
              which needs its own full card height (half a viewport clipped the metrics). */}
          <div
            className={`grid gap-3 ${task === "text" ? "grid-cols-1 sm:grid-cols-2 2xl:grid-cols-3" : task === "timeseries" ? "grid-cols-1 sm:grid-cols-2 2xl:grid-cols-3" : "grid-cols-2 lg:grid-cols-3 2xl:grid-cols-5"}`}
            style={{ gridAutoRows: isGroupedForecast ? "max(27rem, calc((100dvh - 120px) / 2))" : isHeartRate ? "calc(var(--ecg-wave-height) + var(--ecg-result-card-controls-height))" : task === "text" ? TEXT_CARD_HEIGHT : "calc((100dvh - 61px - 48px - 16px) / 2)" }}
          >
            {rankedResults.map((r, i) => (
              <div key={r.explainer_name} className="animate-card-in h-full" style={{ animationDelay: `${i * 60}ms` }}>
                <ResultCard result={r} task={task} activeMetrics={activeMetrics} metricWeights={metricWeights} modelName={job?.model_name} dataUrl={job?.original_data_url} heartRate={heartRate} forecast={job?.forecast} isExpanded />
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const cardContainerClass = isGroupedForecast ? "min-h-[27rem] flex-1 overflow-y-hidden" : isHeartRate ? "min-h-[calc(var(--ecg-wave-height)+var(--ecg-result-card-controls-height))] flex-1 overflow-y-hidden" : task === "image" ? "min-h-0 flex-1 overflow-y-hidden" : "min-h-0 flex-1 overflow-y-hidden";
  // How many cards fit before the strip scrolls horizontally. Text gets 3: a token
  // heatmap needs the width to stay readable, and there is now one metric row per
  // metric under it. Time-series strips are wider still, so they get 2.
  const visibleCards = task === "timeseries" ? 2 : task === "text" ? 3 : 4;
  const stripCardWidth = `calc((100% - ${0.75 * (visibleCards - 1)}rem) / ${visibleCards})`;
  const cardWidth = isHeartRate ? `min(100%, max(16rem, ${stripCardWidth}))` : stripCardWidth;
  const resultStripClass = task === "timeseries"
    ? `timeseries-explainer-strip ${cardContainerClass}`
    : `flex gap-3 overflow-x-auto pb-2 ${cardContainerClass}`;
  const equalFeaturedLayout = (task === "text" || task === "image") && Boolean(featuredPredictionPanel);
  const featuredLayoutRef = useRef<HTMLDivElement>(null);
  const [featuredRowOffset, setFeaturedRowOffset] = useState(0);
  const featuredRowOffsetRef = useRef(0);

  useLayoutEffect(() => {
    const root = featuredLayoutRef.current;
    if (!equalFeaturedLayout || !root) {
      featuredRowOffsetRef.current = 0;
      setFeaturedRowOffset(0);
      return;
    }

    let frame = 0;
    const measure = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        const visualizations = root.querySelectorAll<HTMLElement>("[data-featured-visualization]");
        if (visualizations.length < 2) return;
        const topHeight = visualizations[0].getBoundingClientRect().height;
        const bottomHeight = visualizations[1].getBoundingClientRect().height;
        if (topHeight <= 0 || bottomHeight <= 0) return;
        // Moving half the measured difference from one row to the other makes the
        // visualization areas converge to the same height, regardless of headers,
        // metric rows, responsive text wrapping, or viewport size.
        const adjustment = (bottomHeight - topHeight) / 2;
        const nextOffset = Math.max(-160, Math.min(160, featuredRowOffsetRef.current + adjustment));
        if (Math.abs(featuredRowOffsetRef.current - nextOffset) < 0.5) return;
        featuredRowOffsetRef.current = nextOffset;
        setFeaturedRowOffset(nextOffset);
      });
    };

    const resizeObserver = new ResizeObserver(measure);
    resizeObserver.observe(root);
    const observeVisualizationNodes = () => {
      root.querySelectorAll<HTMLElement>("[data-featured-visualization]").forEach((node) => resizeObserver.observe(node));
      measure();
    };
    const mutationObserver = new MutationObserver(observeVisualizationNodes);
    mutationObserver.observe(root, { childList: true, subtree: true });
    observeVisualizationNodes();

    return () => {
      cancelAnimationFrame(frame);
      mutationObserver.disconnect();
      resizeObserver.disconnect();
    };
  }, [equalFeaturedLayout, task, results.length, hiddenExplainers.length]);

  // Image and Text have a model header and a section label above the featured
  // visualization. Other Explainers has its own title plus each card's heading and
  // metric grid below the visualization. The measured offset compensates for this
  // chrome and adapts to the actual content and viewport.
  const featuredGridStyle = task === "image" || task === "text"
    ? {
        gridTemplateRows:
          `minmax(0, calc((100% - 0.75rem) / 2 + ${featuredRowOffset}px)) minmax(0, calc((100% - 0.75rem) / 2 - ${featuredRowOffset}px))`,
      }
    : undefined;

  return (
    <div
      ref={featuredLayoutRef}
      className={`min-w-0 w-full ${equalFeaturedLayout ? "grid min-h-0 grid-rows-[minmax(0,1fr)_minmax(0,1fr)] gap-y-3" : "flex flex-col"}${className ? ` ${className}` : ""}`}
      style={featuredGridStyle}
    >
      {featuredPredictionPanel && (
        <div className={`min-h-0 ${equalFeaturedLayout ? "" : `mb-3 ${task === "text" ? "flex-[1.2]" : "flex-[1.1]"}`}`}>
          {topExplainer ? (
            <ResultCard
              key={topExplainer.explainer_name}
              result={topExplainer}
              task={task}
              activeMetrics={activeMetrics}
              metricWeights={metricWeights}
              modelName={job?.model_name}
              dataUrl={job?.original_data_url}
              renderLayout={featuredPredictionPanel}
            />
          ) : featuredPredictionPanel({
            visualization: <p className="text-sm text-gray-500">{loading ? "Waiting for results…" : "No completed explainer"}</p>,
            heading: null,
            optimize: null,
            metrics: null,
          })}
        </div>
      )}
      <ProgressIndicator job={job} loading={loading} />
      <section className={`flex min-h-0 min-w-0 flex-col ${featuredPredictionPanel ? `rounded-xl border border-gray-200 bg-white p-3 shadow-sm ${equalFeaturedLayout ? "" : "flex-1"}` : "flex-1"}`}>
        <div className="flex shrink-0 items-center justify-between mb-2">
          <div className="flex items-center gap-2 min-w-0">
            <h3 className="text-base font-semibold text-gray-700 flex-shrink-0">
              {featuredPredictionPanel || isHeartRate ? "OTHER EXPLAINERS" : "Explanation Results"}
            </h3>
          </div>
          <button
            onClick={() => setExpanded(true)}
            className="flex items-center gap-1 text-sm text-blue-600 hover:text-blue-700 border border-blue-200 rounded-md px-2 py-0.5"
          >
            <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5v-4m0 4h-4m4 0l-5-5" />
            </svg>
            Expand ({rankedResults.length})
          </button>
        </div>
        <div className={featuredPredictionPanel ? "flex min-h-0 flex-1 gap-3 overflow-x-auto overflow-y-hidden pb-2" : resultStripClass}>
          {candidates.map((r, i) => (
            <div key={r.explainer_name} className={`animate-card-in min-w-0 ${task === "timeseries" ? "h-full" : `shrink-0 ${isGroupedForecast ? "self-stretch" : "h-full"}`}`} style={{
              ...(task === "timeseries" ? { flex: "0 0 calc((100% - 0.75rem) / 2)" } : { width: cardWidth }),
              animationDelay: `${i * 60}ms`,
            }}>
              <ResultCard result={r} task={task} activeMetrics={activeMetrics} metricWeights={metricWeights} modelName={job?.model_name} dataUrl={job?.original_data_url} heartRate={heartRate} forecast={job?.forecast} />
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
