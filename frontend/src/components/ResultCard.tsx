"use client";
import { type ReactNode, useState, useCallback, useRef, useEffect } from "react";
import { createPortal } from "react-dom";
import Link from "next/link";
import { ExplainerResult, ForecastInfo, HeartRateInfo, TaskType } from "@/lib/types";
import { isMetricMissing, metricsForTask } from "@/lib/metrics";
import RetryImage from "./RetryImage";
import ForecastWaveRanks from "./ForecastWaveRanks";
import ECGXaiMetrics from "./ECGXaiMetrics";
import { ECGAttributionCard, ECGAttributionInfo } from "./HeartRateOutput";
import AttributionMethodInfo from "./AttributionMethodInfo";
import MetricHint from "./MetricHint";
import { requestOptimizerStage } from "@/lib/optimizerHandoff";

export type ResultCardLayout = (parts: { visualization: ReactNode; heading: ReactNode; optimize: ReactNode; metrics: ReactNode }) => ReactNode;

interface Props {
  result: ExplainerResult;
  task: TaskType;
  activeMetrics: string[];
  metricWeights?: Record<string, number>;
  modelName?: string;
  dataUrl?: string | null;
  isExpanded?: boolean;
  heartRate?: HeartRateInfo | null;
  forecast?: ForecastInfo | null;
  renderLayout?: ResultCardLayout;
}

const BAR_HEIGHTS = [45, 85, 35, 100, 60, 75, 40, 90, 55, 70];

export default function ResultCard({ result, task, activeMetrics, metricWeights = {}, modelName, dataUrl, isExpanded, renderLayout, heartRate, forecast }: Props) {
  const [showZoom, setShowZoom] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  // The zoom overlay is portalled to <body>. It has to be: the card wrapper keeps a
  // `transform` after its entry animation (fill-mode: both), which makes it the
  // containing block for position:fixed children — so rendering the overlay in place
  // would size it to the card and then clip it against the card's overflow-hidden.
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  const dragRef = useRef<{ startX: number; startY: number; panX: number; panY: number } | null>(null);

  const zoomUrl = (task === "timeseries" && result.visualization_url)
    ? result.visualization_url.replace(".png", "_expanded.png")
    : result.visualization_url;

  const handleWheel = useCallback((e: React.WheelEvent) => {
    e.preventDefault();
    setZoom((z) => Math.min(8, Math.max(0.5, z - e.deltaY * 0.001)));
  }, []);

  const handleMouseDown = useCallback((e: React.MouseEvent) => {
    e.preventDefault();
    dragRef.current = { startX: e.clientX, startY: e.clientY, panX: pan.x, panY: pan.y };
  }, [pan]);

  const handleMouseMove = useCallback((e: React.MouseEvent) => {
    if (!dragRef.current) return;
    setPan({
      x: dragRef.current.panX + (e.clientX - dragRef.current.startX),
      y: dragRef.current.panY + (e.clientY - dragRef.current.startY),
    });
  }, []);

  const handleMouseUp = useCallback(() => { dragRef.current = null; }, []);

  const isCompleted = result.status === "completed";
  const isNotSupported = result.status === "not_supported";
  const isFailed = result.status === "failed";
  const isRunning = result.status === "running" || result.status === "pending";

  // Every metric the backend computes for this task gets its own row. A metric the
  // backend could not produce for this explainer counts as 0 and is flagged as such.
  const compactMetrics = task === "image" || task === "text";
  const textFallbackAttributions = result.normalized_word_attributions ?? result.token_attributions;
  const metrics = metricsForTask(task).map((def) => ({
    key: def.key,
    label: def.label,
    value: (def.xaiKey ? result.xai_metrics?.[def.xaiKey]?.score : result[def.field]) ?? 0,
    missing: isMetricMissing(result, def),
  }));
  // The displayed share is relative to this task's active metrics only. Including
  // weights from other tasks (or ECG-only metrics) incorrectly turned four equal
  // text/image weights into values such as 13% instead of 25%.
  const totalWeight = metrics.reduce(
    (sum, metric) => sum + (activeMetrics.includes(metric.key) ? metricWeights[metric.key] ?? 0 : 0),
    0,
  );

  const zoomModal = mounted && showZoom && zoomUrl && createPortal(
    <div
      className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center overflow-hidden"
      onClick={() => { setShowZoom(false); setZoom(1); setPan({ x: 0, y: 0 }); }}
      onWheel={handleWheel}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
      style={{ cursor: dragRef.current ? "grabbing" : "grab" }}
    >
      <button
        onClick={(e) => { e.stopPropagation(); setShowZoom(false); setZoom(1); setPan({ x: 0, y: 0 }); }}
        className="absolute top-4 right-4 text-white bg-black/40 hover:bg-black/60 rounded-full w-8 h-8 flex items-center justify-center transition-colors z-10"
      >
        <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      <RetryImage
        src={zoomUrl}
        alt={result.display_name}
        onMouseDown={handleMouseDown}
        onClick={(e) => e.stopPropagation()}
        style={{
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          transformOrigin: "center",
          transition: dragRef.current ? "none" : "transform 0.1s",
          maxWidth: "90vw",
          maxHeight: "90vh",
          objectFit: "contain",
          userSelect: "none",
        }}
      />
    </div>,
    document.body
  );

  const rankBadge = result.rank == null ? null : (
    <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-blue-600 text-xs font-bold text-white shadow">
      #{result.rank}
    </span>
  );

  const hasEcgAttribution = Boolean(isCompleted && heartRate && result.wave_attribution);
  const visualization = (
    <div
      data-featured-visualization={task === "image" || task === "text" ? "true" : undefined}
      className={`relative ${task === "image" ? "min-h-0 flex-1 bg-white" : "min-h-0 flex-1 bg-gray-50"}`}
    >
      {!heartRate && rankBadge && <div className="absolute left-2 top-2 z-10">{rankBadge}</div>}
      {isCompleted && heartRate && result.wave_attribution && (
        <ECGAttributionCard data={heartRate} attribution={result.wave_attribution} method={result.explainer_name} />
      )}
      {isCompleted && result.forecast_wave_intervals && (
        <ForecastWaveRanks intervals={result.forecast_wave_intervals} unsigned={result.explainer_name === "VarGrad"} forecast={forecast} />
      )}
      {isCompleted && !(heartRate && result.wave_attribution) && !result.forecast_wave_intervals && result.visualization_url && (
        <>
          <RetryImage
            src={result.visualization_url}
            alt={result.display_name}
            className={task === "image" ? "mx-auto block h-full w-auto max-w-full object-contain" : task === "timeseries" ? "mx-auto block h-full max-h-48 w-full object-contain" : "w-full h-full object-contain"}
            draggable={false}
          />
          {/* Unified action buttons — all tasks */}
          <div className="absolute bottom-2 right-2 flex items-center gap-1">
            {/* Expand (full screen modal) */}
            <button
              onClick={() => { setShowZoom(true); setZoom(1); setPan({ x: 0, y: 0 }); }}
              className="bg-white/90 hover:bg-white rounded-md p-1 text-gray-600 hover:text-blue-700 shadow-sm transition-colors"
              title="Expand to full screen"
            >
              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 8V4m0 0h4M4 4l5 5m11-1V4m0 0h-4m4 0l-5 5M4 16v4m0 0h4m-4 0l5-5m11 5v-4m0 4h-4m4 0l-5-5" />
              </svg>
            </button>
            {/* Download */}
            <a
              href={task === "timeseries" ? result.visualization_url.replace(".png", "_bundle.zip") : (result.visualization_url ?? "")}
              download={task === "timeseries" ? `${result.explainer_name}_attribution.zip` : `${result.explainer_name}_xai_result.png`}
              className="bg-white/90 hover:bg-white rounded-md p-1 text-gray-600 hover:text-blue-700 shadow-sm transition-colors"
              title={task === "timeseries" ? "Download ZIP (graphs + Excel)" : "Download image"}
            >
              <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
              </svg>
            </a>
          </div>
        </>
      )}
      {isCompleted && task === "text" && !result.visualization_url && textFallbackAttributions && (
        <div className="absolute bottom-0 left-0 right-0 bg-white/90 p-2 max-h-[50%] overflow-y-auto">
          <div className="flex flex-wrap gap-0.5">
            {textFallbackAttributions.map((ta, i) => (
              <span
                key={i}
                className="px-0.5 py-px rounded text-[0.625rem]"
                style={{
                  backgroundColor: `rgba(${result.attribution_directionality === "unsigned" ? "154, 91, 43" : ta.score < 0 ? "37, 99, 235" : "239, 68, 68"}, ${Math.min(Math.abs(ta.score), 1) * 0.7})`,
                  color: Math.abs(ta.score) > 0.5 ? "white" : "inherit",
                }}
                title={`${ta.token}: ${ta.score.toFixed(3)}`}
              >
                {ta.token}
              </span>
            ))}
          </div>
        </div>
      )}
      {isNotSupported && (
        <div className="w-full h-full flex flex-col items-center justify-center text-gray-400 p-4">
          <svg className="w-8 h-8 mb-2" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
          </svg>
          <span className="text-xs text-center font-medium text-red-500">Not Supported</span>
        </div>
      )}
      {isFailed && (
        <div className="w-full h-full flex flex-col items-center justify-center text-red-400 p-4">
          <svg className="w-8 h-8 mb-2" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
          </svg>
          <span className="text-xs text-center">Error</span>
          {result.error_message && (
            <span className="text-xs text-center text-gray-400 mt-1 line-clamp-2">{result.error_message}</span>
          )}
        </div>
      )}
      {isRunning && (
        <div className="w-full h-full flex flex-col items-center justify-center gap-3 bg-gradient-to-b from-gray-50 to-blue-50">
          {/* Triple concentric spinning rings */}
          <div className="relative w-16 h-16 flex items-center justify-center">
            <div
              className="absolute inset-0 rounded-full border-2 border-transparent border-t-blue-200 border-r-blue-200 animate-spin"
              style={{ animationDuration: "3s" }}
            />
            <div
              className="absolute inset-[5px] rounded-full border-2 border-transparent border-t-blue-400 border-l-blue-400 animate-spin"
              style={{ animationDuration: "1.5s", animationDirection: "reverse" }}
            />
            <div
              className="absolute inset-[10px] rounded-full border-2 border-transparent border-t-blue-600 animate-spin"
              style={{ animationDuration: "0.75s" }}
            />
            <div className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
          </div>

          {/* Equalizer bars */}
          <div className="flex items-end gap-px" style={{ height: "22px" }}>
            {BAR_HEIGHTS.map((h, i) => (
              <div
                key={i}
                className="w-1.5 rounded-t-sm animate-bounce"
                style={{
                  height: `${h}%`,
                  backgroundColor: `rgba(59, 130, 246, ${0.2 + i * 0.08})`,
                  animationDelay: `${i * 65}ms`,
                  animationDuration: `${520 + (i % 4) * 130}ms`,
                }}
              />
            ))}
          </div>

          {/* Real step from backend */}
          <span className="text-[0.625rem] font-mono text-blue-400 tracking-wide w-full text-center px-2">
            {result.current_step ?? "Explaining..."}
          </span>
        </div>
      )}
    </div>
  );

  const heading = (
    <div className="flex min-w-0 flex-1 items-center gap-1.5">
      <h4 className={`min-w-0 truncate font-semibold text-gray-800 ${renderLayout ? "text-lg" : "text-base"}`} title={result.display_name}>{result.display_name}</h4>
      {heartRate && result.wave_attribution && <ECGAttributionInfo method={result.explainer_name} predicted={heartRate.predicted} />}
      {(task === "image" || task === "text") && <AttributionMethodInfo task={task} method={result.explainer_name} />}
    </div>
  );

  const optimize = isCompleted && modelName && dataUrl && (!heartRate || task === "timeseries") && !result.forecast_wave_intervals ? (
    <Link
      href={(() => {
        const p = new URLSearchParams({
          task, model: modelName,
          explainer: result.explainer_name,
          data_url: dataUrl,
          ...(result.hpo_params ? { current_params: JSON.stringify(result.hpo_params) } : {}),
          ...(result.visualization_url ? { viz_url: result.visualization_url } : {}),
          ...(result.mu_fidelity != null ? { mu_fidelity: String(result.mu_fidelity) } : {}),
          ...(result.abpc != null ? { abpc: String(result.abpc) } : {}),
          ...(result.sensitivity != null ? { sensitivity: String(result.sensitivity) } : {}),
          ...(result.complexity != null ? { complexity: String(result.complexity) } : {}),
        });
        return `/optimizer?${p.toString()}`;
      })()}
      onClick={(event) => {
        event.preventDefault();
        requestOptimizerStage(event.currentTarget.href);
      }}
      title="Open in Optimizer"
      prefetch={false}
      className="flex-shrink-0 flex items-center text-xs font-semibold text-blue-700 bg-white hover:bg-blue-50 border border-blue-200 rounded px-2 py-1 transition-all shadow-[0_3px_0_#cbd5e1] active:translate-y-[2px] active:shadow-[0_1px_0_#cbd5e1]"
    >
      Optimize
    </Link>
  ) : null;

  const metricGrid = isCompleted && (result.forecast_wave_intervals ? (
    <div className="mt-2 grid grid-cols-3 gap-1">
      {metrics.map((metric) => (
        <div key={metric.key} className="flex min-h-[68px] min-w-0 flex-col justify-center gap-1 rounded border border-slate-200 bg-slate-50 px-2 py-2">
          <div className="flex min-w-0 items-center gap-1 text-sm font-medium leading-tight text-slate-600"><span className="truncate">{metric.label}</span><MetricHint task="timeseries" metricKey={metric.key} mode="forecast" /></div>
          <div className="text-xl font-semibold leading-tight tabular-nums text-slate-900">{metric.missing ? "n/a" : metric.value.toFixed(3)}</div>
        </div>
      ))}
    </div>
  ) : heartRate ? (
    <div className="mt-1.5"><ECGXaiMetrics metrics={result.xai_metrics} large /></div>
  ) : (
    <div className={compactMetrics ? `grid grid-cols-2 grid-rows-2 ${renderLayout ? "min-h-0 flex-1 gap-1" : "mt-2 gap-1.5"}` : `flex flex-col ${isExpanded ? "mt-1 gap-0.5" : "mt-2 gap-1"}`}>
      {metrics.map((m) => {
        const isRanked = activeMetrics.includes(m.key);
        const pct = isRanked && metricWeights[m.key] != null && totalWeight > 0
          ? Math.round((metricWeights[m.key] / totalWeight) * 100)
          : null;

        if (compactMetrics) {
          return (
            <div
              key={m.key}
              className={`flex min-w-0 flex-col justify-center rounded-md border px-1.5 ${renderLayout ? "min-h-0 overflow-hidden [container-type:size]" : "py-1"} ${isRanked ? "border-slate-200 bg-slate-50" : "border-gray-100 bg-white"}`}
            >
              <div className={`flex min-w-0 items-center gap-1 font-medium leading-tight ${renderLayout && task === "text" ? "relative top-0.5" : ""} ${renderLayout ? (task === "text" ? "text-[clamp(0.6875rem,min(34cqh,11cqw),0.9375rem)]" : "text-[clamp(0.75rem,min(32cqh,11cqw),0.9375rem)]") : "text-[0.625rem]"} ${isRanked ? "text-slate-600" : "text-gray-500"}`}>
                <span className="truncate">{m.label}</span>
                <MetricHint task={task} metricKey={m.key} extra={m.missing ? "이 explainer에서는 값을 계산하지 못해 순위 계산에 0으로 반영됩니다." : undefined} />
              </div>
              <div className="mt-0.5 flex flex-wrap items-baseline justify-between gap-x-1">
                <span className={`font-semibold leading-tight ${renderLayout ? (task === "text" ? "text-[clamp(0.875rem,min(43cqh,16cqw),1.3125rem)]" : "text-[clamp(0.9375rem,min(40cqh,16cqw),1.25rem)]") : "text-xs"} ${m.missing || !isRanked ? "text-gray-500" : "text-slate-900"}`}>
                  {m.missing ? "n/a" : m.value.toFixed(3)}
                </span>
                {pct !== null && <span className={`leading-tight text-slate-500 ${renderLayout ? "text-[clamp(0.6875rem,min(25cqh,9cqw),0.8125rem)]" : "text-[0.625rem]"}`} title={`Ranking weight ${pct}%`}>{pct}%</span>}
              </div>
            </div>
          );
        }

        return (
          <div key={m.key} className={`flex items-center justify-between rounded-lg ${isExpanded ? "px-2 py-1" : "px-2.5 py-1.5"} ${isRanked ? "bg-gray-50 border border-gray-200" : "bg-white border border-gray-100"}`}>
            <p className={`flex items-center gap-1 font-medium ${isRanked ? "text-gray-700" : "text-gray-400"} ${isExpanded ? "text-sm" : "text-base"}`}>
              {m.label}
              <MetricHint task={task} metricKey={m.key} mode={result.forecast_wave_intervals ? "forecast" : undefined} />
              <svg className={`w-4 h-4 flex-shrink-0 ${isRanked ? "text-gray-500" : "text-gray-300"}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 19V5M5 12l7-7 7 7" />
              </svg>
              {pct !== null && (
                <span className="text-xs text-gray-400 font-normal">{pct}%</span>
              )}
            </p>
            <span
              className={`text-center py-0.5 rounded ${isExpanded ? "text-xs w-14" : "text-base w-20"} ${
                m.missing ? "text-gray-400 italic" : isRanked ? "text-gray-800 font-semibold" : "text-gray-300"
              }`}
              title={m.missing
                ? `${m.label} is not available for ${result.display_name} — counted as 0`
                : undefined}
            >
              {m.value.toFixed(3)}
              {m.missing && <span className="ml-0.5 not-italic text-[0.625rem] align-super">n/a</span>}
            </span>
          </div>
        );
      })}
    </div>
  ));

  if (renderLayout) {
    return <>{zoomModal}{renderLayout({ visualization, heading, optimize, metrics: metricGrid })}</>;
  }

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden rounded-xl border border-gray-200 bg-white shadow-sm">
      {zoomModal}
      {visualization}
      <div className={`shrink-0 ${hasEcgAttribution ? "px-3 py-2" : "p-3"}`}>
        <div className="flex items-center justify-between gap-1">
          {heartRate ? <div className="flex min-w-0 items-center gap-2">{rankBadge}{heading}</div> : heading}
          {optimize}
        </div>
        {metricGrid}
      </div>
    </div>
  );
}
