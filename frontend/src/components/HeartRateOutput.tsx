"use client";

import { type MouseEvent, useLayoutEffect, useRef, useState } from "react";
import { ECGWaveAttribution, ExplainerResult, HeartRateInfo } from "@/lib/types";
import { ECG_XAI_METRICS, UNIVARIATE_ECG_MODEL } from "@/lib/ecg-diagnosis";
import { ModelHeader, PredictionDistribution, SECTION_LABEL } from "./PredictionInfo";
import MetricHint from "./MetricHint";

const WAVES = ["P", "PR", "QRS", "ST", "T", "TP"] as const;
const POSITIVE = "#dc2626";
const NEGATIVE = "#2563eb";
const UNSIGNED = "#92400e";
const signed = (value: number) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(2)}`;

const TRACE_WIDTH = 540;
const TRACE_RIGHT = 515;
const traceLeft = (attribution?: ECGWaveAttribution) => attribution ? 52 : 25;

type ECGTraceProps = {
  data: HeartRateInfo;
  attribution?: ECGWaveAttribution;
  unsigned?: boolean;
};

function InteractiveECGTrace({ data, attribution, unsigned }: ECGTraceProps) {
  const [zoomStart, setZoomStart] = useState<number | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const pendingStart = useRef(0);
  const total = data.signal.length;
  const windowSize = Math.min(total, Math.max(2, data.view_end - data.view_start));
  const zoomed = zoomStart !== null;
  const trackScale = zoomed ? total / windowSize : 1;
  const lastStart = total - windowSize;

  useLayoutEffect(() => {
    const scroll = scrollRef.current;
    if (!scroll) return;
    scroll.scrollLeft = zoomed ? pendingStart.current / total * scroll.scrollWidth : 0;
  }, [total, zoomed]);

  const toggleZoom = (event: MouseEvent<HTMLButtonElement>) => {
    if (zoomed) {
      setZoomStart(null);
      return;
    }
    if (!lastStart) return;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.detail ? (event.clientX - bounds.left) / bounds.width * TRACE_WIDTH : TRACE_WIDTH / 2;
    const left = traceLeft(attribution);
    const position = Math.min(1, Math.max(0, (x - left) / (TRACE_RIGHT - left)));
    const center = position * (total - 1);
    const start = Math.min(lastStart, Math.max(0, Math.round(center - (windowSize - 1) / 2)));
    pendingStart.current = start;
    setZoomStart(start);
  };

  const toggleFullscreen = () => {
    const graph = scrollRef.current;
    if (!graph || !document.fullscreenEnabled) return;
    const action = document.fullscreenElement === graph
      ? document.exitFullscreen()
      : graph.requestFullscreen();
    void action.catch(() => {});
  };

  return (
    <div
      ref={scrollRef}
      className={`ecg-trace-fullscreen h-full min-w-0 w-full overflow-y-hidden ${zoomed ? "overflow-x-auto overscroll-x-contain" : "overflow-x-hidden"}`}
      onDoubleClick={(event) => { event.preventDefault(); toggleFullscreen(); }}
      onScroll={(event) => {
        if (!zoomed) return;
        const { scrollLeft, scrollWidth } = event.currentTarget;
        setZoomStart(Math.min(lastStart, Math.max(0, Math.round(scrollLeft / scrollWidth * total))));
      }}
    >
      <div className="h-full" style={{ width: `${trackScale * 100}%` }}>
        <button
          type="button"
          aria-label={zoomed ? "Restore full ECG graph" : "Zoom into ECG graph"}
          title="Double-click to view fullscreen"
          aria-pressed={zoomed}
          className={`sticky left-0 flex h-full select-none items-stretch rounded-sm text-left focus-visible:outline focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-blue-500 ${zoomed ? "cursor-zoom-out" : "cursor-zoom-in"}`}
          style={{ width: `${100 / trackScale}%` }}
          onClick={toggleZoom}
          onKeyDown={(event) => {
            if (!zoomed || (event.key !== "ArrowLeft" && event.key !== "ArrowRight")) return;
            event.preventDefault();
            scrollRef.current?.scrollBy({ left: (event.key === "ArrowLeft" ? -1 : 1) * event.currentTarget.clientWidth / 4 });
          }}
        >
          <ECGTrace data={data} attribution={attribution} unsigned={unsigned}
            start={zoomStart ?? 0} end={zoomed ? zoomStart + windowSize : total} />
        </button>
      </div>
    </div>
  );
}

function ECGTrace({ data, attribution, unsigned = false, start, end }: ECGTraceProps & {
  start: number;
  end: number;
}) {
  const full = start === 0 && end === data.signal.length;
  const signal = data.signal.slice(start, end);
  const min = Math.min(...signal);
  const max = Math.max(...signal);
  const left = traceLeft(attribution);
  const right = TRACE_RIGHT;
  const domainMin = attribution && min === max ? min - 0.5 : min;
  const domainMax = attribution && min === max ? max + 0.5 : max;
  const x = (index: number) => left + (index - start) / Math.max(end - start - 1, 1) * (right - left);
  const y = (value: number) => 96 - (value - domainMin) / (domainMax - domainMin || 1) * 58;
  const trimTop = Boolean(attribution && full);
  const points = signal.map((value, index) => `${x(index + start)},${y(value)}`).join(" ");
  const highlighted = attribution ? new Set(data.segments
    .map((span, index) => ({ span, index, magnitude: Math.abs(attribution.segment_scores[index] ?? 0) }))
    .filter(({ span }) => span.wave !== "Other")
    .sort((a, b) => b.magnitude - a.magnitude)
    .slice(0, 5).map(({ index }) => index)) : null;
  const labelLaneEnds: number[] = [];
  const visibleSegments = data.segments.flatMap((span, index) => {
    if (span.end <= start || span.start >= end || (highlighted ? !highlighted.has(index) : span.wave === "Other")) {
      return [];
    }
    const segmentLeft = x(Math.max(start, span.start));
    const segmentRight = x(Math.min(end - 1, span.end - 1));
    const center = (segmentLeft + segmentRight) / 2;
    const halfLabelWidth = span.wave.length * 4;
    const labelX = Math.min(right - halfLabelWidth, Math.max(left + halfLabelWidth, center));
    const labelLeft = labelX - halfLabelWidth;
    const lane = labelLaneEnds.findIndex((laneEnd) => laneEnd + 3 <= labelLeft);
    const placedLane = lane === -1 ? labelLaneEnds.length : lane;
    labelLaneEnds[placedLane] = labelX + halfLabelWidth;
    const labelY = attribution ? 21 - placedLane * 11 : 34 + placedLane * 12;
    return [{ ...span, index, segmentLeft, segmentRight, center, labelX, labelY }];
  });
  const peaks = data.r_peaks.filter((index) => index >= start && index < end);
  const highestWaveLabel = 21 - Math.max(0, labelLaneEnds.length - 1) * 11;
  const rrLabelY = attribution ? highestWaveLabel - 13 : 17;
  const viewTop = attribution && visibleSegments.length
    ? Math.min(trimTop ? 12 : 0, (full || peaks.length < 2 ? highestWaveLabel : rrLabelY) - 12)
    : trimTop ? 12 : 0;
  const scale = Math.max(1e-9, ...(attribution?.segment_scores ?? []).map(Math.abs));
  const color = (value: number) => unsigned ? UNSIGNED : value >= 0 ? POSITIVE : NEGATIVE;

  return (
    <svg viewBox={`0 ${viewTop} ${TRACE_WIDTH} ${118 - viewTop}`} preserveAspectRatio="none" className="block min-h-0 w-full flex-1" role="img" aria-label="Lead II ECG with waveform intervals">
      <line x1={left} x2={right} y1="99" y2="99" stroke="#e2e8f0" />
      {attribution && (
        <g aria-label="Voltage in millivolts" className="fill-slate-500 text-[10px]" pointerEvents="none">
          <text x={left - 6} y="24" textAnchor="end">mV</text>
          <line x1={left} x2={left} y1="26" y2="99" stroke="#94a3b8" />
          {[domainMax, (domainMax + domainMin) / 2, domainMin].map((tick) => (
            <g key={tick}>
              <line x1={left - 4} x2={right} y1={y(tick)} y2={y(tick)} stroke="#e2e8f0" />
              <text x={left - 6} y={y(tick)} textAnchor="end" dominantBaseline="middle">
                {Number(tick.toPrecision(3))}
              </text>
            </g>
          ))}
        </g>
      )}
      {visibleSegments.map(({ start: segmentStart, wave, segmentLeft, segmentRight, index }) => {
        const value = attribution?.segment_scores[index] ?? 0;
        return (
          <rect key={segmentStart} x={segmentLeft} y="25" width={Math.max(1, segmentRight - segmentLeft)} height="73"
            fill={attribution ? color(value) : "#64748b"} opacity={attribution ? 0.06 + Math.abs(value) / scale * 0.24 : 0.10}
            data-wave-interval={attribution ? wave : undefined}>
            <title>{wave}{attribution ? ` · ${unsigned ? value.toFixed(2) : signed(value)}` : ""}</title>
          </rect>
        );
      })}
      {!full && peaks.slice(1).map((peak, i) => (
        <text key={peak} x={(x(peaks[i]) + x(peak)) / 2} y={rrLabelY} textAnchor="middle" className="fill-slate-600 text-[10px]">
          RR {Math.round((peak - peaks[i]) * 1000 / data.sampling_rate)} ms
        </text>
      ))}
      <polyline points={points} fill="none" stroke="#0f172a" strokeWidth="1.25" vectorEffect="non-scaling-stroke" pointerEvents="none" />
      {visibleSegments.map(({ start: segmentStart, wave, segmentLeft, segmentRight, center, index, labelX, labelY }) => {
        if (!attribution && (full || segmentRight - segmentLeft <= 12)) return null;
        const ink = attribution ? color(attribution.segment_scores[index] ?? 0) : "#475569";
        return (
          <g key={segmentStart} pointerEvents="none">
            {attribution && (labelY < 21 || labelX !== center) && (
              <line x1={center} x2={labelX} y1="25" y2={labelY + 2}
                stroke={ink} opacity="0.65" vectorEffect="non-scaling-stroke" />
            )}
            <text x={labelX} y={labelY} textAnchor="middle" fill={ink} stroke="white" strokeWidth="2"
              paintOrder="stroke" strokeLinejoin="round" className="text-[10px] font-semibold"
              data-wave-label={attribution ? wave : undefined}>{wave}</text>
          </g>
        );
      })}
      {[start, Math.round((start + end - 1) / 2), end - 1].map((index) => (
        <text key={index} x={x(index)} y="113" textAnchor="middle" className="fill-slate-600 text-[10px]">
          {(index / data.sampling_rate).toFixed(2)} s
        </text>
      ))}
    </svg>
  );
}

function ECGWaveBars({ attribution, method, compact = false }: {
  attribution: ECGWaveAttribution;
  method: string;
  compact?: boolean;
}) {
  const unsigned = method === "VarGrad";
  const extent = Math.max(1e-9, ...Object.values(attribution.groups).map(Math.abs));
  const methodNote = unsigned ? "Gradient variance" : method === "Gradient" || method === "SmoothGrad"
    ? "Signed sensitivity to higher ECG voltage"
    : method === "GradientXInput" ? "Signed gradient × input" : "Signed contribution relative to the smoothed ECG";
  return (
    <div className={`flex min-h-0 flex-col ${compact ? "gap-0.5" : "ecg-overview-wave-bars flex-1 justify-evenly gap-1"}`}>
      <div className="ecg-wave-directions flex shrink-0 flex-wrap justify-between gap-x-2 text-sm font-semibold text-slate-700" title={methodNote}>
        {unsigned ? <span>Gradient variance</span> : (
          <>
            <span><span aria-hidden="true" className="text-lg leading-none">←</span> {method === "IntegratedGradients" ? "Toward Normal" : "Negative"}</span>
            <span>{method === "IntegratedGradients" ? "Toward Abnormal" : "Positive"} <span aria-hidden="true" className="text-lg leading-none">→</span></span>
          </>
        )}
      </div>
      {WAVES.map((wave) => {
        const value = attribution.groups[wave] ?? 0;
        const width = Math.abs(value) / extent * (unsigned ? 100 : 48);
        return (
          <div key={wave} className={`grid shrink-0 grid-cols-[3rem_minmax(0,1fr)_3.5rem] items-center ${compact ? "gap-x-1 px-0 text-[0.625rem] leading-3" : "gap-2 px-1 text-left text-xs"}`}>
            <span>{wave}</span>
            <span className={`relative ${compact ? "h-2" : "h-4"}`}>
              {!unsigned && <span className="absolute inset-y-0 left-1/2 w-px bg-slate-300" />}
              <span
                className={`absolute inset-y-0.5 rounded-sm ${unsigned ? "bg-amber-800" : value >= 0 ? "bg-red-600" : "bg-blue-600"}`}
                style={{
                  width: `${width}%`,
                  left: `${unsigned ? 0 : value >= 0 ? 50 : 50 - width}%`,
                }}
              />
            </span>
            <span className="truncate text-right tabular-nums" title={String(value)}>
              {Math.abs(value) >= 100 ? value.toExponential(1) : unsigned ? value.toPrecision(2) : signed(value)}
            </span>
          </div>
        );
      })}
    </div>
  );
}

export function ECGAttributionCard({ data, attribution, method }: {
  data: HeartRateInfo;
  attribution: ECGWaveAttribution;
  method: string;
}) {
  return (
    <div className="flex h-full min-h-0 flex-col gap-2 px-3 pb-2 pt-0.5">
      <div className="flex min-h-[4rem] min-w-0 flex-1">
        <InteractiveECGTrace data={data} attribution={attribution} unsigned={method === "VarGrad"} />
      </div>
      <ECGWaveBars attribution={attribution} method={method} compact />
    </div>
  );
}

const ECG_CLASSES = ["Normal", "Abnormal"] as const;
export default function HeartRateOutput({ data, modelName, topResult }: { data: HeartRateInfo; modelName: string; topResult?: ExplainerResult }) {
  const duration = data.signal.length / data.sampling_rate;
  const isUnivariate = modelName === UNIVARIATE_ECG_MODEL;

  return (
    <section aria-label="ECG classification" className="flex h-full min-h-0 flex-col rounded-xl border-2 border-[#6519AC] bg-white px-4 py-3 shadow-[0_3px_14px_rgba(101,25,172,0.10)]">
      <div className="ecg-overview-model">
        <ModelHeader
          task="timeseries"
          modelName={modelName}
          displayName="MOMENT"
          explainer={topResult && (
            <span className="truncate text-base font-semibold text-gray-800" title={topResult.display_name}>{topResult.display_name}</span>
          )}
        />
      </div>
      <div className="grid min-h-0 flex-1 gap-2 lg:grid-cols-[minmax(0,3fr)_minmax(0,2fr)_minmax(9rem,1fr)]">
        <div className="flex min-h-[10rem] min-w-0 flex-col gap-1 lg:min-h-0">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h3 className={SECTION_LABEL}>Input</h3>
              <p className="text-xs text-slate-600">
                {duration} s · {isUnivariate ? "1 lead" : "12 leads"} · {data.signal.length.toLocaleString("en-US")} samples{!isUnivariate && " per lead"} · {data.sampling_rate} Hz
              </p>
            </div>
          </div>
          <div className="ecg-overview-trace relative flex h-[var(--ecg-top-wave-height,var(--ecg-wave-height))] shrink-0 rounded-lg bg-gray-50 ring-1 ring-inset ring-gray-200">
            <InteractiveECGTrace data={data} attribution={topResult?.wave_attribution ?? undefined} unsigned={topResult?.explainer_name === "VarGrad"} />
            {topResult && <span className="pointer-events-none absolute left-2 top-2 z-10 flex h-7 w-7 items-center justify-center rounded-full bg-blue-600 text-xs font-bold text-white shadow">#{topResult.rank ?? 1}</span>}
          </div>
        </div>

        <section aria-label="Top explainer" className="flex min-h-[10rem] min-w-0 flex-col gap-1 border-t border-gray-200 pt-2 lg:min-h-0 lg:border-l lg:border-t-0 lg:pl-3 lg:pt-0">
          <h3 className={SECTION_LABEL}>Best Explainer</h3>
          {topResult?.wave_attribution ? (
            <ECGWaveBars attribution={topResult.wave_attribution} method={topResult.explainer_name} />
          ) : (
            <p className="text-xs text-slate-500">Waiting for explanation results…</p>
          )}
        </section>

        <div className="grid min-h-[13rem] min-w-0 grid-rows-[minmax(0,9fr)_minmax(0,11fr)] gap-2 border-t border-gray-200 pt-2 lg:min-h-0 lg:border-l lg:border-t-0 lg:pl-3 lg:pt-0">
          <section aria-label="Output" className="flex min-h-0 flex-col">
            <div className="flex flex-wrap items-baseline justify-between gap-x-2">
              <h3 className={SECTION_LABEL}>Output</h3>
            </div>
            <div className="mt-1 min-h-0 flex-1">
              <PredictionDistribution
                predictions={ECG_CLASSES.map((class_name) => ({ class_name, probability: data.probabilities[class_name] * 100 }))}
                classOrder={ECG_CLASSES}
                fill
              />
            </div>
          </section>

          <section aria-label="Evaluation Metrics" className="flex min-h-0 flex-col border-t border-gray-100 pt-1">
            <h3 className={SECTION_LABEL}>Evaluation Metrics</h3>
            <dl className="mt-1 grid min-h-0 flex-1 grid-cols-2 grid-rows-2 gap-1.5">
              {ECG_XAI_METRICS.map(({ key, label }) => {
                const score = topResult?.xai_metrics?.[key]?.score;
                return (
                  <div key={key} className="flex min-h-0 min-w-0 flex-col justify-center rounded bg-slate-50 px-1 [container-type:size]">
                    <dt className="flex items-center gap-1 break-words text-[clamp(0.75rem,min(30cqh,15cqw),1rem)] font-semibold leading-tight text-slate-600"><span className="truncate">{label}</span><MetricHint task="timeseries" metricKey={key} mode="ecg" /></dt>
                    <dd className="text-[clamp(0.875rem,min(45cqh,22cqw),1.375rem)] font-semibold leading-none tabular-nums">{score == null ? "n/a" : score.toFixed(3)}</dd>
                  </div>
                );
              })}
            </dl>
          </section>
        </div>
      </div>
    </section>
  );
}
