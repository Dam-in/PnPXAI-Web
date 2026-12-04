"use client";

import { type MouseEvent, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import Link from "next/link";
import { ECGWaveAttribution, ExplainerResult, HeartRateInfo } from "@/lib/types";
import { ECG_XAI_METRICS, MULTIVARIATE_ECG_MODEL } from "@/lib/ecg-diagnosis";
import { ModelHeader, SECTION_LABEL } from "./PredictionInfo";
import MetricHint from "./MetricHint";
import { requestOptimizerStage } from "@/lib/optimizerHandoff";

const WAVES = ["P", "PR", "QRS", "ST", "T", "TP"] as const;
const POSITIVE = "#dc2626";
const NEGATIVE = "#2563eb";
const UNSIGNED = "#92400e";
const signed = (value: number) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(2)}`;

function attributionMethodDetails(method: string, predicted?: string) {
  const targetLabel = predicted === "Normal" || predicted === "Abnormal" ? predicted : "예측 클래스";
  if (method === "VarGrad") return {
    meaning: "입력에 작은 잡음을 더했을 때 기울기가 얼마나 달라지는지 나타냅니다.",
    note: "분산은 부호가 없으므로 양수·음수 방향을 해석하지 않습니다.",
  };
  if (method === "Gradient" || method === "SmoothGrad") return {
    meaning: "해당 구간의 ECG 전압 변화에 예측 클래스 점수가 얼마나 민감한지 나타냅니다.",
    positive: "해당 구간의 전압을 조금 높이면 예측 클래스 점수가 오르는 방향입니다.",
    negative: "해당 구간의 전압을 조금 높이면 예측 클래스 점수가 내리는 방향입니다.",
    note: "입력 전압에 대한 민감도이며, 현재 구간 자체가 예측을 지지한다는 뜻은 아닙니다.",
  };
  if (method === "GradientXInput") return {
    meaning: "입력값과 기울기의 곱으로, 예측 클래스 점수에 대한 1차 근사 기여도를 나타냅니다.",
    positive: "0 입력을 기준으로 한 근사에서 예측 클래스 점수를 높이는 방향입니다.",
    negative: "0 입력을 기준으로 한 근사에서 예측 클래스 점수를 낮추는 방향입니다.",
    note: "기준은 부드럽게 만든 ECG가 아니라 0 입력입니다.",
  };
  if (method === "IntegratedGradients") return {
    meaning: "부드럽게 만든 ECG 기준 입력에서 실제 ECG 입력으로 바뀔 때 점수 변화량을 구간별로 나눕니다.",
    positive: `${targetLabel} 점수를 기준 입력보다 높이는 기여입니다.`,
    negative: `${targetLabel} 점수를 기준 입력보다 낮추는 기여입니다.`,
  };
  if (method === "Lime") return {
    meaning: "ECG 구간을 가리거나 되살린 여러 입력으로 주변 모델 동작을 선형 근사합니다.",
    positive: `${targetLabel} 점수를 높이는 방향의 구간 효과입니다.`,
    negative: `${targetLabel} 점수를 낮추는 방향의 구간 효과입니다.`,
  };
  if (method === "KernelShap") return {
    meaning: "ECG 구간을 기준 입력과 바꿔가며 예측 점수에 대한 구간별 Shapley 기여도를 추정합니다.",
    positive: `${targetLabel} 점수를 높이는 방향의 기여입니다.`,
    negative: `${targetLabel} 점수를 낮추는 방향의 기여입니다.`,
  };
  return {
    meaning: `LRP가 ${targetLabel} 출력 점수를 입력 구간들에 관련성으로 배분합니다.`,
    positive: `${targetLabel} 출력 점수를 지지하는 관련성입니다.`,
    negative: `${targetLabel} 출력 점수에서 관련성을 빼는 방향입니다.`,
    note: "관련성의 부호이며 확률 변화량 자체는 아닙니다.",
  };
}

export function ECGAttributionInfo({ method, predicted }: { method: string; predicted?: string }) {
  const details = attributionMethodDetails(method, predicted);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const tooltipRef = useRef<HTMLSpanElement>(null);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<{ left: number; top: number; bottom: number } | null>(null);
  const [placement, setPlacement] = useState<"above" | "below">("above");
  const show = () => {
    const rect = buttonRef.current?.getBoundingClientRect();
    if (!rect) return;
    setPosition({
      left: Math.max(8, rect.right - 288),
      top: rect.top,
      bottom: rect.bottom,
    });
    setOpen(true);
  };
  useLayoutEffect(() => {
    if (!open || !tooltipRef.current || !buttonRef.current) return;
    const tooltipRect = tooltipRef.current.getBoundingClientRect();
    const buttonRect = buttonRef.current.getBoundingClientRect();
    const width = tooltipRect.width;
    const left = Math.max(8, Math.min(buttonRect.right - width, window.innerWidth - width - 8));
    setPosition((current) => current && Math.abs(current.left - left) < 1 ? current : {
      left, top: buttonRect.top, bottom: buttonRect.bottom,
    });
    const height = tooltipRect.height;
    setPlacement(buttonRect.top - height - 8 >= 8 ? "above" : "below");
  }, [open, method, predicted]);
  return (
    <>
    <button ref={buttonRef} type="button" className="shrink-0 cursor-help text-xs font-semibold text-slate-400"
      aria-label="기여도 부호 설명" aria-expanded={open}
      onMouseEnter={show} onMouseLeave={() => setOpen(false)} onFocus={show} onBlur={() => setOpen(false)}>
      ⓘ
    </button>
    {open && position && createPortal(
      <span ref={tooltipRef} role="tooltip" className="pointer-events-none fixed z-[9999] w-max max-w-[calc(100vw-16px)] overflow-x-auto whitespace-nowrap rounded-md bg-slate-900 px-2.5 py-2 text-left text-xs font-normal leading-relaxed text-white shadow-lg"
        style={{ left: position.left, top: placement === "above" ? position.top - 8 : position.bottom + 8, transform: placement === "above" ? "translateY(-100%)" : undefined }}>
        <span className="block">{details.meaning}</span>
        {details.positive && <span className="mt-1 block"><strong>양수 의미:</strong> {details.positive}</span>}
        {details.negative && <span className="mt-1 block"><strong>음수 의미:</strong> {details.negative}</span>}
        {details.note && <span className="mt-1 block text-slate-300">{details.note}</span>}
      </span>,
      document.body,
    )}
    </>
  );
}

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

function ECGWaveBars({ attribution, method, predicted, compact = false }: {
  attribution: ECGWaveAttribution;
  method: string;
  predicted?: string;
  compact?: boolean;
}) {
  const unsigned = method === "VarGrad";
  const extent = Math.max(1e-9, ...Object.values(attribution.groups).map(Math.abs));
  const targetLabel = predicted === "Normal" || predicted === "Abnormal" ? predicted : "predicted class";
  const targetPositive = predicted ? `Toward ${predicted}` : "Toward predicted class";
  const oppositeLabel = predicted === "Normal" ? "Abnormal" : predicted === "Abnormal" ? "Normal" : null;
  const targetNegative = oppositeLabel ? `Toward ${oppositeLabel}` : "Toward opposing class";
  const targetEffect = method === "IntegratedGradients" || method === "Lime" || method === "KernelShap";
  const positiveLabel = targetEffect ? targetPositive
    : method === "Gradient" || method === "SmoothGrad" ? "Positive sensitivity"
    : method === "GradientXInput" ? "Positive"
    : "Positive relevance";
  const negativeLabel = targetEffect ? targetNegative
    : method === "Gradient" || method === "SmoothGrad" ? "Negative sensitivity"
    : method === "GradientXInput" ? "Negative"
    : "Negative relevance";
  return (
    <div className={`flex min-h-0 flex-col ${compact ? "gap-0.5" : "ecg-overview-wave-bars flex-1 justify-evenly gap-1"}`}>
      <div className="ecg-wave-directions flex shrink-0 items-center justify-between gap-x-2 text-sm font-semibold text-slate-700">
        <div className="flex min-w-0 flex-1 flex-wrap justify-between gap-x-2">
          {unsigned ? <span>Gradient variance</span> : (
            <>
              <span><span aria-hidden="true" className="text-lg leading-none">←</span> {negativeLabel}</span>
              <span>{positiveLabel} <span aria-hidden="true" className="text-lg leading-none">→</span></span>
            </>
          )}
        </div>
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
      <ECGWaveBars attribution={attribution} method={method} predicted={data.predicted} compact />
    </div>
  );
}

const ECG_CLASSES = ["Normal", "Abnormal"] as const;
export default function HeartRateOutput({ data, modelName, topResult, dataUrl }: { data: HeartRateInfo; modelName: string; topResult?: ExplainerResult; dataUrl?: string | null }) {
  const duration = data.signal.length / data.sampling_rate;
  const isUnivariate = modelName !== MULTIVARIATE_ECG_MODEL;
  const topAttribution = topResult?.wave_attribution ?? undefined;

  return (
    <section aria-label="ECG classification" className="flex h-full min-h-0 flex-col rounded-xl border-2 border-[#6519AC] bg-white px-4 py-3 shadow-[0_3px_14px_rgba(101,25,172,0.10)]">
      <div className="ecg-overview-model">
        <ModelHeader
          task="timeseries"
          modelName={modelName}
          displayName="MOMENT"
          modelTypeLabel="ECG Classification"
          explainer={topResult && (
            <span className="flex min-w-0 items-center gap-1.5">
              <span className="truncate text-base font-semibold text-gray-800" title={topResult.display_name}>{topResult.display_name}</span>
              <ECGAttributionInfo method={topResult.explainer_name} predicted={data.predicted} />
            </span>
          )}
          optimize={topResult && dataUrl && (
            <Link
              href={(() => {
                const params = new URLSearchParams({
                  task: "timeseries",
                  model: modelName,
                  explainer: topResult.explainer_name,
                  data_url: dataUrl,
                  ...(topResult.hpo_params ? { current_params: JSON.stringify(topResult.hpo_params) } : {}),
                  ...(topResult.visualization_url ? { viz_url: topResult.visualization_url } : {}),
                  ...(topResult.mu_fidelity != null ? { mu_fidelity: String(topResult.mu_fidelity) } : {}),
                  ...(topResult.abpc != null ? { abpc: String(topResult.abpc) } : {}),
                  ...(topResult.sensitivity != null ? { sensitivity: String(topResult.sensitivity) } : {}),
                  ...(topResult.complexity != null ? { complexity: String(topResult.complexity) } : {}),
                });
                return `/optimizer?${params.toString()}`;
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
            {topResult && (
              <span className="ml-auto flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-blue-600 text-xs font-bold text-white shadow" aria-label={`Rank ${topResult.rank ?? 1}`}>
                #{topResult.rank ?? 1}
              </span>
            )}
          </div>
          <div className="ecg-overview-trace relative flex h-[var(--ecg-top-wave-height,var(--ecg-wave-height))] shrink-0 rounded-lg bg-gray-50 ring-1 ring-inset ring-gray-200">
            <InteractiveECGTrace data={data} attribution={topAttribution} unsigned={topResult?.explainer_name === "VarGrad"} />
          </div>
        </div>

        <section aria-label="Top explainer" className="flex min-h-[10rem] min-w-0 flex-col gap-1 border-t border-gray-200 pt-2 lg:min-h-0 lg:border-l lg:border-t-0 lg:pl-3 lg:pt-0">
          <h3 className={SECTION_LABEL}>Best Explainer</h3>
          {topResult?.wave_attribution ? (
            <ECGWaveBars attribution={topAttribution!} method={topResult.explainer_name} predicted={data.predicted} />
          ) : (
            <p className="text-xs text-slate-500">Waiting for explanation results…</p>
          )}
        </section>

        <div className="grid min-h-[13rem] min-w-0 grid-rows-[minmax(0,9fr)_minmax(0,11fr)] gap-2 border-t border-gray-200 pt-2 lg:min-h-0 lg:border-l lg:border-t-0 lg:pl-3 lg:pt-0">
          <section aria-label="Output" className="flex min-h-0 flex-col">
            <div className="flex flex-wrap items-baseline justify-between gap-x-2">
              <h3 className={SECTION_LABEL}>Output</h3>
            </div>
            <div className="mt-1 grid min-h-0 flex-1 grid-cols-2 gap-1.5">
              {ECG_CLASSES.map((className) => {
                const selected = data.predicted === className;
                return (
                  <div
                    key={className}
                    title={`${className}: ${(data.probabilities[className] * 100).toFixed(1)}%`}
                    className={`flex min-h-0 min-w-0 flex-col items-center justify-center overflow-hidden rounded-lg border px-2 py-1 text-center [container-type:size] ${selected ? "border-blue-200 bg-blue-50 text-blue-800" : "border-gray-200 bg-gray-50 text-gray-600"}`}
                  >
                    <span className="max-w-full truncate text-[clamp(0.625rem,min(22cqh,12cqw),0.875rem)] font-semibold leading-tight">{className}</span>
                    <span className="mt-1 text-[clamp(1rem,min(38cqh,18cqw),1.5rem)] font-bold leading-none tabular-nums">
                      {(data.probabilities[className] * 100).toFixed(1)}%
                    </span>
                  </div>
                );
              })}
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
