"use client";

import { useEffect, useRef, useState } from "react";
import type { ECGForecastInterval, ForecastInfo } from "@/lib/types";

const WAVE_TYPES = ["P", "PR", "QRS", "ST", "T", "TP"];

const color = (score: number, unsigned: boolean) => unsigned ? "#64748b" : score >= 0 ? "#2563eb" : "#dc2626";
const format = (score: number, unsigned: boolean) => `${score >= 0 && !unsigned ? "+" : ""}${score.toPrecision(2)}`;

interface ForecastWaveProps {
  intervals: ECGForecastInterval[];
  unsigned: boolean;
  forecast?: ForecastInfo | null;
}

export default function ForecastWaveRanks(props: ForecastWaveProps) {
  const [expanded, setExpanded] = useState(false);
  const dialogRef = useRef<HTMLDialogElement>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (expanded && dialog && !dialog.open) dialog.showModal();
  }, [expanded]);

  return (
    <>
      <ForecastWavePlot {...props} onExpand={() => setExpanded(true)} />
      {expanded && (
        <dialog ref={dialogRef} aria-label="Expanded ECG attribution graph"
          className="m-auto w-[min(94vw,1280px)] max-w-none overflow-hidden rounded-xl border border-slate-200 bg-white p-0 shadow-xl backdrop:bg-slate-900/65"
          onClose={() => setExpanded(false)}
          onClick={(event) => { if (event.target === event.currentTarget) dialogRef.current?.close(); }}>
          <div className="flex h-[min(76dvh,680px)] min-h-0 flex-col">
            <header className="flex shrink-0 items-center justify-between gap-4 border-b border-slate-200 px-4 py-2">
              <h2 className="text-sm font-semibold text-slate-800">ECG attribution</h2>
              <button type="button" autoFocus onClick={() => dialogRef.current?.close()}
                className="rounded border border-slate-300 px-2 py-1 text-sm text-slate-700 hover:bg-slate-100">
                Close
              </button>
            </header>
            <div className="min-h-0 flex-1 overflow-y-auto">
              <ForecastWavePlot {...props} />
            </div>
          </div>
        </dialog>
      )}
    </>
  );
}

function ForecastWavePlot({ intervals, unsigned, forecast, onExpand }: ForecastWaveProps & {
  onExpand?: () => void;
}) {
  const chartRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 360, height: 144 });
  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    const resize = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) setSize({ width, height });
    });
    resize.observe(chart);
    return () => resize.disconnect();
  }, [Boolean(forecast?.context.length)]);
  const totals = new Map<string, number>();
  for (const { wave, score } of intervals) {
    totals.set(wave, (totals.get(wave) ?? 0) + score);
  }
  const waveTotals = WAVE_TYPES.map((wave) => ({ wave, total: totals.get(wave) ?? 0 }));
  const maxTotal = Math.max(...waveTotals.map(({ total }) => Math.abs(total))) || 1;

  const shown = [...intervals]
    .sort((a, b) => Math.abs(b.score) - Math.abs(a.score) || a.start - b.start)
    .slice(0, 5);
  const extent = Math.max(...shown.map(({ score }) => Math.abs(score)), Number.EPSILON);
  const signal = forecast?.context.map((row) => row[0]) ?? [];
  const windowLength = forecast?.window_len ?? forecast?.predicted.length ?? 0;
  const windowStart = (forecast?.explained_window_index ?? 0) * windowLength;
  const step = forecast?.explained_step ?? 0;
  const forecastValue = forecast?.predicted[windowStart + step]?.[0];
  const hasTarget = forecastValue !== undefined;
  const actualValue = forecast?.actual?.[windowStart + step]?.[0];
  const forecastLabel = forecast?.horizon_labels?.[windowStart + step] ?? `+${step + 1}`;
  const left = 54;
  const right = Math.max(left + 1, size.width - 18);
  const bottom = size.height - 5;
  const lastVisibleIndex = hasTarget ? signal.length + step : signal.length - 1;
  const x = (index: number) => left + index / Math.max(lastVisibleIndex, 1) * (right - left);
  const boundary = x(signal.length - 0.5);
  const laneEnds: number[] = [];
  const marks = [...shown].sort((a, b) => a.start - b.start).map((interval) => {
    const width = Math.max(1, x(Math.min(interval.end, signal.length - 0.5)) - x(interval.start));
    const center = x(interval.start) + width / 2;
    const label = interval.wave;
    const halfLabel = label.length * 4;
    const labelRight = hasTarget ? boundary - 2 : size.width - 1;
    const labelX = Math.max(left + halfLabel, Math.min(labelRight - halfLabel, center));
    const available = laneEnds.findIndex((end) => end + 4 <= labelX - halfLabel);
    const lane = available === -1 ? laneEnds.length : available;
    laneEnds[lane] = labelX + halfLabel;
    return { ...interval, width, center, label, labelX, labelY: 13 + lane * 16 };
  });
  const top = Math.max(18, 5 + laneEnds.length * 16);
  const values = forecastValue === undefined ? signal : [...signal, forecastValue];
  const signalMin = Math.min(...values);
  const signalMax = Math.max(...values);
  const min = signalMin === signalMax ? signalMin - 0.5 : signalMin;
  const max = signalMin === signalMax ? signalMax + 0.5 : signalMax;
  const height = max - min;
  const ticks = [max, (max + min) / 2, min];
  const y = (value: number) => bottom - 4 - (value - min) / height * (bottom - top - 8);
  const points = signal.map((value, index) => `${x(index)},${y(value)}`).join(" ");
  const labelAt = (index: number) => forecast?.context_labels?.[index] ?? String(index + 1);

  return (
    <div className={`flex h-full min-h-0 flex-col px-3 pb-1 pt-8 ${onExpand ? "justify-center" : ""}`}>
      {signal.length > 0 && (
        <figure className={`mb-1 flex min-h-[144px] flex-1 flex-col ${onExpand ? "max-h-40" : ""}`}>
          <div ref={chartRef} className={`relative min-h-[144px] flex-1 ${onExpand ? "cursor-zoom-in" : ""}`}
            onDoubleClick={onExpand}>
            <svg viewBox={`0 0 ${size.width} ${size.height}`} className="absolute inset-0 block h-full w-full" role="group" aria-label="Input ECG and waveform attribution regions"
              tabIndex={onExpand ? 0 : undefined}
              aria-description={onExpand ? "Double-click or press Enter to expand" : undefined}
              onKeyDown={onExpand ? (event) => {
                if (event.key === "Enter") onExpand();
              } : undefined}>
              <g aria-label="Voltage in millivolts" className="fill-slate-500 text-xs" pointerEvents="none">
                <text x={left - 7} y={top - 7} textAnchor="end">mV</text>
                <line x1={left} x2={left} y1={top} y2={bottom} stroke="#94a3b8" />
                {ticks.map((tick) => (
                  <g key={tick}>
                    <line x1={left - 4} x2={right} y1={y(tick)} y2={y(tick)} stroke="#e2e8f0" />
                    <text x={left - 7} y={y(tick)} textAnchor="end" dominantBaseline="middle">
                      {Number(tick.toPrecision(3))}
                    </text>
                  </g>
                ))}
              </g>
              {marks.map(({ start, end, score, width, center, label, labelX, labelY }) => {
                const ink = color(score, unsigned);
                const opacity = 0.10 + 0.44 * (Math.abs(score) / extent);
                return (
                  <g key={start}>
                    <title>{label} · {labelAt(start)}–{labelAt(end - 1)} · Attribution sum {format(score, unsigned)}</title>
                    <rect x={x(start)} y={top} height={bottom - top} width={width}
                      fill={ink} fillOpacity={opacity} />
                    <line x1={labelX} y1={labelY + 2} x2={center} y2={top}
                      stroke={ink} strokeWidth="0.7" opacity="0.7" pointerEvents="none" />
                    <text x={labelX} y={labelY} textAnchor="middle" fill={ink}
                      className="font-mono text-xs font-semibold">{label}</text>
                  </g>
                );
              })}
              <polyline points={points} fill="none" stroke="#0f172a" strokeWidth="1.2" vectorEffect="non-scaling-stroke" pointerEvents="none" />
              {forecastValue !== undefined && (
                <g role="img" aria-label="Selected forecast point">
                  <title>{`${forecastLabel} · Predicted ${forecastValue.toFixed(3)} mV${actualValue === undefined ? "" : ` · Actual ${actualValue.toFixed(3)} mV`}`}</title>
                  <text x={x(signal.length + step)} y={Math.max(10, y(forecastValue) - 9)} textAnchor="middle"
                    className="fill-blue-600 text-[10px] font-semibold">Output</text>
                  <circle cx={x(signal.length + step)} cy={y(forecastValue)} r="4.5" fill="#2563eb"
                    stroke="white" strokeWidth="1" />
                </g>
              )}
            </svg>
          </div>
        </figure>
      )}
      {intervals.length > 0 && (
        <section aria-label="Total attribution by waveform type" className="shrink-0 border-t border-slate-200 px-1 pt-1">
          {unsigned && (
            <h3 className="mb-1 text-xs font-semibold text-slate-700">Attribution magnitude by waveform</h3>
          )}
          <ul>
            {waveTotals.map(({ wave, total }) => {
              const width = Math.abs(total) / maxTotal * (unsigned ? 100 : 50);
              return (
                <li key={wave} className="grid grid-cols-[2rem_minmax(0,1fr)_5rem] items-center gap-x-1 text-[0.625rem] leading-3 text-slate-600">
                  <span>{wave}</span>
                  <span aria-hidden="true" className="relative h-1.5 rounded-sm bg-slate-100">
                    {!unsigned && <span className="absolute inset-y-0 left-1/2 w-px bg-slate-300" />}
                    <span className="absolute inset-y-0 rounded-sm" style={{
                      width: `${width}%`,
                      left: `${unsigned ? 0 : total >= 0 ? 50 : 50 - width}%`,
                      backgroundColor: color(total, unsigned),
                    }} />
                  </span>
                  <span className="text-right tabular-nums" title={String(total)}>{total === 0 ? "0" : format(total, unsigned)}</span>
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </div>
  );
}
