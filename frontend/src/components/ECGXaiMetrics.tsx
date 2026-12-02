import { ECG_XAI_METRICS } from "@/lib/ecg-diagnosis";
import type { ExplainerResult } from "@/lib/types";
import MetricHint from "./MetricHint";

export default function ECGXaiMetrics({ metrics, large = false }: {
  metrics: ExplainerResult["xai_metrics"];
  large?: boolean;
}) {
  return (
    <dl aria-label="XAI evaluation metrics" className={`grid shrink-0 grid-cols-2 ${large ? "gap-1.5 [container-type:inline-size]" : "gap-1"}`}>
      {ECG_XAI_METRICS.map(({ key, label }) => {
        const value = metrics?.[key]?.score;
        return (
          <div key={key} className={large
            ? "grid min-w-0 grid-cols-[minmax(0,1fr)_auto] items-baseline gap-x-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-1"
            : "flex flex-wrap items-baseline justify-between gap-x-1 rounded bg-slate-50 px-1.5 py-0.5"}>
            <dt className={`flex items-center gap-1 leading-tight text-slate-600 ${large ? "whitespace-nowrap text-[clamp(0.625rem,3.5cqw,0.875rem)] font-medium" : "text-[0.625rem]"}`}><span>{label}</span><MetricHint task="timeseries" metricKey={key} mode="ecg" /></dt>
            <dd className={`font-semibold leading-tight tabular-nums text-slate-900 ${large ? "text-[clamp(0.75rem,4.5cqw,1rem)]" : "text-xs"}`}>{value == null ? "n/a" : value.toFixed(3)}</dd>
          </div>
        );
      })}
    </dl>
  );
}
