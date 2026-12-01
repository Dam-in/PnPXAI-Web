import { ECG_RANKING_METRICS } from "./ecg-diagnosis";
import { ExplainerResult, TaskType } from "./types";

/** One row per PnPXAI metric the backend actually computes.
 *
 * Each metric is shown on its own, under the XAI property it measures — MuFidelity and
 * AbPC are different properties (fidelity of a masked forward pass vs. correctness of the
 * ranked attribution), so averaging them into a single "Faithfulness" number hid one of
 * the two. `tasks` mirrors the per-task metric list in backend/core/pipeline.py: text
 * skips MuFidelity (it masks a 2D pixel grid), and time-series skips both
 * classification metrics and uses its own waveform-group faithfulness.
 */
export interface MetricDef {
  key: string;
  label: string;
  field: "mu_fidelity" | "forecast_fidelity" | "abpc" | "sensitivity" | "complexity";
  tasks: TaskType[];
}

export const METRIC_DEFS: MetricDef[] = [
  { key: "faithfulness", label: "Faithfulness", field: "mu_fidelity", tasks: ["image"] },
  { key: "faithfulness", label: "Faithfulness", field: "forecast_fidelity", tasks: ["timeseries"] },
  { key: "correctness",  label: "Correctness",  field: "abpc",        tasks: ["image", "text"] },
  { key: "sensitivity",  label: "Robustness",   field: "sensitivity", tasks: ["image", "text", "timeseries"] },
  { key: "complexity",   label: "Compactness",  field: "complexity",  tasks: ["image", "text", "timeseries"] },
];

export const DEFAULT_METRIC_WEIGHTS: Record<string, number> =
  Object.fromEntries([...METRIC_DEFS, ...ECG_RANKING_METRICS].map(({ key }) => [key, 1]));

export function metricsForTask(task: TaskType | ""): MetricDef[] {
  return METRIC_DEFS.filter((m) => task !== "" && m.tasks.includes(task));
}

/** True when the backend could not produce this metric for this explainer.
 *
 * It happens per (explainer, metric) pair. A missing value is counted as 0 for
 * ranking but stays distinguishable in the UI from a measured zero.
 */
export function isMetricMissing(r: ExplainerResult, def: MetricDef): boolean {
  return r[def.field] == null;
}

/** Metric values for ranking/display, with anything the backend could not compute as 0. */
export function getMetricValues(r: ExplainerResult, task: TaskType | ""): Record<string, number> {
  return Object.fromEntries(metricsForTask(task).map((m) => [m.key, r[m.field] ?? 0]));
}
