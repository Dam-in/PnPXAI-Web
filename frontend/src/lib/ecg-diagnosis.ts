import type { ExplainerResult } from "./types";

export const MULTIVARIATE_ECG_MODEL = "ecg-diagnosis";
export const CNN_UNIVARIATE_ECG_MODEL = "ecg-diagnosis-lead-ii";
export const UNIVARIATE_ECG_MODEL = "moment-ecg-diagnosis";

export function isEcgDiagnosisModel(model?: string | null) {
  return model === UNIVARIATE_ECG_MODEL;
}

export const ECG_XAI_METRICS = [
  { key: "robustness", weightKey: "ecg-robustness", label: "Robustness", method: "Max-Sensitivity" },
  { key: "faithfulness", weightKey: "ecg-faithfulness", label: "Faithfulness", method: "AbPC" },
  { key: "compactness", weightKey: "ecg-compactness", label: "Compactness", method: "Complexity (Shannon entropy)" },
  { key: "correctness", weightKey: "ecg-correctness", label: "Correctness", method: "MuFidelity" },
] as const;

export const ECG_RANKING_METRICS = ECG_XAI_METRICS.map(({ weightKey, label }) => ({
  key: weightKey,
  label,
}));

export function rankEcgResults(results: ExplainerResult[], weights: Record<string, number>) {
  const selected = ECG_XAI_METRICS
    .map(({ key, weightKey }) => ({ key, weight: weights[weightKey] ?? 1 }))
    .filter(({ weight }) => weight > 0);
  const totalWeight = selected.reduce((sum, { weight }) => sum + weight, 0);
  const scored = results.map((result) => {
    const scores = selected.map(({ key, weight }) => ({ score: result.xai_metrics?.[key]?.score, weight }));
    const average = result.status === "completed" && scores.some(({ score }) => score != null)
      ? scores.reduce((sum, { score, weight }) => sum + (score ?? 0) * weight, 0) / totalWeight
      : -Infinity;
    return { result, average };
  });
  return scored
    .sort((first, second) => first.average === second.average ? 0 : second.average - first.average)
    .map(({ result, average }, index) => ({ ...result, rank: Number.isFinite(average) ? index + 1 : null }));
}
