import type { TaskType } from "./types";

export type MetricMode = "ecg" | "forecast";

export function metricDescription(task: TaskType | "", key: string, mode?: MetricMode): string {
  const metric = key.replace(/^ecg-/, "");

  if (task === "text") {
    if (metric === "sensitivity" || metric === "robustness") return "Robustness · 의미를 유지한 문장 변형에서도 예측 클래스가 유지되는 경우, 대응 토큰 attribution 순위의 Spearman 상관을 측정합니다. 점수는 (상관 + 1) / 2로 변환하며 높을수록 안정적입니다.";
    if (metric === "faithfulness" || metric === "text_faithfulness") return "Faithfulness · attribution이 큰 토큰부터 제거했을 때의 예측 확률 감소(AOPC)를 측정합니다. 5%, 10%, 20%, 50% 제거 결과를 평균하고 (원본 + 1) / 2로 변환합니다.";
    if (metric === "complexity" || metric === "compactness") return "Compactness · padding·특수 토큰을 제외한 attribution 절댓값 분포의 Shannon entropy를 계산합니다. 1 − entropy / log(N)으로 변환하므로 핵심 토큰에 집중될수록 높습니다.";
    if (metric === "correctness" || metric === "text_correctness") return "Correctness · 토큰을 하나씩 제거한 예측 확률 감소와 attribution 순위의 Kendall tau 상관을 측정합니다. (상관 + 1) / 2로 변환하며 사람의 정답 주석이 아닌 모델 출력에 대한 기여도를 평가합니다.";
  }

  if (task === "timeseries" && (mode === "ecg" || key.startsWith("ecg-"))) {
    if (metric === "robustness" || metric === "sensitivity") return "Robustness · 입력 ECG에 작은 잡음을 더했을 때 attribution이 얼마나 변하는지 Max-Sensitivity로 측정합니다. 1 / (1 + 민감도)로 변환하므로 안정적일수록 높습니다.";
    if (metric === "faithfulness") return "Faithfulness · attribution이 큰 ECG 구간부터 제거하는 MoRF와 작은 구간부터 제거하는 LeRF의 예측 확률 곡선 간 AbPC를 측정하고 (원본 + 1) / 2로 변환합니다.";
    if (metric === "compactness" || metric === "complexity") return "Compactness · ECG attribution 절댓값 분포의 Shannon entropy를 계산합니다. 1 − entropy / log(N)으로 변환하므로 소수 구간에 집중될수록 높습니다.";
    if (metric === "correctness") return "Correctness · 임의 구간 attribution 합과 해당 구간을 가렸을 때의 모델 출력 감소 사이 MuFidelity 상관을 측정합니다. (상관 + 1) / 2 점수이며 임상 정답 일치도가 아닙니다.";
  }

  if (task === "timeseries" && mode === "forecast") {
    if (metric === "faithfulness" || metric === "forecast_fidelity") return "Faithfulness · ECG 파형 구간의 attribution 크기 순위가 해당 구간을 가렸을 때 실제 예측값에 미치는 영향 순위와 얼마나 일치하는지 측정합니다. 높을수록 순위가 잘 맞습니다.";
    if (metric === "sensitivity" || metric === "robustness") return "Robustness · 작은 입력 잡음 전후의 파형 구간 attribution 분포를 비교합니다. 변동이 작을수록 점수가 높습니다.";
    if (metric === "complexity" || metric === "compactness") return "Compactness · 파형 구간 attribution 절댓값의 entropy를 정규화해 설명이 소수 구간에 집중되는 정도를 측정합니다. 높을수록 더 집중되어 있습니다.";
  }

  if (task === "timeseries") {
    if (metric === "faithfulness" || metric === "forecast_fidelity") return "Faithfulness · 예측 구간을 가렸을 때의 모델 출력 변화와 attribution이 가리킨 중요도의 일치도를 평가합니다. 높을수록 설명이 예측 동작을 잘 반영합니다.";
    if (metric === "sensitivity" || metric === "robustness") return "Robustness · 입력에 작은 변화를 줬을 때 설명이 얼마나 유지되는지 측정합니다. 이 태스크의 민감도는 낮을수록 좋게 표시됩니다.";
    if (metric === "complexity" || metric === "compactness") return "Compactness · attribution의 절댓값 분포가 소수 시점에 얼마나 집중되는지 entropy로 측정합니다. 이 태스크는 낮은 복잡도를 더 좋은 값으로 표시합니다.";
  }

  if (task === "image") {
    if (metric === "faithfulness" || metric === "mu_fidelity") return "Faithfulness · 무작위 픽셀 부분집합의 attribution 합과 이를 가렸을 때의 모델 출력 변화 간 MuFidelity 관계를 측정합니다. 높을수록 attribution이 모델 반응을 잘 설명합니다.";
    if (metric === "correctness" || metric === "abpc") return "Correctness · attribution이 높은 픽셀부터 제거하는 MoRF와 낮은 픽셀부터 제거하는 LeRF의 예측 확률 곡선 차이(AbPC)를 측정합니다. 이는 사람의 정답 주석이 아닌 모델 출력에 대한 평가입니다.";
    if (metric === "sensitivity" || metric === "robustness") return "Robustness · 작은 입력 교란 전후의 픽셀 attribution 변화(Sensitivity)를 측정합니다. 표시 점수는 원래 민감도를 반전해 변화가 작을수록 높습니다.";
    if (metric === "complexity" || metric === "compactness") return "Compactness · 픽셀 attribution 절댓값의 entropy로 설명의 집중도를 측정합니다. 표시 점수는 복잡도를 반전해 중요한 영역에 집중될수록 높습니다.";
  }

  return `${metric} · 이 태스크에서 explainer 순위에 반영되는 평가 지표입니다.`;
}
