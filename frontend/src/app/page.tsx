"use client";
import { MULTIVARIATE_ECG_MODEL, UNIVARIATE_ECG_MODEL, rankEcgResults } from "@/lib/ecg-diagnosis";
import { useEffect, useRef, useState } from "react";
import { TaskType } from "@/lib/types";
import { DEFAULT_METRIC_WEIGHTS } from "@/lib/metrics";
import TaskSelector from "@/components/TaskSelector";
import ModelDataSelector from "@/components/ModelDataSelector";
import type { ResultCardLayout } from "@/components/ResultCard";
import PredictionInfo from "@/components/PredictionInfo";
import HeartRateOutput from "@/components/HeartRateOutput";
import ResultsPanel from "@/components/ResultsPanel";
import ControlBox from "@/components/ControlBox";
import { useExplainJob } from "@/hooks/useExplainJob";
import NavBar from "@/components/NavBar";
import Toast from "@/components/Toast";
import { setOptimizerHandoff } from "@/lib/optimizerHandoff";
import { getHpoEstimate } from "@/lib/api";
import HpoChoiceModal from "@/components/HpoChoiceModal";

function WelcomePanel() {
  return (
    <div className="flex flex-col items-center justify-center h-full min-h-[60vh] text-center px-8 -mt-[60px]">
      <img src="/pnpxai_logo.png" alt="PnPXAI Logo" className="w-[410px] mb-10 select-none" draggable={false} />
      <h2 className="text-[1.75rem] font-bold text-gray-900 mb-4">AI 모델이 어떤 근거로 예측했는지 확인해보세요</h2>
      <ol className="text-[1.05rem] text-gray-500 leading-relaxed max-w-2xl text-left list-decimal list-inside space-y-1.5 mb-4">
        <li>분석할 데이터 유형(이미지 / 텍스트 / 시계열)을 선택하세요</li>
        <li>분석에 사용할 모델을 선택하세요</li>
        <li>데이터를 선택하면, 다양한 설명 기법(XAI)이 예측 근거를 시각화해줍니다</li>
      </ol>
      <p className="text-[1.05rem] text-gray-500">왼쪽에서 시작해보세요.</p>
    </div>
  );
}

// Per-metric ranking weights live in lib/metrics.ts, so the metric set stays in one place.
const DEFAULT_WEIGHTS = DEFAULT_METRIC_WEIGHTS;
const SS_KEY = "analysis_state";


interface SavedState {
  task: TaskType | "";
  model: string;
  explainers: string[];
  architectures: string[];
  hiddenExplainers: string[];
  metricWeights: Record<string, number>;
  jobId: string | null;
}

function loadState(): SavedState | null {
  try { return JSON.parse(sessionStorage.getItem(SS_KEY) ?? "null"); } catch { return null; }
}

function persistState(s: SavedState) {
  try { sessionStorage.setItem(SS_KEY, JSON.stringify(s)); } catch {}
}

export default function Home() {
  const [task, setTask] = useState<TaskType | "">("");
  const [inputData, setInputData] = useState<File | Blob | null>(null);
  // Sample file name behind `inputData`, so the server can pick the checkpoint trained
  // on it. Null when the user uploaded their own data.
  const [dataName, setDataName] = useState<string | null>(null);
  const [model, setModel] = useState("");
  const [explainers, setExplainers] = useState<string[]>([]);
  const [architectures, setArchitectures] = useState<string[]>([]);
  const [showArchToast, setShowArchToast] = useState(false);
  const [hiddenExplainers, setHiddenExplainers] = useState<string[]>([]);
  const [metricWeights, setMetricWeights] = useState<Record<string, number>>(DEFAULT_WEIGHTS);
  // True from the moment EXPLAIN is clicked until startJob() takes over via `loading` —
  // covers the /explainers + /recommend round-trip so the button reacts immediately
  // instead of appearing dead while detection runs.
  const [starting, setStarting] = useState(false);
  const [setupError, setSetupError] = useState<string | null>(null);
  const { job, loading, error, startJob, attachToJob, reset, cancelJob } = useExplainJob();
  // Open while a user's own image waits for the default-vs-HPO choice; holds the HPO
  // time estimate (undefined while it loads, null when unknown).
  const [hpoChoice, setHpoChoice] = useState<{ estimate: number | null | undefined } | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [optimizerStageUrl, setOptimizerStageUrl] = useState<string | null>(null);

  useEffect(() => {
    const handleOptimizerStage = (event: Event) => {
      const detail = (event as CustomEvent<{ url: string }>).detail;
      if (!detail?.url) return;
      const target = new URL(detail.url, window.location.origin);
      target.searchParams.set("embedded", "1");
      setOptimizerStageUrl(`${target.pathname}${target.search}`);
    };
    window.addEventListener("pnpxai:open-optimizer", handleOptimizerStage);
    return () => window.removeEventListener("pnpxai:open-optimizer", handleOptimizerStage);
  }, []);

  // Restore state on mount (returning from Optimizer)
  const restoredRef = useRef(false);
  useEffect(() => {
    if (restoredRef.current) return;
    restoredRef.current = true;
    const saved = loadState();
    if (!saved) return;
    setTask(saved.task);
    if (saved.task === "timeseries" && ["moment", "moment-heart-rate", MULTIVARIATE_ECG_MODEL, "ecg-diagnosis-lead-ii"].includes(saved.model)) {
      setModel(UNIVARIATE_ECG_MODEL);
      return;
    }
    setModel(saved.model);
    setExplainers(saved.explainers);
    setArchitectures(saved.architectures ?? []);
    setHiddenExplainers(saved.hiddenExplainers);
    // Merge over the defaults: a session saved before a metric existed would otherwise
    // restore weights with that metric missing entirely.
    setMetricWeights({ ...DEFAULT_WEIGHTS, ...saved.metricWeights });
    if (saved.jobId) attachToJob(saved.jobId);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps


  // Job finished (completed/failed/cancelled) — drop the "Cancelling…" state.
  useEffect(() => {
    if (!loading) setCancelling(false);
  }, [loading]);

  // Persist state whenever it changes
  useEffect(() => {
    persistState({
      task, model, explainers, architectures,
      hiddenExplainers, metricWeights,
      jobId: job?.job_id ?? null,
    });
  }, [task, model, explainers, architectures, hiddenExplainers, metricWeights, job?.job_id]);

  // Keep the Optimizer hand-off in sync so clicking "Optimize" on a ResultCard
  // carries over the actual uploaded file + predictions in memory, instead of
  // the Optimizer page having to re-fetch them from the (possibly gone) job.
  useEffect(() => {
    if (!inputData || !job?.original_data_url) return;
    setOptimizerHandoff({
      dataUrl: job.original_data_url,
      file: inputData,
      predictions: job.predictions ?? null,
    });
  }, [inputData, job?.original_data_url, job?.predictions]);

  const handleWeightChange = (metric: string, value: number) =>
    setMetricWeights((prev) => ({ ...prev, [metric]: value }));

  const handleResetWeights = () => setMetricWeights(DEFAULT_WEIGHTS);

  const toggleHidden = (name: string) =>
    setHiddenExplainers((prev) =>
      prev.includes(name) ? prev.filter((n) => n !== name) : [...prev, name]
    );

  const resetAll = () => {
    setSetupError(null);
    setExplainers([]);
    setArchitectures([]);
    reset();
  };

  const handleTaskChange = (t: TaskType | "") => {
    if (t === task) return;
    setTask(t as TaskType | "");
    setModel(t === "timeseries" ? UNIVARIATE_ECG_MODEL : "");
    setInputData(null);
    setDataName(null);
    resetAll();
  };

  // Built-in text samples prefer precomputed HPO results and compute live on a cache miss.
  // Image samples request HPO with a live fallback. Custom image/text inputs offer a
  // choice; time-series uses defaults.
  const handleExplain = async () => {
    if (!task || !model || !inputData) return;
    setSetupError(null);
    if (task === "timeseries") return runExplain(Boolean(dataName && model === UNIVARIATE_ECG_MODEL));
    if (dataName) return runExplain(true);

    setHpoChoice({ estimate: undefined });
    try {
      const res = await fetch(`/api/explainers?task=${task}&model=${encodeURIComponent(model)}`);
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new Error(body?.detail || `Could not load explainers (${res.status})`);
      }
      const names = ((await res.json()) as { name: string }[]).map((e) => e.name);
      if (names.length === 0) throw new Error("No compatible explainers were found for this model.");
      const estimate = await getHpoEstimate(task, model, names);
      setHpoChoice((prev) => (prev ? { estimate } : prev));
    } catch (e) {
      setHpoChoice(null);
      setSetupError(e instanceof Error ? e.message : "Could not prepare the explanation.");
    }
  };

  const handleHpoChoice = (useHpo: boolean) => {
    setHpoChoice(null);
    runExplain(useHpo);
  };

  const runExplain = async (useHpo: boolean) => {
    if (!task || !model || !inputData) return;
    setStarting(true);
    setSetupError(null);
    resetAll();
    // Fetch available explainers and architecture info in parallel
    try {
      const params = new URLSearchParams({ task, model });
      const architectureRequest = fetch(`/api/recommend?${params}`)
        .then((res) => res.ok ? res.json() : null)
        .catch(() => null);
      const explainersRes = await fetch(`/api/explainers?${params}`);
      if (!explainersRes.ok) {
        const body = await explainersRes.json().catch(() => null);
        throw new Error(body?.detail || `Could not load explainers (${explainersRes.status})`);
      }
      const explainerList: { name: string }[] = await explainersRes.json();
      if (explainerList.length === 0) throw new Error("No compatible explainers were found for this model.");
      const allNames = explainerList.map((e) => e.name);
      setExplainers(allNames);
      startJob(task, inputData, model, allNames, "average", dataName ?? undefined, undefined, useHpo);

      const archData = await architectureRequest;
      if (archData?.detected_architectures?.length) {
        setArchitectures(archData.detected_architectures);
        setShowArchToast(true);
      }
    } catch (e) {
      setSetupError(e instanceof Error ? e.message : "Could not start the explanation.");
    } finally {
      setStarting(false);
    }
  };

  const handleCancel = () => {
    setCancelling(true);
    cancelJob();
  };

  // Re-runs the same explanation, anchored on a different chained forecast window --
  // triggered by clicking a window on the Input & Result chart. Reuses whatever
  // explainers/ranking metric the current job already ran, unlike EXPLAIN which
  // re-detects them, since the model and task haven't changed.
  // `null` means "no particular window" -- the Reset button -- which re-runs the default
  // and brings the whole chain back on the chart.
  const handleWindowExplain = (windowIndex: number | null, step?: number) => {
    const names = job?.explainer_names ?? explainers;
    if (!task || !model || !inputData || busy || names.length === 0) return;
    startJob(task, inputData, model, names, job?.ranking_metric ?? "average", dataName ?? undefined,
             windowIndex ?? undefined, false, step);
  };

  const busy = loading || starting;
  const hasTimeSeriesOutput = job?.task === "timeseries" && Boolean(job.heart_rate || job.forecast || job.predictions);
  const topEcgResult = job?.heart_rate
    ? rankEcgResults(job.results.filter((result) =>
      result.status === "completed" && result.wave_attribution && !hiddenExplainers.includes(result.explainer_name),
    ), metricWeights).find((result) => result.rank === 1)
    : undefined;
  const groupedForecast = job?.model_name === "moment" && Boolean(job.forecast);

  const renderPredictionPanel: ResultCardLayout = ({ visualization, heading, optimize, metrics }) => (job?.predictions || job?.forecast) ? (
    <PredictionInfo
      dataUrl={job.original_data_url}
      predictions={job.predictions}
      forecast={job.forecast}
      task={job.task}
      modelName={job.model_name}
      dataName={dataName}
      onWindowExplain={handleWindowExplain}
      windowExplainDisabled={busy}
      bestVisualization={visualization}
      bestHeading={heading}
      bestOptimize={optimize}
      bestMetrics={metrics}
    />
  ) : null;

  return (
    <div className="explanation-page flex h-dvh flex-col overflow-hidden">
      <NavBar contentClassName="explanation-width px-4 min-[1100px]:px-0" />
      {hpoChoice && (
        <HpoChoiceModal
          estimateSeconds={hpoChoice.estimate}
          onChoose={handleHpoChoice}
          onClose={() => setHpoChoice(null)}
        />
      )}
      <Toast
        message="Model Architecture Detection Complete"
        show={showArchToast}
        onHide={() => setShowArchToast(false)}
      />

      <main className={`explanation-width mx-auto flex min-h-0 flex-1 overflow-y-auto px-4 pt-4 lg:overflow-hidden lg:pt-6 min-[1100px]:px-0 ${groupedForecast ? "pb-2" : "pb-6"}`}>
        <div className="flex min-w-0 flex-1 flex-col items-stretch gap-4 lg:h-full lg:flex-row lg:gap-6">
          {/* Left Panel */}
          <div className="flex shrink-0 flex-col gap-2 lg:min-h-0 lg:w-[clamp(15rem,22%,22rem)] lg:overflow-y-auto">
            <TaskSelector selected={task} onSelect={handleTaskChange} disabled={busy} />
            <ModelDataSelector
              task={task}
              model={model}
              onModelSelect={(m) => setModel(m)}
              onDataReady={(data, _preview, name) => { setInputData(data); setDataName(name ?? null); }}
              disabled={busy}
            />

            <div className="shrink-0 space-y-2">
              {loading ? (
                <button
                  onClick={handleCancel}
                  disabled={cancelling}
                  className="w-full py-1.5 text-sm rounded-lg font-semibold text-red-500 bg-white border-2 border-red-500 hover:bg-red-50 disabled:border-gray-200 disabled:text-gray-400 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-1.5"
                >
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <rect x="6" y="6" width="12" height="12" strokeWidth={2} />
                  </svg>
                  {cancelling ? "Cancelling..." : "Cancel"}
                </button>
              ) : (
                <button
                  onClick={handleExplain}
                  disabled={!task || !model || !inputData || busy}
                  className="w-full py-1.5 text-sm rounded-lg font-semibold text-white bg-gradient-to-r from-[#2587E8] to-[#6519AC] border-2 border-transparent hover:from-[#1978D5] hover:to-[#571297] disabled:border-gray-200 disabled:text-gray-400 disabled:bg-none disabled:bg-gray-100 disabled:cursor-not-allowed transition-all flex items-center justify-center gap-1.5"
                >
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                  </svg>
                  EXPLAIN
                </button>
              )}
              {(!task || !model) && (
                <p className="text-xs text-gray-400 text-center">Select task, model, and data to get started</p>
              )}

              {architectures.length > 0 && (
                <div className="rounded-xl border border-gray-200 bg-gray-50 p-3">
                  <div className="flex items-center gap-1.5 mb-2">
                    <svg className="w-3.5 h-3.5 text-gray-500 flex-shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 3H5a2 2 0 00-2 2v4m6-6h10a2 2 0 012 2v4M9 3v18m0 0h10a2 2 0 002-2v-4M9 21H5a2 2 0 01-2-2v-4m0 0h18" />
                    </svg>
                    <span className="text-[0.625rem] font-bold text-gray-600 uppercase tracking-wide">Detected Architecture</span>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {architectures.map((arch) => (
                      <span key={arch} className="text-[0.6875rem] font-semibold px-2.5 py-1 rounded-lg border border-gray-200 bg-white text-gray-600 shadow-sm">
                        {arch}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </div>

            {(error || setupError) && (
              <div className="bg-red-50 border border-red-200 rounded-lg p-3 text-sm text-red-700">
                {error || setupError}
              </div>
            )}

            {(job || loading) && (job?.explainer_names ?? explainers).length > 0 && (
              <ControlBox
                explainers={job?.explainer_names ?? explainers}
                displayNames={{}}
                job={job}
                loading={loading}
                hiddenExplainers={hiddenExplainers}
                onToggleHidden={toggleHidden}
                onSetAllHidden={(hidden) => setHiddenExplainers(hidden ? [...(job?.explainer_names ?? explainers)] : [])}
                task={task as TaskType}
                modelName={model}
                metricWeights={metricWeights}
                onWeightChange={handleWeightChange}
                onResetWeights={handleResetWeights}
              />
            )}
          </div>

          {/* Right Panel */}
          <div className={`flex min-w-0 flex-1 flex-col gap-4 lg:min-h-0 ${optimizerStageUrl ? "min-h-0 overflow-hidden" : `${job?.heart_rate ? "ecg-results-layout" : hasTimeSeriesOutput ? "timeseries-results-layout" : ""} ${job || loading ? "min-h-[42rem] lg:min-h-0" : "min-h-0"} ${hasTimeSeriesOutput ? "overflow-y-auto lg:overflow-hidden" : "overflow-hidden"}`}`}>
            {optimizerStageUrl ? (
              <div className="flex min-h-0 flex-1 flex-col overflow-hidden rounded-xl bg-gray-50">
                <div className="flex shrink-0 items-center justify-between px-3 py-0.5">
                  <div className="flex shrink-0 items-center gap-1">
                    <svg className="h-5 w-5 text-gray-900" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <path d="M14.7 6.3a5 5 0 0 0-6.4 6.4L2.8 18.2a2.1 2.1 0 0 0 3 3l5.5-5.5a5 5 0 0 0 6.4-6.4l-3.1 3.1-3-3 3.1-3.1Z" />
                    </svg>
                    <span className="text-base font-semibold uppercase tracking-wide text-gray-800">Optimization</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setOptimizerStageUrl(null)}
                    className="rounded border border-gray-200 bg-white px-2.5 py-1 text-xs font-semibold text-gray-600 shadow-[0_2px_0_#e2e8f0] transition-all hover:bg-gray-50 active:translate-y-px active:shadow-none"
                  >
                    Back to Explanation
                  </button>
                </div>
                <iframe key={optimizerStageUrl} src={optimizerStageUrl} title="Optimization" className="min-h-0 w-full flex-1 border-0" />
              </div>
            ) : (
            <>
            {!job && !loading && <WelcomePanel />}

            {job?.heart_rate && (
              <div className="ecg-overview-panel w-full min-w-0">
                <HeartRateOutput key={job.job_id} data={job.heart_rate} modelName={job.model_name} topResult={topEcgResult} dataUrl={job.original_data_url} />
              </div>
            )}

            {hasTimeSeriesOutput && !job.heart_rate && (
              <div className="min-h-[300px] w-full min-w-0 overflow-hidden lg:min-h-0">
                {renderPredictionPanel({ visualization: null, heading: null, optimize: null, metrics: null })}
              </div>
            )}

            {(job || loading) && (
              <ResultsPanel
                results={job?.results ?? []}
                task={job?.task ?? task as any}
                rankingMetric={job?.ranking_metric ?? "average"}
                job={job}
                loading={busy}
                hiddenExplainers={hiddenExplainers}
                metricWeights={metricWeights}
                onWeightChange={handleWeightChange}
                onResetWeights={handleResetWeights}
                featuredPredictionPanel={job && job.task !== "timeseries" && job.predictions ? renderPredictionPanel : undefined}
                className={job?.heart_rate ? "ecg-explanations-panel" : hasTimeSeriesOutput ? "min-h-[340px] lg:min-h-0" : "flex-1 min-h-0"}
              />
            )}
            </>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
