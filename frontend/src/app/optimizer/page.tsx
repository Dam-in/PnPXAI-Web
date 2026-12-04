"use client";
import { useState, useEffect, useRef } from "react";
import { TaskType, ExplainerInfo } from "@/lib/types";
import { metricsForTask } from "@/lib/metrics";
import TaskSelector from "@/components/TaskSelector";
import ModelSelector from "@/components/ModelSelector";
import DataInput from "@/components/DataInput";
import { getExplainers } from "@/lib/api";
import NavBar from "@/components/NavBar";
import { getOptimizerHandoff } from "@/lib/optimizerHandoff";

const BASE = "/api";

interface ParamDef {
  name: string;
  type: string;
  default: any;
  options?: string[];
}

const POSTPROCESSOR_POOLING_METHODS = [
  "sumpos", "sumabs", "l1norm", "maxnorm", "l2norm", "l2normsq",
  "possum", "posmaxnorm", "posl2norm", "posl2normsq", "identity",
];
const POSTPROCESSOR_NORMALIZATION_METHODS = ["minmax", "identity"];

interface OptResult {
  record_id: string;
  task: string;
  model_name: string;
  explainer_name: string;
  default_params: Record<string, any>;
  optimized_params: Record<string, any>;
  default_metrics: Record<string, number | null>;
  optimized_metrics: Record<string, number | null>;
  available_params: ParamDef[];
  predictions: { class_name: string; probability: number }[];
  visualization_url: string | null;
}

interface CustomResult {
  custom_params: Record<string, any>;
  metrics: Record<string, number | null>;
  visualization_url: string | null;
}

interface HistoryRecord {
  record_id: string;
  task: string;
  model_name: string;
  explainer_name: string;
  timestamp: number;
  optimized_metrics: Record<string, number | null>;
  optimized_params: Record<string, any>;
  available_params: ParamDef[];
  predictions: { class_name: string; probability: number }[];
  visualization_url: string | null;
}

/** One entry per metric the backend computes for the task — same taxonomy as the
 *  analysis page (lib/metrics.ts). A metric it could not compute shows as 0, flagged. */
function computeDisplayMetrics(metrics: Record<string, number | null> | undefined | null, taskType: string) {
  return metricsForTask(taskType as TaskType).map((def) => {
    const raw = metrics?.[def.field] ?? null;
    return { label: def.label, value: raw ?? 0, missing: raw == null };
  });
}

function MetricDisplay({ metrics, taskType }: { metrics: Record<string, number | null>; taskType: string }) {
  const items = computeDisplayMetrics(metrics, taskType);
  return (
    <div className={`grid h-full min-h-0 gap-1 ${items.length > 2 ? "grid-cols-2 grid-rows-2" : "grid-cols-2 grid-rows-1"}`}>
      {items.map(({ label, value, missing }) => (
        <div key={label} className="flex min-h-0 min-w-0 items-center justify-between gap-1 rounded bg-gray-50 px-2 py-0.5">
          <p className="min-w-0 truncate leading-tight text-gray-500" style={{ fontSize: "clamp(0.625rem, 18cqh, 0.875rem)" }}>{label}</p>
          <p
            className={`shrink-0 font-mono font-semibold leading-tight tabular-nums ${missing ? "text-gray-400 italic" : "text-gray-700"}`}
            style={{ fontSize: "clamp(0.6875rem, 20cqh, 1rem)" }}
            title={missing ? `${label} is not available for this explainer — counted as 0` : undefined}
          >
            {Number(value).toFixed(4)}
            {missing && <span className="ml-0.5 not-italic text-[10px] align-super">n/a</span>}
          </p>
        </div>
      ))}
    </div>
  );
}

function ZoomModal({ src, alt, onClose }: { src: string; alt: string; onClose: () => void }) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef<{ sx: number; sy: number; px: number; py: number } | null>(null);

  return (
    <div
      className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center overflow-hidden"
      onClick={() => { onClose(); }}
      onWheel={(e) => { e.preventDefault(); setZoom((z) => Math.min(8, Math.max(0.5, z - e.deltaY * 0.001))); }}
      onMouseMove={(e) => { if (!dragRef.current) return; setPan({ x: dragRef.current.px + (e.clientX - dragRef.current.sx), y: dragRef.current.py + (e.clientY - dragRef.current.sy) }); }}
      onMouseUp={() => { dragRef.current = null; }}
      onMouseLeave={() => { dragRef.current = null; }}
      style={{ cursor: dragRef.current ? "grabbing" : "grab" }}
    >
      <button
        onClick={(e) => { e.stopPropagation(); onClose(); }}
        className="absolute top-4 right-4 text-white bg-black/40 hover:bg-black/60 rounded-full w-8 h-8 flex items-center justify-center z-10"
      >
        <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
        </svg>
      </button>
      <img
        src={src}
        alt={alt}
        onClick={(e) => e.stopPropagation()}
        onMouseDown={(e) => { e.preventDefault(); dragRef.current = { sx: e.clientX, sy: e.clientY, px: pan.x, py: pan.y }; }}
        style={{
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          transformOrigin: "center",
          transition: dragRef.current ? "none" : "transform 0.1s",
          maxWidth: "90vw", maxHeight: "90vh", objectFit: "contain", userSelect: "none",
        }}
      />
    </div>
  );
}

export default function OptimizerPage() {
  const [embedded, setEmbedded] = useState(false);
  const [task, setTask] = useState<TaskType | "">("");
  const [model, setModel] = useState("");
  const [explainer, setExplainer] = useState("");
  const [explainers, setExplainers] = useState<ExplainerInfo[]>([]);
  const [inputFile, setInputFile] = useState<File | Blob | null>(null);
  const [zoomSrc, setZoomSrc] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [customLoading, setCustomLoading] = useState(false);
  const [restoredRecordId, setRestoredRecordId] = useState<string | null>(null);

  const [optResult, setOptResult] = useState<OptResult | null>(null);
  const [customResult, setCustomResult] = useState<CustomResult | null>(null);
  const [customParams, setCustomParams] = useState<Record<string, any>>({});
  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [customError, setCustomError] = useState<string | null>(null);
  const autoRunRef = useRef(false);
  const autoRunParamsRef = useRef<{ task: string; model: string; explainer: string } | null>(null);

  const editableParams: ParamDef[] = optResult ? [
    ...(optResult.available_params ?? []),
    ...Object.entries(optResult.optimized_params ?? {})
      .filter(([name]) => !(optResult.available_params ?? []).some((parameter) => parameter.name === name))
      .map(([name, value]) => ({
        name,
        type: name.endsWith(".method") ? "choice" : typeof value,
        default: value,
        ...(name.endsWith("pooling_fn.method") ? {
          options: optResult.task === "timeseries" ? ["identity"] : POSTPROCESSOR_POOLING_METHODS,
        } : {}),
        ...(name.endsWith("normalization_fn.method") ? {
          options: optResult.task === "timeseries" ? ["identity"] : POSTPROCESSOR_NORMALIZATION_METHODS,
        } : {}),
      })),
  ] : [];

  useEffect(() => {
    if (!task || !model) return;
    getExplainers(task, model).then(setExplainers).catch(console.error);
  }, [task, model]);

  useEffect(() => {
    fetch(`${BASE}/optimizer/history`).then((r) => r.json()).then(setHistory).catch(() => {});
  }, []);

  // Pre-fill from URL params (coming from ResultCard "Optimize" button)
  useEffect(() => {
    if (typeof window === "undefined") return;
    setEmbedded(new URLSearchParams(window.location.search).get("embedded") === "1");
    const params = new URLSearchParams(window.location.search);
    const t = params.get("task");
    const m = params.get("model");
    const e = params.get("explainer");
    const dataUrl = params.get("data_url");
    const vizUrl = params.get("viz_url");
    let currentParams: Record<string, any> = {};
    try {
      const parsed = JSON.parse(params.get("current_params") ?? "{}");
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) currentParams = parsed;
    } catch {}
    if (t) setTask(t as TaskType);
    if (m) setModel(m);
    if (e) setExplainer(e);

    // If we have an existing viz_url from ResultCard, display it immediately without running optimization
    if (vizUrl && t && m && e) {
      // Prefer the in-memory hand-off from the Explanation page (same-tab click-through) —
      // carries the actual file + predictions over without depending on the job still
      // being alive on the backend. Falls back to re-fetching only if it's missing
      // (page reload, link opened in a new tab, etc.).
      const handoff = getOptimizerHandoff();
      const handoffMatches = handoff && dataUrl && handoff.dataUrl === dataUrl;

      if (handoffMatches) {
        setInputFile(handoff!.file);
      }

      const mu_fidelity = params.get("mu_fidelity");
      const abpc = params.get("abpc");
      const sensitivity = params.get("sensitivity");
      const complexity = params.get("complexity");
      const existingMetrics: Record<string, number | null> = {
        mu_fidelity: mu_fidelity != null ? parseFloat(mu_fidelity) : null,
        abpc: abpc != null ? parseFloat(abpc) : null,
        sensitivity: sensitivity != null ? parseFloat(sensitivity) : null,
        complexity: complexity != null ? parseFloat(complexity) : null,
      };
      // Fetch available params from backend
      fetch(`${BASE}/optimizer/params/${e}`)
        .then((r) => r.json())
        .then((availableParams) => {
          const defaultParams = Object.fromEntries(availableParams.map((p: ParamDef) => [p.name, p.default]));
          const appliedParams = { ...defaultParams, ...currentParams };
          setOptResult({
            record_id: "",
            task: t,
            model_name: m,
            explainer_name: e,
            default_params: defaultParams,
            optimized_params: appliedParams,
            default_metrics: existingMetrics,
            optimized_metrics: existingMetrics,
            available_params: availableParams,
            predictions: [],
            visualization_url: vizUrl,
          });
          setCustomParams(appliedParams);
        })
        .catch(() => {
          setOptResult({
            record_id: "",
            task: t,
            model_name: m,
            explainer_name: e,
            default_params: {},
            optimized_params: currentParams,
            default_metrics: existingMetrics,
            optimized_metrics: existingMetrics,
            available_params: [],
            predictions: [],
            visualization_url: vizUrl,
          });
        });
      // No hand-off available (page reload, link opened in a new tab, ...) — fall
      // back to fetching the file from the backend so custom optimization still works.
      if (!handoffMatches) {
        fetch(dataUrl ?? vizUrl)
          .then((r) => r.blob())
          .then((blob) => setInputFile(blob))
          .catch((err) => {
            console.error(err);
            setError("원본 데이터를 불러오지 못했습니다. 백엔드 서버가 켜져 있는지 확인 후 새로고침해 주세요.");
          });
      }
      return;
    }

    // No existing result — auto-run optimization
    if (dataUrl && t && m && e) {
      autoRunRef.current = true;
      autoRunParamsRef.current = { task: t, model: m, explainer: e };
      fetch(dataUrl)
        .then((r) => r.blob())
        .then((blob) => setInputFile(blob))
        .catch((err) => {
          console.error(err);
          autoRunRef.current = false;
          setError("원본 데이터를 불러오지 못했습니다. 백엔드 서버가 켜져 있는지 확인 후 새로고침해 주세요.");
        });
    }
  }, []);

  // Auto-run when coming from ResultCard without existing result
  useEffect(() => {
    if (!autoRunRef.current || !inputFile || !autoRunParamsRef.current) return;
    const { task: t, model: m, explainer: e } = autoRunParamsRef.current;
    if (!t || !m || !e) return;
    autoRunRef.current = false;
    autoRunParamsRef.current = null;

    setLoading(true);
    setError(null);
    const formData = new FormData();
    formData.append("file", inputFile);
    const params = new URLSearchParams({ task: t, model_name: m, explainer_name: e, metric_name: "AbPC", n_trials: "20" });
    fetch(`${BASE}/optimizer/optimize?${params}`, { method: "POST", body: formData })
      .then(async (res) => {
        if (!res.ok) {
          const text = await res.text();
          try { const err = JSON.parse(text); throw new Error(err.detail || "Optimization failed"); }
          catch { throw new Error(`Server error (${res.status}): ${text.slice(0, 300)}`); }
        }
        return res.json() as Promise<OptResult>;
      })
      .then((data) => {
        setOptResult(data);
        setCustomParams({ ...data.optimized_params });
        fetch(`${BASE}/optimizer/history`).then((r) => r.json()).then(setHistory).catch(() => {});
      })
      .catch((err) => setError(err instanceof Error ? err.message : "Failed"))
      .finally(() => setLoading(false));
  }, [inputFile]);

  const handleTaskChange = (t: TaskType | "") => {
    setTask(t);
    setModel("");
    setExplainer("");
    setOptResult(null);
    setCustomResult(null);
    setRestoredRecordId(null);
  };

  const handleOptimize = async () => {
    if (!task || !model || !explainer || !inputFile) return;
    setLoading(true);
    setError(null);
    setOptResult(null);
    setCustomResult(null);
    setRestoredRecordId(null);

    const formData = new FormData();
    formData.append("file", inputFile);
    const params = new URLSearchParams({ task, model_name: model, explainer_name: explainer, metric_name: "AbPC", n_trials: "20" });

    try {
      const res = await fetch(`${BASE}/optimizer/optimize?${params}`, { method: "POST", body: formData });
      if (!res.ok) {
        const text = await res.text();
        try { const e = JSON.parse(text); throw new Error(e.detail || "Optimization failed"); }
        catch { throw new Error(`Server error (${res.status}): ${text.slice(0, 300)}`); }
      }
      const data: OptResult = await res.json();
      setOptResult(data);
      setCustomParams({ ...data.optimized_params });
      fetch(`${BASE}/optimizer/history`).then((r) => r.json()).then(setHistory).catch(() => {});
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed");
    } finally {
      setLoading(false);
    }
  };

  const handleCustomRun = async () => {
    if (!optResult) return;
    setCustomError(null);

    // If restored from history, use the saved data on server
    if (restoredRecordId) {
      setCustomLoading(true);
      const params = new URLSearchParams({
        explainer_name: optResult.explainer_name,
        custom_params: JSON.stringify(customParams),
      });
      try {
        const res = await fetch(`${BASE}/optimizer/history/${restoredRecordId}/custom?${params}`, { method: "POST" });
        if (!res.ok) {
          const text = await res.text();
          try { const e = JSON.parse(text); throw new Error(e.detail || "Failed"); }
          catch { throw new Error(`Server error (${res.status}): ${text.slice(0, 300)}`); }
        }
        setCustomResult(await res.json());
      } catch (e) {
        setCustomError(e instanceof Error ? e.message : "Failed");
      } finally {
        setCustomLoading(false);
      }
      return;
    }

    // Normal flow with uploaded file
    if (!inputFile) {
      setCustomError("원본 데이터를 아직 불러오지 못했습니다. 페이지를 새로고침한 뒤 다시 시도해 주세요.");
      return;
    }
    setCustomLoading(true);
    const formData = new FormData();
    formData.append("file", inputFile);
    const params = new URLSearchParams({
      task: optResult.task, model_name: optResult.model_name, explainer_name: optResult.explainer_name,
      custom_params: JSON.stringify(customParams),
    });

    try {
      const res = await fetch(`${BASE}/optimizer/custom?${params}`, { method: "POST", body: formData });
      if (!res.ok) {
        const text = await res.text();
        try { const e = JSON.parse(text); throw new Error(e.detail || "Failed"); }
        catch { throw new Error(`Server error (${res.status}): ${text.slice(0, 300)}`); }
      }
      setCustomResult(await res.json());
    } catch (e) {
      setCustomError(e instanceof Error ? e.message : "Failed");
    } finally {
      setCustomLoading(false);
    }
  };

  const buildDownloadName = (params: Record<string, any>, explainerName: string) => {
    const paramStr = Object.entries(params)
      .map(([k, v]) => `${k}${v}`)
      .join("_");
    return `${explainerName}${paramStr ? "_" + paramStr : ""}.png`;
  };

  const handleRestoreHistory = async (record: HistoryRecord) => {
    setError(null);
    setCustomResult(null);
    setRestoredRecordId(record.record_id);
    setTask(record.task as TaskType);
    setModel(record.model_name);
    setExplainer(record.explainer_name);
    fetch(`${BASE}/optimizer/history/${record.record_id}/input`)
      .then((response) => response.blob())
      .then(setInputFile)
      .catch(() => setError("Could not restore the original input data."));
    setOptResult({
      record_id: record.record_id,
      task: record.task,
      model_name: record.model_name,
      explainer_name: record.explainer_name,
      default_params: record.optimized_params || {},
      optimized_params: record.optimized_params || {},
      default_metrics: record.optimized_metrics || {},
      optimized_metrics: record.optimized_metrics || {},
      available_params: record.available_params || [],
      predictions: record.predictions || [],
      visualization_url: record.visualization_url || null,
    });
    setCustomParams({ ...(record.optimized_params || {}) });
  };

  return (
    <div className="h-screen flex flex-col overflow-hidden bg-gray-50">
      {zoomSrc && <ZoomModal src={zoomSrc} alt="XAI Result" onClose={() => setZoomSrc(null)} />}
      {!embedded && <NavBar contentClassName="explanation-width px-4 min-[1100px]:px-0" />}

      <main className={`${embedded ? "w-full max-w-none px-0 py-0" : "explanation-width mx-auto px-4 py-4 min-[1100px]:px-0 min-[1100px]:py-6"} flex min-h-0 flex-1 overflow-hidden`}>
        <div className={`flex min-w-0 h-full ${embedded ? "w-full gap-0" : "gap-6"}`}>
          {/* Left Panel */}
          {!embedded && <div className="w-72 flex-shrink-0 flex flex-col gap-4 overflow-y-auto pr-1">
            <TaskSelector selected={task} onSelect={handleTaskChange} disabled={loading} />

            {task && !restoredRecordId && (
              <>
                <ModelSelector task={task} selected={model} onSelect={(m) => { setModel(m); setExplainer(""); }} disabled={loading} />

                <DataInput task={task} model={model} onDataReady={(data) => setInputFile(data)} disabled={loading} />

                {model && (
                  <div className="space-y-2">
                    <label className="block text-sm font-semibold text-gray-700">Select Explainer</label>
                    <select
                      value={explainer}
                      onChange={(e) => setExplainer(e.target.value)}
                      disabled={loading}
                      className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-sm shadow-sm focus:border-blue-500 focus:ring-1 focus:ring-blue-500"
                    >
                      <option value="">Choose an explainer...</option>
                      {explainers.filter((e) => e.compatible).map((e) => (
                        <option key={e.name} value={e.name}>{e.display_name}</option>
                      ))}
                    </select>
                  </div>
                )}

                <button
                  onClick={handleOptimize}
                  disabled={!task || !model || !explainer || !inputFile || loading}
                  className="w-full py-1.5 text-sm rounded-lg font-semibold text-white bg-blue-500 border-2 border-blue-500 hover:bg-blue-100 hover:border-blue-500 disabled:border-gray-200 disabled:text-gray-400 disabled:bg-white disabled:cursor-not-allowed transition-all flex items-center justify-center gap-1.5"
                >
                  <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2}
                      d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 117.072 0l-.548.547A3.374 3.374 0 0014 18.469V19a2 2 0 11-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z" />
                  </svg>
                  {loading ? "OPTIMIZING..." : "OPTIMIZATION"}
                </button>
              </>
            )}

            {restoredRecordId && (
              <div className="bg-green-50 border border-green-200 rounded-lg p-3 text-xs text-green-700">
                <p className="font-semibold mb-1">Restored from history</p>
                <p>{explainer} / {model}</p>
                <button
                  onClick={() => { setRestoredRecordId(null); setOptResult(null); setCustomResult(null); }}
                  className="mt-2 text-green-600 hover:text-green-800 underline"
                >
                  Start new optimization
                </button>
              </div>
            )}

            {error && (
              <div className="bg-red-50 border border-red-200 rounded-lg p-3 text-sm text-red-700">{error}</div>
            )}

            {/* History */}
            {history.length > 0 && (
              <div className="flex flex-col gap-2 min-h-0">
                <div className="flex items-center justify-between flex-shrink-0">
                  <h3 className="text-sm font-semibold text-gray-700">History</h3>
                  <button
                    onClick={async () => {
                      const toDelete = history.filter((h) => h.record_id !== restoredRecordId);
                      await Promise.all(toDelete.map((h) => fetch(`${BASE}/optimizer/history/${h.record_id}`, { method: "DELETE" })));
                      setHistory((prev) => prev.filter((h) => h.record_id === restoredRecordId));
                    }}
                    className="text-xs text-gray-400 hover:text-red-500 transition-colors"
                  >
                    Clear all
                  </button>
                </div>
                <div className="overflow-y-auto flex flex-col gap-2 pr-0.5">
                  {history.map((h, i) => (
                    <div
                      key={h.record_id || i}
                      className={`relative bg-gray-50 hover:bg-blue-50 rounded-lg p-2.5 text-xs transition-colors border ${
                        restoredRecordId === h.record_id ? "border-blue-400 bg-blue-50" : "border-transparent"
                      }`}
                    >
                      <button
                        onClick={() => handleRestoreHistory(h)}
                        className="w-full text-left"
                      >
                        <div className="font-medium text-gray-700">{h.explainer_name}</div>
                        <div className="text-gray-400">{h.task} / {h.model_name}</div>
                        <div className="text-gray-400">{new Date(h.timestamp * 1000).toLocaleString()}</div>
                        <div className="text-blue-500 mt-1">Click to resume →</div>
                      </button>
                      <button
                        onClick={async (e) => {
                          e.stopPropagation();
                          await fetch(`${BASE}/optimizer/history/${h.record_id}`, { method: "DELETE" });
                          setHistory((prev) => prev.filter((r) => r.record_id !== h.record_id));
                          if (restoredRecordId === h.record_id) {
                            setRestoredRecordId(null);
                            setOptResult(null);
                            setCustomResult(null);
                          }
                        }}
                        className="absolute top-2 right-2 text-gray-300 hover:text-red-500 transition-colors"
                        title="Delete record"
                      >
                        <svg className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                        </svg>
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>}

          {/* Right Panel */}
          <div className="flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
            {!optResult && !loading && (
              error ? (
                <div className="mx-auto my-auto max-w-xl rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">{error}</div>
              ) : (
                <div className="py-20 text-center text-gray-400">
                  <p className="text-sm">Select task, data, model, and explainer, then click &quot;Run Optimization&quot;</p>
                  <p className="mt-1 text-xs">Or click a recent session to resume</p>
                </div>
              )
            )}

            {loading && (
              <div className="flex flex-col items-center justify-center py-20 gap-6">
                <div className="relative w-20 h-20 flex items-center justify-center">
                  <div className="absolute inset-0 rounded-full border-2 border-transparent border-t-green-200 border-r-green-200 animate-spin" style={{ animationDuration: "3s" }} />
                  <div className="absolute inset-[5px] rounded-full border-2 border-transparent border-t-green-400 border-l-green-400 animate-spin" style={{ animationDuration: "1.5s", animationDirection: "reverse" }} />
                  <div className="absolute inset-[10px] rounded-full border-2 border-transparent border-t-green-600 animate-spin" style={{ animationDuration: "0.75s" }} />
                  <div className="w-2.5 h-2.5 rounded-full bg-green-500 animate-pulse" />
                </div>
                <div className="text-center">
                  <p className="text-sm font-medium text-gray-700">Running Optimization</p>
                  <p className="text-xs text-gray-400 mt-1">Searching for the best parameters...</p>
                </div>
              </div>
            )}

            {optResult && (
              <div className="grid min-h-0 min-w-0 flex-1 grid-cols-1 items-stretch gap-4 md:grid-cols-2 md:grid-rows-1">
                {/* Existing explanation */}
                <section className="flex h-full min-h-0 min-w-0 flex-col gap-3 rounded-xl border-2 border-dashed border-gray-300 bg-white p-4 shadow-sm">
                  <div>
                    <div className="flex min-w-0 items-baseline gap-2">
                      <h3 className="shrink-0 text-lg font-semibold uppercase tracking-wide text-slate-700">Current Result</h3>
                      <span className="min-w-0 truncate text-2xl font-bold text-slate-800">
                        {explainers.find((item) => item.name === (optResult.explainer_name || explainer))?.display_name ?? optResult.explainer_name ?? explainer}
                      </span>
                    </div>
                  </div>
                  {optResult.visualization_url ? (
                    <div className="group relative flex min-h-0 min-w-0 flex-1 items-center justify-center overflow-hidden rounded-lg bg-slate-50">
                      <img src={optResult.visualization_url} alt="Current explanation" className="h-full w-full cursor-zoom-in object-contain" onClick={() => setZoomSrc(optResult.visualization_url)} />
                      <a href={optResult.visualization_url} download={buildDownloadName(optResult.optimized_params, optResult.explainer_name)} className="absolute right-2 top-2 flex items-center gap-1 rounded-md bg-white/90 px-2 py-1 text-xs text-gray-600 opacity-0 shadow-sm transition-opacity group-hover:opacity-100 hover:text-gray-900">
                        <svg className="h-3 w-3" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" /></svg>
                        Download
                      </a>
                    </div>
                  ) : (
                    <div className="flex min-h-0 flex-1 items-center justify-center rounded-lg bg-slate-50 text-xs text-gray-400">No current visualization</div>
                  )}
                  <div className="grid min-h-0 flex-[0_0_25%] grid-cols-1 grid-rows-2 gap-1 overflow-hidden rounded-lg border border-slate-200 p-2">
                    <div className="flex min-h-0 flex-col overflow-hidden" style={{ containerType: "size" }}>
                      <p className="mb-1 text-sm font-semibold uppercase tracking-wide text-gray-600">CURRENT HYPERPARAMETERS</p>
                      {Object.entries(optResult.optimized_params ?? {}).length === 0 ? <p className="text-sm italic text-gray-400">Default settings</p> : (
                        <div className="flex min-h-0 flex-1 flex-col justify-evenly gap-1 overflow-hidden">
                          {Object.entries(optResult.optimized_params ?? {}).map(([key, value]) => (
                            <div key={key} className="flex min-h-0 flex-1 items-center justify-between gap-2 rounded border border-slate-200 bg-slate-50 px-2">
                              <span className="min-w-0 truncate text-gray-600" style={{ fontSize: "clamp(0.75rem, 14cqh, 1rem)" }}>{key}</span>
                              <span className="shrink-0 font-mono font-medium text-gray-800" style={{ fontSize: "clamp(0.75rem, 14cqh, 1rem)" }}>{String(value)}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                    <div className="flex min-h-0 flex-col overflow-hidden" style={{ containerType: "size" }}>
                      <p className="mb-1 shrink-0 font-semibold uppercase leading-tight tracking-wide text-gray-600" style={{ fontSize: "clamp(0.625rem, 18cqh, 0.875rem)" }}>EVALUATION METRICS</p>
                      <div className="min-h-0 flex-1"><MetricDisplay metrics={optResult.optimized_metrics} taskType={optResult.task} /></div>
                    </div>
                  </div>
                </section>

                {/* New parameters and their resulting explanation */}
                <section className="flex h-full min-h-0 min-w-0 flex-col gap-3 rounded-xl border-2 border-dashed border-[#6519AC]/50 bg-white p-4 shadow-sm">
                  <div className="flex items-center justify-between gap-3">
                    <div>
                      <h3 className="text-lg font-semibold uppercase tracking-wide text-[#6519AC]">Custom Section</h3>
                    </div>
                    <button onClick={handleCustomRun} disabled={customLoading} className="shrink-0 rounded-lg bg-[#6519AC] px-4 py-2 text-xs font-semibold text-white shadow-[0_3px_0_#4b137f] transition-all hover:bg-[#571594] active:translate-y-[2px] active:shadow-[0_1px_0_#4b137f] disabled:cursor-not-allowed disabled:bg-gray-300 disabled:shadow-none">
                      {customLoading ? "RUNNING…" : "RUN"}
                    </button>
                  </div>

                  <div className="relative flex min-h-0 min-w-0 flex-1 items-center justify-center overflow-hidden rounded-lg bg-gray-50">
                    {customLoading ? (
                      <div className="flex flex-col items-center gap-4 text-xs text-gray-400"><div className="h-12 w-12 animate-spin rounded-full border-2 border-transparent border-t-[#6519AC] border-r-purple-200" />Applying new hyperparameters…</div>
                    ) : customResult?.visualization_url ? (
                      <div className="group relative h-full w-full">
                        <img src={customResult.visualization_url} alt="Explanation with new hyperparameters" className="h-full w-full cursor-zoom-in object-contain" onClick={() => setZoomSrc(customResult.visualization_url)} />
                        <a href={customResult.visualization_url} download={buildDownloadName(customParams, optResult.explainer_name)} className="absolute right-2 top-2 flex items-center gap-1 rounded-md bg-white/90 px-2 py-1 text-xs text-gray-600 opacity-0 shadow-sm transition-opacity group-hover:opacity-100 hover:text-gray-900">
                          <svg className="h-3 w-3" fill="none" viewBox="0 0 24 24" stroke="currentColor"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" /></svg>
                          Download
                        </a>
                      </div>
                    ) : (
                      <p className="px-4 text-center text-xs text-gray-400">Run the explainer to see how the output changes</p>
                    )}
                  </div>

                  <div className="grid min-h-0 flex-[0_0_25%] grid-cols-1 grid-rows-2 gap-1 overflow-hidden rounded-lg border border-gray-200 p-2">
                    <div className="flex min-h-0 flex-col overflow-hidden" style={{ containerType: "size" }}>
                      <p className="mb-1 shrink-0 font-semibold uppercase leading-tight tracking-wide text-gray-600" style={{ fontSize: "clamp(0.75rem, 14cqh, 1rem)" }}>HYPERPARAMETERS</p>
                      {editableParams.length === 0 ? <p className="text-sm italic text-gray-400">This explainer has no tunable hyperparameters.</p> : (
                        <div className="flex min-h-0 flex-1 flex-col justify-evenly gap-1 overflow-hidden">
                          {editableParams.map((parameter) => (
                            <div key={parameter.name} className="flex min-h-0 flex-1 items-center gap-2 rounded border border-gray-200 bg-gray-50 px-2">
                              <label className="min-w-0 flex-1 truncate text-gray-600" style={{ fontSize: "clamp(0.75rem, 14cqh, 1rem)" }} title={parameter.name}>{parameter.name}</label>
                              {parameter.type === "choice" ? (
                                <select
                                  value={customParams[parameter.name] ?? parameter.default ?? ""}
                                  onChange={(event) => setCustomParams((previous) => ({ ...previous, [parameter.name]: event.target.value }))}
                                  className="w-[42%] min-w-0 shrink-0 rounded border border-gray-300 bg-white px-2 font-mono focus:border-[#6519AC] focus:ring-1 focus:ring-[#6519AC]"
                                  style={{ height: "clamp(1.5rem, 34cqh, 2.25rem)", fontSize: "clamp(0.75rem, 14cqh, 1rem)" }}
                                >
                                  {!parameter.options?.includes(String(customParams[parameter.name] ?? parameter.default)) && <option value={String(customParams[parameter.name] ?? parameter.default)}>{String(customParams[parameter.name] ?? parameter.default)}</option>}
                                  {(parameter.options ?? []).map((option) => <option key={option} value={option}>{option}</option>)}
                                </select>
                              ) : (
                                <input
                                  type={parameter.type === "int" || parameter.type === "float" ? "number" : "text"}
                                  step={parameter.type === "float" ? "0.01" : parameter.type === "int" ? "1" : undefined}
                                  value={customParams[parameter.name] ?? parameter.default ?? ""}
                                  onChange={(event) => {
                                    const value = parameter.type === "int" ? parseInt(event.target.value) : parameter.type === "float" ? parseFloat(event.target.value) : event.target.value;
                                    setCustomParams((previous) => ({ ...previous, [parameter.name]: value }));
                                  }}
                                  className="w-[38%] min-w-0 shrink-0 rounded border border-gray-300 bg-white px-2 font-mono focus:border-[#6519AC] focus:ring-1 focus:ring-[#6519AC]"
                                  style={{ height: "clamp(1.5rem, 34cqh, 2.25rem)", fontSize: "clamp(0.75rem, 14cqh, 1rem)" }}
                                />
                              )}
                            </div>
                          ))}
                          {customError && <div className="shrink-0 rounded-lg border border-red-200 bg-red-50 px-2 py-1 text-xs text-red-700">{customError}</div>}
                        </div>
                      )}
                    </div>
                    <div className="flex min-h-0 flex-col overflow-hidden" style={{ containerType: "size" }}>
                      <p className="mb-1 shrink-0 font-semibold uppercase leading-tight tracking-wide text-gray-600" style={{ fontSize: "clamp(0.625rem, 18cqh, 0.875rem)" }}>EVALUATION METRICS</p>
                      <div className="min-h-0 flex-1">{customResult ? <MetricDisplay metrics={customResult.metrics} taskType={optResult.task} /> : <p className="text-xs text-gray-400">Run to compare metrics</p>}</div>
                    </div>
                  </div>
                </section>
              </div>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}
