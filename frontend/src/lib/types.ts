export type TaskType = "image" | "text" | "timeseries";

export interface TaskInfo {
  name: TaskType;
  display_name: string;
  description: string;
}

export interface ModelInfo {
  name: string;
  display_name: string;
  architecture: string;
  description: string;
  task: string;
}

export interface ExplainerInfo {
  name: string;
  display_name: string;
  estimated_compute_time_seconds: number;
  compatible: boolean;
  incompatibility_reason: string | null;
}

export interface TokenAttribution {
  token: string;
  score: number;
}

export interface ECGWaveAttribution {
  groups: Record<string, number>;
  segment_scores: number[];
  residual: number | null;
}

export interface HeartRateInfo {
  ecg_id: number;
  bpm: number | null;
  reference: string;
  predicted: string;
  probabilities: Record<string, number>;
  sampling_rate: number;
  input_leads?: string[] | null;
  signal: number[];
  r_peaks: number[];
  segments: { wave: string; start: number; end: number; beat: number }[];
  view_start: number;
  view_end: number;
  score: number;
  reference_score: number;
  rhythm_check: { bpm: number; probabilities: number[] }[];
}

export interface ECGForecastInterval {
  wave: string;
  occurrence: number;
  start: number;
  end: number;
  score: number;
}

export interface ExplainerResult {
  explainer_name: string;
  display_name: string;
  status: "completed" | "running" | "pending" | "not_supported" | "failed";
  rank: number | null;
  visualization_url: string | null;
  mu_fidelity: number | null;
  forecast_fidelity?: number | null;
  abpc: number | null;
  sensitivity: number | null;
  complexity: number | null;
  not_supported_reason: string | null;
  error_message: string | null;
  token_attributions: TokenAttribution[] | null;
  word_attributions?: TokenAttribution[] | null;
  normalized_word_attributions?: TokenAttribution[] | null;
  attribution_data_url?: string | null;
  current_step: string | null;
  wave_attribution?: ECGWaveAttribution | null;
  xai_metrics?: Record<string, { raw: number | null; score: number | null }> | null;
  attribution_directionality?: "signed" | "unsigned" | null;
  forecast_wave_intervals?: ECGForecastInterval[] | null;
  ig_completeness?: {
    prediction_delta: number;
    attribution_sum: number;
    absolute_error: number;
    tolerance: number;
    passed: boolean;
    steps: number;
  } | null;
  // Set when the result came from HPO-tuned hyperparameters
  hpo_params?: Record<string, string | number | boolean | null> | null;
  hpo_seconds?: number | null;
}

// A selectable sample data file. The server already filters this list to what the
// chosen model was trained on, so the client never sees the model→dataset mapping.
export interface SampleFile {
  name: string;
  path: string;
  compatible?: boolean;
  reason?: string;
  channels?: number;
  col_names?: string[];
}

export interface PredictionItem {
  class_name: string;
  probability: number;
}

// Back-test for forecasting models: `context` is the input window, `predicted` a chain
// of one or more `window_len`-sized forecasts produced from it (each re-fed the real
// context right before it), and `actual` the observed values over that same horizon
// (null when the forecast runs past the end of the uploaded data). All series are
// [timestep][channel].
export interface ForecastInfo {
  col_names: string[];
  context: number[][];
  predicted: number[][];
  actual: number[][] | null;
  context_labels: string[] | null;
  horizon_labels: string[] | null;
  attributed_channel: number;
  // Length of each chained window within `predicted`, for drawing boundary markers.
  window_len?: number | null;
  // Which chained window `context` (and thus the explainers) actually describes.
  explained_window_index?: number;
  // True only when a window was explicitly picked. The default view shows the whole
  // chain to choose from; a selection shows just the chosen window's horizon.
  window_selected?: boolean;
  explained_step?: number;
}

export interface JobStatus {
  job_id: string;
  status: "pending" | "running" | "partial" | "completed" | "failed" | "cancelled";
  task: TaskType;
  model_name: string;
  explainer_names: string[];
  ranking_metric: string;
  predictions: PredictionItem[] | null;
  forecast: ForecastInfo | null;
  heart_rate?: HeartRateInfo | null;
  original_data_url: string | null;
  results: ExplainerResult[];
  error_message: string | null;
}
