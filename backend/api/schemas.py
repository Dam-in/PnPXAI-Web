from pydantic import BaseModel
from typing import Optional


class TaskInfo(BaseModel):
    name: str
    display_name: str
    description: str


class ModelInfo(BaseModel):
    name: str
    display_name: str
    architecture: str
    description: str
    task: str


class ExplainerInfo(BaseModel):
    name: str
    display_name: str
    estimated_compute_time_seconds: float = 5.0
    compatible: bool = True
    incompatibility_reason: Optional[str] = None


class TokenAttribution(BaseModel):
    token: str
    score: float


class ECGWaveAttribution(BaseModel):
    groups: dict[str, float]
    segment_scores: list[float]
    residual: Optional[float] = None
    mask_samples: Optional[int] = None
    occlusion_drop: Optional[float] = None
    random_drop: Optional[float] = None
    occlusion_gain: Optional[float] = None


class ECGWaveSegment(BaseModel):
    wave: str
    start: int
    end: int
    beat: int


class ECGRhythmCheck(BaseModel):
    bpm: int
    probabilities: list[float]


class HeartRateInfo(BaseModel):
    ecg_id: int
    bpm: Optional[float] = None
    reference: str
    predicted: str
    probabilities: dict[str, float]
    sampling_rate: int
    input_leads: Optional[list[str]] = None
    signal: list[float]
    r_peaks: list[int]
    segments: list[ECGWaveSegment]
    view_start: int
    view_end: int
    score: float
    reference_score: float
    rhythm_check: list[ECGRhythmCheck]


class ECGForecastInterval(BaseModel):
    wave: str
    occurrence: int
    start: int
    end: int
    score: float


class IGCompleteness(BaseModel):
    prediction_delta: float
    attribution_sum: float
    absolute_error: float
    tolerance: float
    passed: bool
    steps: int


class XAIMetricValue(BaseModel):
    raw: Optional[float] = None
    score: Optional[float] = None


class ExplainerResult(BaseModel):
    explainer_name: str
    display_name: str
    status: str  # "completed", "running", "pending", "not_supported", "failed"
    rank: Optional[int] = None
    visualization_url: Optional[str] = None
    mu_fidelity: Optional[float] = None
    forecast_fidelity: Optional[float] = None
    abpc: Optional[float] = None
    sensitivity: Optional[float] = None
    complexity: Optional[float] = None
    not_supported_reason: Optional[str] = None
    error_message: Optional[str] = None
    token_attributions: Optional[list[TokenAttribution]] = None
    word_attributions: Optional[list[TokenAttribution]] = None
    normalized_word_attributions: Optional[list[TokenAttribution]] = None
    attribution_data_url: Optional[str] = None
    current_step: Optional[str] = None
    wave_attribution: Optional[ECGWaveAttribution] = None
    xai_metrics: Optional[dict[str, XAIMetricValue]] = None
    attribution_directionality: Optional[str] = None
    forecast_wave_intervals: Optional[list[ECGForecastInterval]] = None
    ig_completeness: Optional[IGCompleteness] = None
    # Set when the result was produced with HPO-tuned hyperparameters
    hpo_params: Optional[dict] = None
    hpo_seconds: Optional[float] = None


class PredictionItem(BaseModel):
    class_name: str
    probability: float


class ForecastInfo(BaseModel):
    """Populated instead of `predictions` for forecasting time-series models, whose
    output is a future trajectory rather than class probabilities.

    Holds a backtest: the last points of the uploaded series are held out, and
    `predicted` is a chain of one or more `window_len`-sized forecasts covering them,
    each fed the real context right before it. `actual` is the held-out truth, so the
    UI can draw predicted against observed — it is None only when the upload is too
    short to hold anything out, in which case the horizon runs past the end of the
    data as a single window.

    Series are (timestep, channel) so every channel can be plotted, not just the first.
    """
    col_names: list[str]
    context: list[list[float]]
    predicted: list[list[float]]
    actual: Optional[list[list[float]]] = None
    context_labels: Optional[list[str]] = None
    horizon_labels: Optional[list[str]] = None
    # Channel the explainers attributed, so the chart can flag when the viewer is
    # looking at a different one than the attributions describe.
    attributed_channel: int = 0
    # Length of each chained window within `predicted`, so the chart can mark where
    # one forecast ends and the next (re-fed with real context) begins.
    window_len: Optional[int] = None
    # Which chained window `context` (and thus the explainers) actually describes --
    # 0 by default, or whichever window a "explain this prediction" click requested.
    explained_window_index: int = 0
    # True only when a window was explicitly requested. Distinguishes "defaulted to
    # window 0" (chart shows the whole chain, so a window can be picked) from "window 0
    # was chosen" (chart shows that window alone).
    window_selected: bool = False
    explained_step: int = 0


class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "running", "partial", "completed", "failed"
    task: str
    model_name: str
    explainer_names: list[str]
    ranking_metric: str = "mu_fidelity"
    predictions: Optional[list[PredictionItem]] = None
    forecast: Optional[ForecastInfo] = None
    heart_rate: Optional[HeartRateInfo] = None
    original_data_url: Optional[str] = None
    results: list[ExplainerResult] = []
    error_message: Optional[str] = None
