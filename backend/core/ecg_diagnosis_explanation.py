"""Waveform attribution for the abnormal-versus-normal ECG logit margin."""

import json
from pathlib import Path
from threading import Lock

import torch

from backend.core.forecast_ig import smoothed_ecg
from backend.core.ecg_xai_metrics import ECGXAIMetrics
from backend.core.ecg_explainers import ECGExplainer, METHODS
from backend.core.job_manager import (
    VISUALIZATION_DIR, is_cancel_requested, settle_cancelled_job, update_job_heart_rate, update_job_result,
)
from backend.models.ecg_diagnosis import CLASSES, DIAGNOSIS_MODELS

WAVES = ("P", "PR", "QRS", "ST", "T", "TP")
# PnPXAI LRP/RAP run PyTorch FX tracing, which temporarily intercepts module calls
# process-wide. Keep other ECG model calls outside those traces.
_ECG_EXECUTION_LOCK = Lock()


def run_ecg_diagnosis_explanation(job_id, model, data, model_name, sample_name, explainer_names):
    with _ECG_EXECUTION_LOCK:
        if is_cancel_requested(job_id):
            settle_cancelled_job(job_id)
            return
        _explain_ecg(job_id, model, data, model_name, sample_name, explainer_names)


def _explain_ecg(job_id, model, data, model_name, sample_name, explainer_names):
    _, leads, samples = DIAGNOSIS_MODELS[model_name]
    if sample_name not in samples:
        raise ValueError("Choose a built-in ECG diagnosis sample.")
    metadata = json.loads(Path("sample_data/timeseries", sample_name).with_suffix(".json").read_text())
    signal = data["tensor"].to(next(model.parameters()).device)
    if tuple(data["col_names"]) != leads or signal.shape != (1, len(leads), 1000) or not torch.isfinite(signal).all():
        raise ValueError(f"Expected ten seconds of finite ECG at 100 Hz with leads {leads}.")
    reference = smoothed_ecg(signal)
    with torch.no_grad():
        logits, baseline = model(torch.cat((signal, reference)))
        prediction = int(logits.argmax())
        score = float(logits[1] - logits[0])
        reference_score = float(baseline[1] - baseline[0])
    regions = metadata["segments"]
    update_job_heart_rate(job_id, {
        **metadata,
        "reference": CLASSES[metadata["reference"]],
        "signal": signal[0, leads.index("II")].tolist(),
        "sampling_rate": 100,
        "input_leads": leads,
        "predicted": CLASSES[prediction],
        "probabilities": dict(zip(CLASSES, logits.softmax(dim=0).tolist())),
        "score": score,
        "reference_score": reference_score,
        "rhythm_check": [],
    })
    def check_cancelled():
        if is_cancel_requested(job_id):
            raise InterruptedError("Evaluation cancelled.")

    evaluator = ECGXAIMetrics(signal, reference, model, check_cancelled)
    stored_metrics = {}
    metrics_path = Path(VISUALIZATION_DIR, job_id, "xai_metrics.json")
    for method in explainer_names:
        if is_cancel_requested(job_id):
            settle_cancelled_job(job_id)
            return
        result = {"explainer_name": method, "display_name": METHODS.get(method, method)}
        update_job_result(job_id, {**result, "status": "running"})
        try:
            explainer = ECGExplainer(method, model, signal, check_cancelled)

            def explain(inputs):
                return explainer.attribute(inputs, smoothed_ecg(inputs))

            values = explain(signal).reshape(len(leads), -1)
            signed = values.sum(dim=0)
            segments = [float(signed[span["start"]:span["end"]].sum()) for span in regions]
            groups = dict.fromkeys((*WAVES, "Other"), 0.0)
            for span, value in zip(regions, segments):
                groups[span["wave"]] += value
            metrics = evaluator.evaluate(values, explain)
            check_cancelled()
            stored_metrics[method] = metrics
            temporary = metrics_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(stored_metrics, indent=2, allow_nan=False) + "\n")
            temporary.replace(metrics_path)
            result.update(status="completed", xai_metrics=metrics, wave_attribution={
                "groups": groups,
                "segment_scores": segments,
                "residual": score - reference_score - sum(segments) if method == "IntegratedGradients" else None,
            })
        except Exception as error:
            result.update(status="failed", error_message=str(error))
        if is_cancel_requested(job_id):
            settle_cancelled_job(job_id)
            return
        update_job_result(job_id, result)
