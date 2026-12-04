"""Explain and evaluate the fine-tuned binary MOMENT ECG classifier."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

from backend.core.ecg_xai_metrics import ECGXAIMetrics
from backend.core.ecg_explainers import _surrogate_attribution
from backend.core.heart_rate_explanation import point_attribution
from backend.core.job_manager import (
    VISUALIZATION_DIR, is_cancel_requested, settle_cancelled_job,
    update_job_predictions, update_job_heart_rate, update_job_result,
    update_result_step, rank_completed_results,
)
from backend.core.forecast_ig import smoothed_ecg
from backend.models.moment_ecg_diagnosis import CLASSES, SAMPLE_RATE

EXPLAINERS = {
    "Gradient": "Gradient",
    "GradientXInput": "Gradient × Input",
    "SmoothGrad": "SmoothGrad",
    "VarGrad": "VarGrad",
    "IntegratedGradients": "Integrated Gradients",
    "Lime": "LIME",
    "KernelShap": "KernelSHAP",
    "LRPUniformEpsilon": "LRP (Uniform Epsilon)",
}


def _smooth(values: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return values
    array = values.detach().cpu().numpy()
    filtered = gaussian_filter1d(array, sigma=sigma, axis=-1, mode="nearest")
    return torch.as_tensor(filtered, device=values.device, dtype=values.dtype)


def _attribute(method, model, signal, target, params, check_cancelled=lambda: None):
    if method == "LRPUniformEpsilon":
        from pnpxai.explainers.lrp import LRPUniformEpsilon

        explainer = LRPUniformEpsilon(model, epsilon=float(params.get("epsilon", 0.25)))
        target_tensor = torch.tensor([target], dtype=torch.long, device=signal.device)
        return explainer.attribute(signal, target_tensor).reshape_as(signal).detach()
    if method in {"Lime", "KernelShap"}:
        return _surrogate_attribution(
            method, model, signal, smoothed_ecg(signal), check_cancelled,
            target=target,
            n_samples=int(params.get("n_samples", 192)),
            group_size=int(params.get("group_size", 25)),
        ).reshape_as(signal)
    return point_attribution(
        method, model, signal, smoothed_ecg(signal), target,
        noise_seed=42,
        ig_steps=int(params.get("n_steps", 64)),
        noise_samples=int(params.get("noise_samples", 24)),
        noise_fraction=float(params.get("noise_fraction", 0.1)),
    ).reshape_as(signal)


def _search_space(trial, method):
    params = {"smooth_sigma": trial.suggest_categorical("smooth_sigma", [0.0, 0.5, 1.0, 2.0])}
    if method == "IntegratedGradients":
        params["n_steps"] = trial.suggest_categorical("n_steps", [16, 32, 64, 96])
    elif method in {"SmoothGrad", "VarGrad"}:
        params["noise_samples"] = trial.suggest_categorical("noise_samples", [8, 16, 24, 32])
        params["noise_fraction"] = trial.suggest_categorical("noise_fraction", [0.05, 0.1, 0.15, 0.2])
    elif method in {"Lime", "KernelShap"}:
        params["n_samples"] = trial.suggest_categorical("n_samples", [96, 192, 384])
        params["group_size"] = trial.suggest_categorical("group_size", [10, 25, 50])
    elif method == "LRPUniformEpsilon":
        params["epsilon"] = trial.suggest_categorical("epsilon", [1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5])
    return params


def _hpo(method, model, signal, target, evaluator, check_cancelled, n_trials=20):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))

    def objective(trial):
        check_cancelled()
        params = _search_space(trial, method)
        values = _smooth(_attribute(method, model, signal, target, params, check_cancelled), params["smooth_sigma"])
        raw, score = evaluator._abpc(values.reshape(-1))
        if raw is None or score is None or not math.isfinite(raw):
            raise ValueError("AbPC was undefined for this trial.")
        return score

    def stop_if_cancelled(_study, _trial):
        if check_cancelled(cancel_only=True):
            _study.stop()

    study.optimize(objective, n_trials=n_trials, n_jobs=1, callbacks=[stop_if_cancelled], catch=(Exception,))
    if not study.best_trials:
        raise RuntimeError(f"HPO produced no valid trials for {method}.")
    best = study.best_trial
    return {**best.params, "hpo_objective": float(best.value), "hpo_trials": len(study.trials)}


def run_moment_ecg_diagnosis_explanation(
    job_id, model, data, sample_name, explainer_names, *, use_hpo=False, hpo_trials=20,
):
    if sample_name is None:
        raise ValueError("Choose a built-in normal or abnormal Lead II ECG sample.")
    metadata_path = Path("sample_data/timeseries", sample_name).with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    signal = data["tensor"].to(next(model.parameters()).device)
    if tuple(data["col_names"]) != ("II",) or signal.shape != (1, 1, 1000) or not torch.isfinite(signal).all():
        raise ValueError("Expected a finite ten-second Lead II ECG at 100 Hz.")
    reference = smoothed_ecg(signal)
    model.eval()
    with torch.no_grad():
        pair_logits = model(torch.cat((signal, reference)))
        logits, baseline_logits = pair_logits[0], pair_logits[1]
        prediction = int(logits.argmax())
        probabilities = pair_logits.softmax(dim=-1).tolist()
        margin = float(logits[1] - logits[0])
        reference_margin = float(baseline_logits[1] - baseline_logits[0])
    target = prediction
    predicted_name = CLASSES[prediction]
    reference_value = metadata.get("reference", prediction)
    if isinstance(reference_value, int):
        reference_value = CLASSES[reference_value]
    update_job_predictions(job_id, [
        {"class_name": name, "probability": round(float(probabilities[0][i]) * 100, 2)}
        for i, name in enumerate(CLASSES)
    ])
    update_job_heart_rate(job_id, {
        "ecg_id": int(metadata.get("ecg_id", 0)),
        "reference": str(reference_value),
        "predicted": predicted_name,
        "probabilities": dict(zip(CLASSES, probabilities[0])),
        "sampling_rate": SAMPLE_RATE,
        "input_leads": ["II"],
        "signal": signal[0, 0].detach().cpu().tolist(),
        "r_peaks": metadata.get("r_peaks", []),
        "segments": metadata.get("segments", [{"wave": "Other", "start": 0, "end": 1000, "beat": -1}]),
        "view_start": int(metadata.get("view_start", 0)),
        "view_end": int(metadata.get("view_end", 1000)),
        "score": margin,
        "reference_score": reference_margin,
        "rhythm_check": [],
    })

    def check_cancelled(cancel_only=False):
        cancelled = is_cancel_requested(job_id)
        if cancelled and not cancel_only:
            raise InterruptedError("Evaluation cancelled.")
        return cancelled

    evaluator = ECGXAIMetrics(signal, reference, model, check_cancelled, target_class=target)
    job_dir = Path(VISUALIZATION_DIR, job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    stored_metrics = {}
    completed_results = []
    metric_path = job_dir / "xai_metrics.json"

    for method in explainer_names:
        if check_cancelled(cancel_only=True):
            settle_cancelled_job(job_id)
            return
        display_name = EXPLAINERS.get(method, method)
        result = {"explainer_name": method, "display_name": display_name}
        update_job_result(job_id, {**result, "status": "running"})
        try:
            params = {"smooth_sigma": 0.0, "n_steps": 64, "noise_samples": 24, "noise_fraction": 0.1,
                      "n_samples": 192, "group_size": 25, "epsilon": 0.25}
            hpo_seconds = None
            if use_hpo:
                update_result_step(job_id, method, "Optimizing hyperparameters (HPO)")
                start = time.time()
                tuned = _hpo(method, model, signal, target, evaluator, check_cancelled, hpo_trials)
                hpo_seconds = round(time.time() - start, 2)
                params.update({key: value for key, value in tuned.items() if key in params})
                result["hpo_params"] = tuned
                result["hpo_seconds"] = hpo_seconds
            update_result_step(job_id, method, "Computing attribution")

            def explain(inputs):
                return _smooth(_attribute(method, model, inputs, target, params, check_cancelled), params["smooth_sigma"]).reshape(-1)

            values = explain(signal).reshape(1, -1)
            metrics = evaluator.evaluate(values, explain)
            values_1d = values.reshape(-1)
            segments = metadata.get("segments", [])
            segment_scores = [float(values_1d[int(span["start"]):int(span["end"])].sum()) for span in segments]
            groups = {name: 0.0 for name in ("P", "PR", "QRS", "ST", "T", "TP", "Other")}
            for span, value in zip(segments, segment_scores):
                groups[span["wave"]] = groups.get(span["wave"], 0.0) + value
            result.update(
                status="completed",
                xai_metrics=metrics,
                attribution_directionality="unsigned" if method == "VarGrad" else "signed",
                wave_attribution={"groups": groups, "segment_scores": segment_scores,
                                  "residual": margin - reference_margin - float(values_1d.sum())
                                  if method == "IntegratedGradients" else None},
            )
            stored_metrics[method] = metrics
            temporary = metric_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(stored_metrics, indent=2, allow_nan=False) + "\n")
            temporary.replace(metric_path)
        except InterruptedError:
            settle_cancelled_job(job_id)
            return
        except Exception as error:
            result.update(status="failed", error_message=str(error))
        update_job_result(job_id, result)
        completed_results.append(result)

    from backend.core.job_manager import _jobs, _lock
    with _lock:
        ranking_metric = _jobs.get(job_id, {}).get("ranking_metric", "average")
    rank_completed_results(completed_results, ranking_metric)
    for result in completed_results:
        update_job_result(job_id, result)
