"""Explain a MOMENT heart-rate class score with disjoint ECG waveform groups."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from backend.models.moment_heart_rate import CLASSES, RECORD_LENGTH, SAMPLE_RATE, SAMPLES
from backend.core.job_manager import (
    is_cancel_requested, settle_cancelled_job, update_job_heart_rate, update_job_result,
)

METHODS = {
    "Gradient": "Gradient",
    "GradientXInput": "Gradient × Input",
    "SmoothGrad": "SmoothGrad",
    "VarGrad": "VarGrad",
    "IntegratedGradients": "Integrated Gradients",
}
WAVES = ("P", "QRS", "T", "Other")


def sample_metadata(sample_name):
    if sample_name not in SAMPLES:
        raise ValueError("Choose a built-in PTB-XL heart-rate sample.")
    path = Path("sample_data/timeseries", sample_name).with_suffix(".json")
    return json.loads(path.read_text())


def class_score(logits, target):
    other = [i for i in range(logits.shape[1]) if i != target]
    return logits[:, target] - logits[:, other].logsumexp(dim=1)


@torch.no_grad()
def score_batch(model, signals, target):
    return torch.cat([class_score(model(batch), target) for batch in signals.split(8)])


def complete_partition(segments):
    regions = []
    previous = 0
    for span in sorted(segments, key=lambda item: item["start"]):
        start, end = span["start"], span["end"]
        if not previous <= start < end <= RECORD_LENGTH or span["wave"] not in WAVES[:-1]:
            raise ValueError("Invalid ECG waveform partition.")
        if start > previous:
            regions.append({"wave": "Other", "start": previous, "end": start, "beat": -1})
        regions.append(span)
        previous = end
    if previous < RECORD_LENGTH:
        regions.append({"wave": "Other", "start": previous, "end": RECORD_LENGTH, "beat": -1})
    return regions


def point_attribution(method, model, signal, reference, target, *, noise_seed=None,
                      ig_steps=64, noise_samples=24, noise_fraction=0.1):
    from captum.attr import InputXGradient, IntegratedGradients, NoiseTunnel, Saliency

    def forward(inputs):
        return class_score(model(inputs), target)

    if method == "Gradient":
        values = Saliency(forward).attribute(signal, abs=False)
    elif method == "GradientXInput":
        values = InputXGradient(forward).attribute(signal)
    elif method == "IntegratedGradients":
        values = IntegratedGradients(forward).attribute(
            signal, baselines=reference, n_steps=ig_steps, internal_batch_size=8,
        )
    elif method in ("SmoothGrad", "VarGrad"):
        sigma = noise_fraction * float(signal.std(unbiased=False))
        if noise_seed is None:
            values = NoiseTunnel(Saliency(forward)).attribute(
                signal, nt_type=method.lower(), nt_samples=noise_samples,
                nt_samples_batch_size=min(8, noise_samples), stdevs=sigma, abs=False,
            )
        else:
            generator = torch.Generator(device=signal.device).manual_seed(noise_seed)
            noise = torch.randn((noise_samples, *signal.shape[1:]), dtype=signal.dtype, device=signal.device, generator=generator)
            saliency = Saliency(forward)
            gradients = torch.cat([saliency.attribute(batch, abs=False)
                                   for batch in (signal + noise * sigma).split(8)])
            values = gradients.mean(dim=0) if method == "SmoothGrad" else gradients.var(dim=0, unbiased=False)
    else:
        raise ValueError("Unsupported heart-rate explainer.")
    if not torch.isfinite(values).all():
        raise ValueError("Explainer returned non-finite attribution.")
    return values.reshape(-1)


def region_occlusion_mask(regions, attribution):
    # Every method gets the same 100-point budget. Rank segments by mean magnitude
    # so a long segment has to be informative per point to be selected first.
    order = sorted(
        regions,
        key=lambda span: float(attribution[span["start"]:span["end"]].abs().mean()),
        reverse=True,
    )
    remaining = 100
    mask = torch.zeros_like(attribution, dtype=torch.bool)
    for span in order:
        start = span["start"]
        count = min(span["end"] - start, remaining)
        mask[start:start + count] = True
        remaining -= count
        if remaining == 0:
            break
    return mask


def occlusion_check(model, signal, reference, mask, target, score):
    # Circular shifts preserve the length and spacing of all masked runs.
    rng = np.random.default_rng(42)
    shifts = rng.choice(RECORD_LENGTH - 1, size=16, replace=False) + 1
    masks = torch.stack([mask, *(torch.roll(mask, int(shift)) for shift in shifts)])
    variants = torch.where(masks[:, None, :], reference, signal)
    drops = score - score_batch(model, variants, target)
    return float(drops[0]), float(drops[1:].mean())


def rhythm_check(model, signal, metadata):
    # Keep one complete P–QRS–T template fixed while changing only the gap.
    samples = signal[0, 0].detach().cpu().numpy()
    beats = {}
    for span in metadata["segments"]:
        beats.setdefault(span["beat"], {})[span["wave"]] = span
    view_center = (metadata["view_start"] + metadata["view_end"]) / 2
    complete = [
        (beat["P"]["start"], beat["T"]["end"])
        for beat in beats.values()
        if {"P", "QRS", "T"} <= beat.keys()
        and beat["P"]["start"] < beat["QRS"]["start"] < beat["T"]["start"]
    ]
    rates = (50, 75, 110)
    shortest = round(SAMPLE_RATE * 60 / max(rates))
    complete = [(start, end) for start, end in complete if end - start < shortest - 3]
    if not complete:
        return []
    start, end = min(complete, key=lambda span: abs(sum(span) / 2 - view_center))
    template = samples[start:end]
    variants = []
    for rate in rates:
        period = round(SAMPLE_RATE * 60 / rate)
        gap = np.linspace(template[-1], template[0], period - len(template) + 2)[1:-1]
        cycle = np.concatenate((template, gap))
        variants.append(np.tile(cycle, math.ceil(RECORD_LENGTH / period))[:RECORD_LENGTH])
    with torch.no_grad():
        logits = model(torch.as_tensor(np.stack(variants), device=signal.device, dtype=signal.dtype).unsqueeze(1))
        probabilities = logits.softmax(dim=1).tolist()
    return [{"bpm": rate, "probabilities": p} for rate, p in zip(rates, probabilities)]


def run_heart_rate_explanation(job_id, model, data, sample_name, explainer_names):
    metadata = sample_metadata(sample_name)
    device = next(model.parameters()).device
    signal = data["tensor"].to(device)
    if data["col_names"] != ["II"] or not torch.isfinite(signal).all():
        raise ValueError("Expected finite Lead II values in the ECG sample.")
    with torch.no_grad():
        logits = model(signal)
        target = int(logits.argmax(dim=1)[0])
        probabilities = logits.softmax(dim=1)[0].tolist()
    # Use the same 250 ms moving average as the reference for both methods.
    padded = torch.nn.functional.pad(signal, (12, 12), mode="replicate")
    reference = torch.nn.functional.avg_pool1d(padded, kernel_size=25, stride=1)
    regions = complete_partition(metadata["segments"])
    score, reference_score = score_batch(model, torch.cat((signal, reference)), target).tolist()
    update_job_heart_rate(job_id, {
        **metadata,
        "segments": regions,
        "signal": signal[0, 0].tolist(),
        "sampling_rate": SAMPLE_RATE,
        "predicted": CLASSES[target],
        "probabilities": dict(zip(CLASSES, probabilities)),
        "score": score,
        "reference_score": reference_score,
        "rhythm_check": rhythm_check(model, signal, metadata),
    })

    for method in explainer_names:
        if is_cancel_requested(job_id):
            settle_cancelled_job(job_id)
            return
        result = {"explainer_name": method, "display_name": METHODS.get(method, method)}
        update_job_result(job_id, {**result, "status": "running"})
        try:
            attribution = point_attribution(method, model, signal, reference, target)
            segment_scores = [
                float(attribution[span["start"]:span["end"]].sum()) for span in regions
            ]
            groups = dict.fromkeys(WAVES, 0.0)
            for span, value in zip(regions, segment_scores):
                groups[span["wave"]] += value
            mask = region_occlusion_mask(regions, attribution)
            drop, random_drop = occlusion_check(model, signal, reference, mask, target, score)
            result["wave_attribution"] = {
                "groups": groups,
                "segment_scores": segment_scores,
                "residual": score - reference_score - sum(segment_scores) if method == "IntegratedGradients" else None,
                "mask_samples": int(mask.sum()),
                "occlusion_drop": drop,
                "random_drop": random_drop,
                "occlusion_gain": drop - random_drop,
            }
            result["status"] = "completed"
        except Exception as error:
            result.update(status="failed", error_message=str(error))
        if is_cancel_requested(job_id):
            settle_cancelled_job(job_id)
            return
        update_job_result(job_id, result)
