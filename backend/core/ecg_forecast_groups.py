"""Sum raw forecast attribution over individual, delineated ECG intervals."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SAMPLES = ("PTB-XL_univariate.csv", "PTB-XL_multivariate.csv")


@lru_cache(maxsize=1)
def _regions():
    path = Path("sample_data/timeseries/PTB-XL_forecast_regions.json")
    return json.loads(path.read_text())


def summarize_forecast_intervals(attribution, sample_name, shape):
    if sample_name not in SAMPLES:
        return None
    record = _regions()
    if shape[-1] != record["context_length"]:
        return None
    if hasattr(attribution, "detach"):
        attribution = attribution.detach().cpu().numpy()
    values = np.asarray(attribution, dtype=np.float64)
    if values.shape not in ((1, *shape), shape) or not np.isfinite(values).all():
        return None
    values = values.reshape(shape)
    intervals = [
        {
            "wave": wave, "occurrence": occurrence, "start": start, "end": end,
            "score": float(values[:, start:end].sum()),
        }
        for wave, spans in record["groups"].items()
        for occurrence, (start, end) in enumerate(sorted(spans), start=1)
    ]
    return sorted(intervals, key=lambda interval: (-interval["score"], interval["start"]))


class ECGForecastMetrics:
    """Metrics on individual ECG intervals, for one selected forecast point."""

    def __init__(self, model, inputs, intervals, sample_name):
        import torch

        self.inputs = inputs.detach()
        self.sample_name = sample_name
        self.starts = tuple(interval["start"] for interval in intervals)
        masks = torch.zeros((len(intervals), 1, inputs.shape[-1]), device=inputs.device, dtype=torch.bool)
        for row, interval in zip(masks, intervals):
            row[..., interval["start"]:interval["end"]] = True
        from backend.core.forecast_ig import smoothed_ecg
        baseline = smoothed_ecg(self.inputs)
        with torch.no_grad():
            masked = torch.where(masks, baseline, self.inputs)
            original = model(self.inputs).reshape(-1)[0]
            changed = model(masked).reshape(-1)
            self.effects = (changed - original).abs().to(torch.float64).cpu().numpy()

        generator = torch.Generator().manual_seed(42)
        noise = torch.randn((4, *self.inputs.shape[1:]), generator=generator, dtype=self.inputs.dtype)
        noise = noise.to(inputs.device)
        self.noisy_inputs = self.inputs + noise * (0.02 * self.inputs.std(dim=-1, keepdim=True, unbiased=False))

    def _scores(self, intervals):
        scores = {interval["start"]: interval["score"] for interval in intervals}
        return np.asarray([scores[start] for start in self.starts], dtype=np.float64)

    @staticmethod
    def _normalize(values):
        mass = np.abs(values).sum()
        return values / mass if mass else np.zeros_like(values)

    def fidelity(self, intervals):
        """Fraction of interval pairs ordered correctly, with half credit for ties."""
        strengths = np.abs(self._scores(intervals))
        first, second = np.triu_indices(len(strengths), k=1)
        if not len(first):
            return None
        attribution = np.sign(strengths[first] - strengths[second])
        effect = np.sign(self.effects[first] - self.effects[second])
        # Map reversed, tied and agreeing pairs to 0, 0.5 and 1 respectively.
        return float(((1 + attribution * effect) / 2).mean())

    def robustness(self, intervals, explainer, target, check_cancelled):
        original = self._normalize(self._scores(intervals))
        if not np.any(original):
            return None
        distances = []
        for point in self.noisy_inputs.split(1):
            check_cancelled()
            point = point.detach().requires_grad_(True)
            try:
                attribution = explainer.attribute(point, target)
            except TypeError:
                attribution = explainer.attribute(inputs=point, targets=target)
            updated = summarize_forecast_intervals(attribution, self.sample_name, tuple(point.shape[1:]))
            if updated is None:
                return None
            normalized = self._normalize(self._scores(updated))
            distances.append(np.abs(original - normalized).sum() / 2 if np.any(normalized) else 1)
        return float(np.clip(1 - np.mean(distances), 0, 1))

    @staticmethod
    def compactness(intervals):
        values = np.abs([row["score"] for row in intervals])
        if len(values) < 2 or not values.sum():
            return None
        distribution = values / values.sum()
        nonzero = distribution[distribution > 0]
        entropy = -(nonzero * np.log(nonzero)).sum()
        return float(np.clip(1 - entropy / np.log(len(values)), 0, 1))
