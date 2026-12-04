"""XAI metrics over individual ECG lead/time samples."""

import math

import torch
from scipy.stats import spearmanr


METRIC_NAMES = ("robustness", "faithfulness", "compactness", "correctness")


def normalize_metric(raw, lower, upper):
    if raw is None or not math.isfinite(raw):
        return None
    return min(1.0, max(0.0, (raw - lower) / (upper - lower)))


def compactness(attribution):
    magnitude = attribution.abs().double()
    count = magnitude.numel()
    mass = magnitude.sum()
    if count < 2 or mass == 0:
        return None, None
    distribution = magnitude[magnitude > 0] / mass
    entropy = float(-(distribution * distribution.log()).sum())
    return entropy, 1.0 - normalize_metric(entropy, 0.0, math.log(count))


def sensitivity(attribution, perturbed_attributions):
    baseline_norm = torch.linalg.vector_norm(attribution.double())
    if baseline_norm == 0:
        return None, None
    differences = perturbed_attributions.detach().double() - attribution.detach().double()
    value = float((torch.linalg.vector_norm(differences, dim=1) / baseline_norm).amax())
    return (value, 1.0 / (1.0 + value)) if math.isfinite(value) else (None, None)


def correctness(attribution_sums, score_drops):
    if attribution_sums.numel() < 2 or attribution_sums.min() == attribution_sums.max() or score_drops.min() == score_drops.max():
        return None, None
    value = float(spearmanr(attribution_sums.cpu().numpy(), score_drops.cpu().numpy()).statistic)
    score = normalize_metric(value, -1.0, 1.0)
    return (value, score) if score is not None else (None, None)


class ECGXAIMetrics:
    def __init__(self, signal, reference, model, check_cancelled, *, target_class=1,
                 perturbations=8, deletion_steps=20, subsets=150):
        self.signal = signal
        self.reference = reference
        self.model = model
        self.check_cancelled = check_cancelled
        self.target_class = target_class
        self.count = signal.numel()
        self.deletion_steps = deletion_steps
        self.subsets = subsets
        self.generator = torch.Generator(device=signal.device).manual_seed(42)
        noise = torch.rand((perturbations, *signal.shape[1:]), device=signal.device,
                           dtype=signal.dtype, generator=self.generator) * 2 - 1
        per_lead_scale = signal.std(dim=-1, unbiased=False, keepdim=True) * 0.02
        self.perturbed_signals = signal + noise * per_lead_scale
        self._subset_indices = None
        self._subset_drops = None

    @torch.no_grad()
    def _masked_probabilities(self, masks):
        probabilities = []
        for batch in masks.split(32):
            self.check_cancelled()
            edited = torch.where(batch.reshape(-1, *self.signal.shape[1:]), self.reference, self.signal)
            probabilities.append(self.model(edited).softmax(dim=-1)[:, self.target_class].double())
        return torch.cat(probabilities)

    def _abpc(self, attribution):
        counts = torch.linspace(0, self.count, self.deletion_steps + 1, device=attribution.device).round().long().unique()
        ascending = attribution.argsort(stable=True)
        descending = attribution.argsort(descending=True, stable=True)
        low_first = counts[:, None] > ascending.argsort()[None, :]
        high_first = counts[:, None] > descending.argsort()[None, :]
        lerf, morf = self._masked_probabilities(torch.cat((low_first, high_first))).chunk(2)
        value = float(torch.trapz(lerf - morf, counts.double() / self.count))
        score = normalize_metric(value, -1.0, 1.0)
        return (value, score) if score is not None else (None, None)

    def _mu_fidelity(self, attribution):
        if self.count < 2:
            return None, None
        if self._subset_indices is None:
            size = min(self.count - 1, max(1, round(self.count * 0.2)))
            indices = torch.stack([
                torch.randperm(self.count, generator=self.generator, device=attribution.device)[:size]
                for _ in range(self.subsets)
            ])
            masks = torch.zeros((self.subsets + 1, self.count), dtype=torch.bool, device=attribution.device)
            masks[1:].scatter_(1, indices, True)
            probabilities = self._masked_probabilities(masks)
            self._subset_indices = indices
            self._subset_drops = probabilities[0] - probabilities[1:]
        attribution_sums = attribution[self._subset_indices].double().sum(dim=-1)
        return correctness(attribution_sums, self._subset_drops)

    def evaluate(self, attribution, explain):
        attribution = attribution.detach().reshape(-1)
        perturbed = []
        for sample in self.perturbed_signals.split(1):
            self.check_cancelled()
            perturbed.append(explain(sample))
        values = (
            sensitivity(attribution, torch.stack(perturbed)),
            self._abpc(attribution),
            compactness(attribution),
            self._mu_fidelity(attribution),
        )
        return {name: {"raw": raw, "score": score} for name, (raw, score) in zip(METRIC_NAMES, values)}
