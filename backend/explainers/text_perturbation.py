"""Token-level perturbation explainers for text embedding inputs."""

import torch
from captum.attr import FeatureAblation, Occlusion


class _TextPerturbationExplainer:
    """Adapt Captum perturbation methods to the platform's (B, tokens, hidden) input."""

    def __init__(self, model, baseline=None):
        self.model = model
        self.baseline = baseline

    def _baseline_for(self, inputs):
        if self.baseline is None:
            return torch.zeros_like(inputs)
        baseline = self.baseline.to(device=inputs.device, dtype=inputs.dtype)
        return baseline.expand_as(inputs)

    @staticmethod
    def _token_feature_mask(inputs):
        # Treat all embedding dimensions of one token as a single feature.
        positions = torch.arange(inputs.shape[1], device=inputs.device)
        return positions.view(1, -1, 1).expand_as(inputs)


class TextFeatureAblation(_TextPerturbationExplainer):
    """Replace each token embedding with the mask-token embedding in turn."""

    def attribute(self, inputs, targets):
        return FeatureAblation(self.model).attribute(
            inputs,
            baselines=self._baseline_for(inputs),
            target=targets,
            feature_mask=self._token_feature_mask(inputs),
            perturbations_per_eval=8,
        )


class TextOcclusion(_TextPerturbationExplainer):
    """Measure local phrase effects with a sliding window of up to three tokens."""

    def attribute(self, inputs, targets):
        window_tokens = min(3, inputs.shape[1])
        return Occlusion(self.model).attribute(
            inputs,
            sliding_window_shapes=(window_tokens, inputs.shape[-1]),
            strides=(1, inputs.shape[-1]),
            baselines=self._baseline_for(inputs),
            target=targets,
            perturbations_per_eval=8,
        )
