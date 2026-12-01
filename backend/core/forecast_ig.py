"""Integrated Gradients and its completeness check for ECG forecasting."""

import math

import torch
from captum.attr import IntegratedGradients


def smoothed_ecg(inputs):
    padded = torch.nn.functional.pad(inputs, (12, 12), mode="replicate")
    return torch.nn.functional.avg_pool1d(padded, 25, stride=1)


class ForecastIntegratedGradients:
    def __init__(self, model):
        self.model = model
        self.explainer = IntegratedGradients(model)

    def attribute(self, inputs, targets):
        return self.explainer.attribute(
            inputs, baselines=smoothed_ecg(inputs.detach()), target=targets,
            n_steps=64, internal_batch_size=8,
        )

    def checked_attribute(self, inputs, targets, check_cancelled):
        baseline = smoothed_ecg(inputs.detach())
        with torch.no_grad():
            difference = float((self.model(inputs) - self.model(baseline)).reshape(-1)[0])
        tolerance = max(1e-4, 0.01 * abs(difference))
        for steps in (64, 128):
            check_cancelled()
            attribution = self.explainer.attribute(
                inputs, baselines=baseline, target=targets, n_steps=steps, internal_batch_size=8,
            )
            total = float(attribution.detach().to(torch.float64).sum())
            error = abs(total - difference)
            if error <= tolerance:
                break
        if not (math.isfinite(difference) and math.isfinite(total)):
            raise FloatingPointError("Non-finite ECG Integrated Gradients completeness check.")
        return attribution, {
            "prediction_delta": difference,
            "attribution_sum": total,
            "absolute_error": error,
            "tolerance": tolerance,
            "passed": error <= tolerance,
            "steps": steps,
        }
