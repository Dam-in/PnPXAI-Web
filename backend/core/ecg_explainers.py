"""ECG explainer adapters for the abnormal-minus-normal logit margin."""

from copy import deepcopy
from threading import Lock

import torch
from torch import nn
from torch.nn import functional as F

from backend.core.heart_rate_explanation import METHODS as GRADIENT_METHODS, point_attribution


METHODS = {
    **GRADIENT_METHODS,
    "GradCam": "Grad-CAM",
    "GuidedGradCam": "Guided Grad-CAM",
    "LRPUniformEpsilon": "LRP (Uniform Epsilon)",
    "LRPEpsilonPlus": "LRP (Epsilon+)",
    "LRPEpsilonGammaBox": "LRP (Epsilon-Gamma-Box)",
    "LRPEpsilonAlpha2Beta1": "LRP (Alpha2-Beta1)",
    "RAP": "RAP",
    "Lime": "LIME",
    "KernelShap": "KernelSHAP",
}


# PyTorch FX temporarily patches module dispatch during symbolic tracing.
_RELEVANCE_TRACE_LOCK = Lock()


def class_margin(model, signal):
    logits = model(signal)
    return logits[:, 1] - logits[:, 0]


class RelevanceMargin(nn.Module):
    """Equivalent member forward using pooling and a signed linear prediction head."""

    def __init__(self, member, ensemble_temperature, feature_length):
        super().__init__()
        self.features = deepcopy(member.features)
        # An empty branch traces to the same tensor, unlike nn.Identity, which
        # has no rule in PnPXAI RAP's operator registry.
        for block in self.features:
            if isinstance(getattr(block, "skip", None), nn.Identity):
                block.skip = nn.Sequential()
        self.mean_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.MaxPool1d(feature_length)
        self.flatten = nn.Flatten()
        original = member.classifier[-1]
        self.margin_head = nn.Linear(original.in_features, 1).to(original.weight)
        with torch.no_grad():
            scale = member.temperature * ensemble_temperature
            self.margin_head.weight.copy_((original.weight[1] - original.weight[0]) / scale)
            self.margin_head.bias.copy_((original.bias[1] - original.bias[0]) / scale)

    def forward(self, inputs):
        features = self.features(inputs)
        mean = self.flatten(self.mean_pool(features))
        maximum = self.flatten(self.max_pool(features))
        return self.margin_head(torch.cat((mean, maximum), dim=1))


class GuidedGELU(torch.autograd.Function):
    """Use the original GELU forward and gate negative signals in the backward pass."""

    @staticmethod
    def forward(ctx, inputs):
        ctx.save_for_backward(inputs)
        return F.gelu(inputs)

    @staticmethod
    def backward(ctx, gradient):
        inputs, = ctx.saved_tensors
        slope = 0.5 * (1 + torch.erf(inputs / 2**0.5))
        slope = slope + inputs * torch.exp(-0.5 * inputs.square()) / (2 * torch.pi)**0.5
        return gradient.clamp_min(0) * (inputs > 0) * slope


def _guided_gelu(_module, inputs, _output):
    return GuidedGELU.apply(inputs[0])


def _cam_attribution(model, signal, guided_model=None):
    from captum.attr import LayerGradCam

    cams = []
    for member in model.members:
        cam = LayerGradCam(lambda inputs: class_margin(member, inputs), member.features[-1])
        values = cam.attribute(signal, relu_attributions=False)
        cams.append(F.interpolate(values, size=signal.shape[-1], mode="linear", align_corners=False))
    values = torch.stack(cams).mean(dim=0) / model.temperature
    if guided_model is not None:
        inputs = signal.detach().requires_grad_(True)
        margin = class_margin(guided_model, inputs).sum()
        abnormal, = torch.autograd.grad(margin, inputs, retain_graph=True)
        normal, = torch.autograd.grad(-margin, inputs)
        return values.clamp_min(0) * abnormal.clamp_min(0) + values.clamp_max(0) * normal.clamp_min(0)
    return values.expand_as(signal) / signal.shape[1]


def _surrogate_attribution(method, model, signal, reference, check_cancelled, *,
                          target=None, n_samples=192, group_size=25):
    from captum.attr import KernelShap, Lime
    from captum._utils.models.linear_model import SkLearnRidge

    # Each feature is a disjoint time interval, masked across all leads.
    groups = torch.arange(signal.shape[-1], device=signal.device).div(group_size, rounding_mode="floor")
    feature_mask = groups.reshape(1, 1, -1).expand_as(signal)
    count = int(groups[-1]) + 1
    generator = torch.Generator(device=signal.device).manual_seed(42)

    def forward(inputs):
        check_cancelled()
        logits = model(inputs)
        if target is None:
            return logits[:, 1] - logits[:, 0]
        return logits[:, target] - logits[:, 1 - target]

    if method == "Lime":
        def perturb(inputs, **kwargs):
            return torch.randint(0, 2, (1, count), device=inputs.device, generator=generator)

        explainer = Lime(forward, interpretable_model=SkLearnRidge(alpha=0.1), perturb_func=perturb)
    else:
        class SeededKernelShap(KernelShap):
            def kernel_shap_perturb_generator(self, original_inp, **kwargs):
                device = signal.device
                yield torch.ones((1, count), dtype=torch.long, device=device)
                yield torch.zeros((1, count), dtype=torch.long, device=device)
                sizes = torch.arange(1, count, dtype=torch.float32, device=device)
                weights = 1 / (sizes * (count - sizes))
                while True:
                    size = int(torch.multinomial(weights, 1, generator=generator)) + 1
                    selected = torch.randperm(count, device=device, generator=generator)[:size]
                    mask = torch.zeros((1, count), dtype=torch.long, device=device)
                    mask[:, selected] = 1
                    yield mask

        explainer = SeededKernelShap(forward)
    with torch.no_grad():
        values = explainer.attribute(
            signal, baselines=reference, feature_mask=feature_mask,
            n_samples=n_samples, perturbations_per_eval=min(32, n_samples),
        )
    # Captum repeats each coefficient on all features in its group. Distribute
    # it instead so summing point attributions recovers the group coefficient.
    sizes = groups.bincount()[groups].to(values) * signal.shape[1]
    return values / sizes


class ECGExplainer:
    def __init__(self, method, model, signal, check_cancelled):
        self.method = method
        self.model = deepcopy(model) if method in {"GradCam", "GuidedGradCam"} else model
        self.check_cancelled = check_cancelled
        self.guided_model = None
        self.relevance = []
        if method == "GuidedGradCam":
            self.guided_model = deepcopy(model)
            for layer in self.guided_model.modules():
                if isinstance(layer, nn.GELU):
                    layer.register_forward_hook(_guided_gelu)
        if method == "RAP" or method.startswith("LRP"):
            self.relevance = self._make_relevance_explainers(signal)

    def _make_relevance_explainers(self, signal):
        from pnpxai.explainers import lrp
        from pnpxai.explainers.rap.rap import RelativeAttributePropagation

        explainers = []
        for member in self.model.members:
            with torch.no_grad():
                feature_length = member.features(signal).shape[-1]
                margin = RelevanceMargin(member, self.model.temperature, feature_length).eval()
                torch.testing.assert_close(
                    margin(signal).squeeze(1), class_margin(member, signal) / self.model.temperature,
                    rtol=1e-5, atol=1e-5,
                )
            if self.method == "RAP":
                with _RELEVANCE_TRACE_LOCK:
                    rap = RelativeAttributePropagation(margin)

                def explain(signal, rap=rap):
                    rap.reset()
                    output = rap.run(signal.detach().requires_grad_(True))
                    return rap.relprop(torch.ones_like(output))
            else:
                options = {}
                if self.method == "LRPEpsilonGammaBox":
                    # ECG voltage can extend beyond the image defaults of ±3.
                    limit = max(3.0, float(signal.abs().amax()) * 1.05)
                    options.update(low=-limit, high=limit)
                lrp_explainer = getattr(lrp, self.method)(margin, **options)

                def explain(signal, lrp_explainer=lrp_explainer):
                    target = torch.zeros(1, dtype=torch.long, device=signal.device)
                    with _RELEVANCE_TRACE_LOCK:
                        return lrp_explainer.attribute(signal, target)

            explainers.append(explain)
        return explainers

    def attribute(self, signal, reference):
        method = self.method
        if method in GRADIENT_METHODS:
            values = point_attribution(method, self.model, signal, reference, target=1, noise_seed=42)
        elif method in {"GradCam", "GuidedGradCam"}:
            values = _cam_attribution(self.model, signal, self.guided_model)
        elif method in {"Lime", "KernelShap"}:
            values = _surrogate_attribution(method, self.model, signal, reference, self.check_cancelled)
        elif self.relevance:
            values = torch.stack([explain(signal).detach() for explain in self.relevance]).mean(dim=0)
        else:
            raise ValueError(f"Unsupported ECG explainer: {method}")
        if values.numel() != signal.numel() or not torch.isfinite(values).all():
            raise ValueError(f"{method} returned invalid ECG attributions.")
        return values.detach().flatten()
