"""MOMENT forecaster with the Lead II heads trained on PTB-XL."""

from threading import Lock

import torch
from torch import nn

# MOMENT's RevIN stores per-call normalization statistics on the module.
_forecast_lock = Lock()


class ForecastRevIN(nn.Module):
    """MOMENT's normalization with gradients through mean and variance."""

    def __init__(self, original):
        super().__init__()
        self.eps = original.eps
        self.affine = original.affine
        if self.affine:
            self.affine_weight = original.affine_weight
            self.affine_bias = original.affine_bias

    def forward(self, x, mode="norm", mask=None):
        if mode == "denorm":
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps ** 2)
            return x * self.stdev + self.mean

        valid = mask[:, None].bool() & ~torch.isnan(x)
        count = valid.sum(dim=-1, keepdim=True).clamp_min(1)
        self.mean = torch.where(valid, x, 0).sum(dim=-1, keepdim=True) / count
        centered = torch.where(valid, x - self.mean, 0)
        variance = centered.square().sum(dim=-1, keepdim=True) / count
        # A constant input has zero variance and needs a finite derivative.
        std = torch.where(variance > 0, torch.where(variance > 0, variance, 1).sqrt(), 0)
        self.stdev = std + self.eps
        normalized = (x - self.mean) / self.stdev
        if self.affine:
            normalized = normalized * self.affine_weight + self.affine_bias
        return normalized

    def clear_statistics(self):
        self.mean = self.stdev = None


class MomentECGWrapper(nn.Module):
    def __init__(self, ckpt_path):
        super().__init__()
        from huggingface_hub import snapshot_download
        from momentfm import MOMENTPipeline

        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing MOMENT ECG head: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.SEQ_LEN = checkpoint["context_length"]
        self.PRED_LEN = checkpoint["forecast_horizon"]
        self.sampling_rate_hz = checkpoint["sampling_rate_hz"]
        self.input_leads = tuple(checkpoint["input_leads"])
        self.target_lead = checkpoint["target_lead"]

        weights = {
            "repo_id": checkpoint["model_id"],
            "revision": checkpoint["model_revision"],
            "allow_patterns": ["config.json", "model.safetensors", "pytorch_model.bin"],
        }
        from huggingface_hub.errors import LocalEntryNotFoundError
        try:
            snapshot = snapshot_download(**weights, local_files_only=True)
        except LocalEntryNotFoundError:
            snapshot = snapshot_download(**weights)
        self.moment = MOMENTPipeline.from_pretrained(
            snapshot,
            model_kwargs={"task_name": "forecasting", "forecast_horizon": self.PRED_LEN},
        )
        self.moment.init()
        if self.moment.seq_len != self.SEQ_LEN:
            raise ValueError("MOMENT head and backbone have different context lengths.")
        self.moment.head.load_state_dict(checkpoint["forecast_head"])
        self.moment.normalizer = ForecastRevIN(self.moment.normalizer)
        self.fusion = None
        if checkpoint["lead_fusion"] is not None:
            self.fusion = nn.Linear(len(self.input_leads), 1)
            self.fusion.load_state_dict(checkpoint["lead_fusion"])
        self.requires_grad_(False)

    def _predict(self, x):
        if x.shape[1] != len(self.input_leads):
            raise ValueError(f"MOMENT expects these ECG leads: {', '.join(self.input_leads)}")
        x = x[..., -self.SEQ_LEN:]
        observed = x.shape[-1]
        mask = torch.ones((x.shape[0], self.SEQ_LEN), device=x.device, dtype=torch.long)
        if observed < self.SEQ_LEN:
            padding = self.SEQ_LEN - observed
            x = nn.functional.pad(x, (padding, 0))
            mask[:, :padding] = 0
        # Bound encoder memory for Captum integrations and batched backtests.
        batch_size = max(1, 96 // len(self.input_leads))
        forecasts = []
        for values, valid in zip(x.split(batch_size), mask.split(batch_size)):
            with _forecast_lock:
                try:
                    prediction = self.moment(x_enc=values, input_mask=valid).forecast
                finally:
                    self.moment.normalizer.clear_statistics()
            forecasts.append(prediction.transpose(1, 2))
        output = torch.cat(forecasts, dim=0)
        return self.fusion(output) if self.fusion is not None else output

    def forward(self, x):
        return self._predict(x)[:, 0, :]

    @torch.no_grad()
    def forecast_windows(self, contexts, timestamps_list=None):
        return self._predict(contexts)

    @torch.no_grad()
    def forecast_horizon(self, context):
        if context.ndim == 2:
            context = context.unsqueeze(0)
        return self._predict(context)[0]


class MomentForecastTarget(nn.Module):
    """Expose a single forecast point without mutating the shared model."""

    def __init__(self, model, step):
        super().__init__()
        self.model = model
        self.step = step

    def forward(self, x):
        return self.model._predict(x)[:, self.step, :]
