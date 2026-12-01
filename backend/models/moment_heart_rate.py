"""Record-level heart-rate classification with a frozen MOMENT encoder."""

import torch
from torch import nn

MODEL_ID = "AutonLab/MOMENT-1-small"
MODEL_NAME = "moment-heart-rate"
CLASSES = ("Slow", "Normal range", "Fast")
SAMPLES = ("PTB-XL_heart_rate_correct.csv",)
CHECKPOINT = "moment_ptbxl_heart_rate.pt"
SAMPLE_RATE = 100
RECORD_LENGTH = 1000


class DifferentiableRevIN(nn.Module):
    """Preserve MOMENT normalization values and differentiate through window statistics."""

    def __init__(self, original):
        super().__init__()
        self.eps = original.eps
        self.affine = original.affine
        if self.affine:
            self.affine_weight = original.affine_weight
            self.affine_bias = original.affine_bias

    def forward(self, x, mode="norm", mask=None):
        # This classifier only uses embedding mode with full windows.
        std, mean = torch.std_mean(x, dim=-1, keepdim=True, correction=0)
        normalized = (x - mean) / (std + self.eps)
        if self.affine:
            normalized = normalized * self.affine_weight + self.affine_bias
        return normalized


class MomentHeartRate(nn.Module):
    def __init__(self, revision="main"):
        super().__init__()
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from momentfm import MOMENTPipeline

        files = ["config.json", "model.safetensors", "pytorch_model.bin"]
        try:
            snapshot = snapshot_download(MODEL_ID, revision=revision, allow_patterns=files, local_files_only=True)
        except LocalEntryNotFoundError:
            snapshot = snapshot_download(MODEL_ID, revision=revision, allow_patterns=files)
        self.revision = snapshot.rsplit("/", 1)[-1]
        self.backbone = MOMENTPipeline.from_pretrained(snapshot)
        self.backbone.normalizer = DifferentiableRevIN(self.backbone.normalizer)
        self.backbone.requires_grad_(False).eval()
        width = self.backbone.config.d_model * 2
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 64), nn.GELU(), nn.Linear(64, len(CLASSES)))

    def encode(self, x):
        if x.ndim != 3 or x.shape[1:] != (1, RECORD_LENGTH):
            raise ValueError("Expected 10 seconds of Lead II ECG at 100 Hz.")
        length = self.backbone.seq_len
        windows = torch.cat((x[..., :length], x[..., -length:]), dim=0)
        mask = torch.ones((len(windows), length), dtype=torch.long, device=x.device)
        encoded = self.backbone.embed(x_enc=windows, input_mask=mask, reduction="none").embeddings
        patches = torch.cat(encoded.chunk(2), dim=2).squeeze(1)
        return torch.cat((patches.mean(dim=1), patches.std(dim=1, unbiased=False)), dim=1)

    def forward(self, x):
        return self.head(self.encode(x))

    @classmethod
    def from_checkpoint(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(checkpoint["revision"])
        model.head.load_state_dict(checkpoint["head"])
        return model.eval()
