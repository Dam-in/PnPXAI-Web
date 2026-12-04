"""Binary PTB-XL Lead II classifier initialized from the MOMENT-1-small encoder."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from backend.core.model_paths import local_file

MODEL_ID = "AutonLab/MOMENT-1-small"
MODEL_NAME = "moment-ecg-diagnosis"
CLASSES = ("Normal", "Abnormal")
SAMPLES = ("PTB-XL_lead_ii_normal.csv", "PTB-XL_lead_ii_abnormal.csv")
CHECKPOINT = "moment_ptbxl_diagnosis_lead_ii.pt"
SAMPLE_RATE = 100
RECORD_LENGTH = 1000
MOMENT_LENGTH = 512


class MomentECGDiagnosis(nn.Module):
    """MOMENT's pretrained encoder with a PTB-XL binary classification head.

    The UI keeps the full ten-second, 100 Hz trace. MOMENT-1-small has a 512-step
    context, so the wrapper resamples the complete trace to 512 points before the
    model (rather than cropping away half of the ECG). Interpolation remains in the
    autograd graph, so attribution is returned over the original 1,000 input samples.
    """

    def __init__(self, revision: str | None = None, *, full_finetuning: bool = False):
        super().__init__()
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from momentfm import MOMENTPipeline

        kwargs = {
            "task_name": "classification",
            "n_channels": 1,
            "num_class": len(CLASSES),
            "freeze_encoder": not full_finetuning,
            "freeze_embedder": not full_finetuning,
            "enable_gradient_checkpointing": False,
            "reduction": "mean",
        }
        if revision:
            snapshot = snapshot_download(
                MODEL_ID, revision=revision,
                allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin"],
                local_files_only=True,
            )
        else:
            try:
                snapshot = snapshot_download(
                    MODEL_ID,
                    allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin"],
                    local_files_only=True,
                )
            except LocalEntryNotFoundError:
                snapshot = snapshot_download(
                    MODEL_ID,
                    allow_patterns=["config.json", "model.safetensors", "pytorch_model.bin"],
                )
        self.revision = Path(snapshot).name
        self.moment = MOMENTPipeline.from_pretrained(snapshot, model_kwargs=kwargs)
        self.moment.init()
        self.full_finetuning = full_finetuning
        if not full_finetuning:
            self.moment.requires_grad_(True)
            self.moment.encoder.requires_grad_(False)
            self.moment.patch_embedding.requires_grad_(False)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.ndim != 3 or signal.shape[1] != 1 or signal.shape[-1] != RECORD_LENGTH:
            raise ValueError("Expected Lead II ECG with shape (batch, 1, 1000).")
        x = F.interpolate(signal, size=MOMENT_LENGTH, mode="linear", align_corners=False)
        mask = torch.ones((x.shape[0], MOMENT_LENGTH), dtype=torch.long, device=x.device)
        return self.moment(x_enc=x, input_mask=mask, reduction="mean").logits

    @classmethod
    def from_checkpoint(cls, path: str | Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(checkpoint["revision"], full_finetuning=checkpoint.get("full_finetuning", True))
        model.load_state_dict(checkpoint["state_dict"])
        return model.eval()


def checkpoint_path() -> Path:
    return local_file("timeseries", CHECKPOINT)
