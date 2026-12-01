"""Binary classifiers for ten seconds of PTB-XL ECG."""

import torch
from torch import nn

MODEL_NAME = "ecg-diagnosis"
UNIVARIATE_MODEL_NAME = "ecg-diagnosis-lead-ii"
CLASSES = ("Normal", "Abnormal")
SAMPLES = ("PTB-XL_normal.csv", "PTB-XL_abnormal.csv")
CHECKPOINT = "ptbxl_diagnosis.pt"
UNIVARIATE_CHECKPOINT = "ptbxl_diagnosis_lead_ii.pt"
UNIVARIATE_LEADS = ("II",)
UNIVARIATE_SAMPLES = ("PTB-XL_lead_ii_normal.csv", "PTB-XL_lead_ii_abnormal.csv")
LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")


DIAGNOSIS_MODELS = {
    MODEL_NAME: (CHECKPOINT, LEADS, SAMPLES),
    UNIVARIATE_MODEL_NAME: (UNIVARIATE_CHECKPOINT, UNIVARIATE_LEADS, UNIVARIATE_SAMPLES),
}


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, kernel, stride):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(incoming, outgoing, kernel, stride, kernel // 2, bias=False),
            nn.BatchNorm1d(outgoing),
            nn.GELU(),
            nn.Conv1d(outgoing, outgoing, kernel, padding=kernel // 2, bias=False),
            nn.BatchNorm1d(outgoing),
        )
        self.skip = nn.Sequential(
            nn.Conv1d(incoming, outgoing, 1, stride, bias=False), nn.BatchNorm1d(outgoing),
        ) if incoming != outgoing or stride != 1 else nn.Identity()
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.layers(x) + self.skip(x))


class ECGDiagnosis(nn.Module):
    def __init__(self, num_leads=len(LEADS)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(num_leads, 48, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(48),
            nn.GELU(),
            ResidualBlock(48, 48, 9, 2),
            ResidualBlock(48, 64, 7, 2),
            ResidualBlock(64, 96, 5, 2),
            ResidualBlock(96, 128, 5, 2),
            ResidualBlock(128, 128, 3, 1),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, len(CLASSES)))
        self.register_buffer("temperature", torch.ones(()))

    def forward(self, x):
        features = self.features(x)
        pooled = torch.cat((features.mean(dim=-1), features.amax(dim=-1)), dim=1)
        return self.classifier(pooled) / self.temperature

    @classmethod
    def from_checkpoint(cls, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        members = []
        for state in checkpoint["members"] if "members" in checkpoint else [checkpoint["model"]]:
            model = cls(num_leads=state["features.0.weight"].shape[1])
            model.load_state_dict(state)
            members.append(model)
        return DiagnosisEnsemble(members, checkpoint.get("temperature", 1.0)).eval()


class DiagnosisEnsemble(nn.Module):
    def __init__(self, members, temperature=1.0):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.register_buffer("temperature", torch.as_tensor(temperature).clone())

    def forward(self, x):
        return torch.stack([member(x) for member in self.members]).mean(dim=0) / self.temperature
