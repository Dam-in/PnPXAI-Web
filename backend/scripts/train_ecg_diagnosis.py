"""Train and evaluate a PTB-XL normal/abnormal classifier."""

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.nn import functional as F

from backend.core.model_paths import local_file
from backend.models.ecg_diagnosis import (
    CHECKPOINT, LEADS, SAMPLES, UNIVARIATE_CHECKPOINT, UNIVARIATE_LEADS, UNIVARIATE_SAMPLES,
    DiagnosisEnsemble, ECGDiagnosis,
)


def label_records(root, statements_path):
    codes = pd.read_csv(statements_path, index_col=0)
    diagnostic = codes[codes.diagnostic.eq(1)].diagnostic_class.dropna().to_dict()

    def target(value):
        categories = {diagnostic[code] for code in ast.literal_eval(value) if code in diagnostic}
        if categories == {"NORM"}:
            return 0
        if categories and "NORM" not in categories:
            return 1
        return None

    records = pd.read_csv(root / "ptbxl_database.csv", usecols=["ecg_id", "scp_codes", "strat_fold", "filename_lr"])
    records["target"] = records.scp_codes.map(target)
    return records.dropna(subset=["target"]).astype({"target": int}).reset_index(drop=True)


def read_waveforms(root, records, leads):
    import wfdb

    signals = []
    requested = list(leads) if leads == UNIVARIATE_LEADS else None
    for row in records.itertuples():
        values, fields = wfdb.rdsamp(str(root / row.filename_lr), channel_names=requested)
        names = [name.upper() for name in fields["sig_name"]]
        if values.shape != (1000, len(leads)) or fields["fs"] != 100 or set(names) != set(leads):
            raise ValueError(f"Unexpected waveform layout for record {row.ecg_id}")
        values = values[:, [names.index(lead) for lead in leads]]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite waveform for record {row.ecg_id}")
        signals.append(values.T.astype(np.float32))
    return torch.from_numpy(np.stack(signals))


@torch.no_grad()
def infer(model, signals):
    model.eval()
    return torch.cat([model(batch) for batch in signals.split(256)])


def annotate_waveforms(signal):
    import neurokit2 as nk

    cleaned = nk.ecg_clean(signal, sampling_rate=100)
    _, detection = nk.ecg_peaks(cleaned, sampling_rate=100)
    peaks = detection["ECG_R_Peaks"]
    _, waves = nk.ecg_delineate(cleaned, peaks, sampling_rate=100, method="dwt")
    spans = []
    occupied = np.zeros(len(signal), dtype=bool)
    for wave, prefix in (("QRS", "R"), ("P", "P"), ("T", "T")):
        for beat, (start, end) in enumerate(zip(waves[f"ECG_{prefix}_Onsets"], waves[f"ECG_{prefix}_Offsets"])):
            if np.isfinite([start, end]).all():
                start, end = int(start), int(end) + 1
                if 0 <= start < end <= len(signal) and not occupied[start:end].any():
                    occupied[start:end] = True
                    spans.append({"wave": wave, "start": start, "end": end, "beat": beat})
    gaps = {("P", "QRS"): "PR", ("QRS", "T"): "ST", ("T", "P"): "TP"}
    regions = []
    previous = {"wave": "", "end": 0, "beat": -1}
    for span in sorted(spans, key=lambda item: item["start"]):
        if previous["end"] < span["start"]:
            regions.append({
                "wave": gaps.get((previous["wave"], span["wave"]), "Other"),
                "start": previous["end"], "end": span["start"], "beat": previous["beat"],
            })
        regions.append(span)
        previous = span
    if previous["end"] < len(signal):
        regions.append({"wave": "Other", "start": previous["end"], "end": len(signal), "beat": -1})
    middle = int(peaks[len(peaks) // 2]) if len(peaks) else len(signal) // 2
    start = int(np.clip(middle - 150, 0, len(signal) - 300))
    return {"segments": regions, "r_peaks": peaks.tolist(), "view_start": start, "view_end": start + 300}


def export_samples(records, signals, probabilities, directory, leads, sample_names):
    directory.mkdir(parents=True, exist_ok=True)
    reliability = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    labels = records.target.to_numpy()
    for target, file_name in enumerate(sample_names):
        candidates = np.flatnonzero((labels == target) & (predictions == target))
        if not len(candidates):
            raise RuntimeError(f"No correctly classified test example for {file_name}")
        # Select a real test ECG with a clear model decision.
        index = candidates[np.argmax(reliability[candidates])]
        row = records.iloc[index]
        pd.DataFrame(signals[index].cpu().numpy().T, columns=leads).to_csv(directory / file_name, index=False)
        (directory / file_name).with_suffix(".json").write_text(
            json.dumps({
                "ecg_id": int(row.ecg_id), "reference": int(row.target),
                **annotate_waveforms(signals[index, leads.index("II")].cpu().numpy()),
            }, indent=2) + "\n"
        )
        print(f"{file_name}: ECG {row.ecg_id}, confidence {reliability[index]:.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--statements", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--samples", type=Path, default=Path("sample_data/timeseries"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ensemble-with", type=Path)
    parser.add_argument("--univariate", action="store_true", help="Train with Lead II alone.")
    parser.add_argument("--dashboard-metrics", type=Path)
    args = parser.parse_args()
    leads = UNIVARIATE_LEADS if args.univariate else LEADS
    sample_names = UNIVARIATE_SAMPLES if args.univariate else SAMPLES
    checkpoint = UNIVARIATE_CHECKPOINT if args.univariate else CHECKPOINT
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = label_records(args.data_root, args.statements)
    signals = read_waveforms(args.data_root, records, leads).to(device)
    labels = torch.tensor(records.target.to_numpy(), device=device)
    train = torch.as_tensor(records.strat_fold.between(1, 8).to_numpy(), device=device).nonzero().flatten()
    validation = torch.as_tensor(records.strat_fold.eq(9).to_numpy(), device=device)
    test = torch.as_tensor(records.strat_fold.eq(10).to_numpy(), device=device)
    val_signals, val_labels = signals[validation], labels[validation]
    print(f"Train {len(train)}, validation {len(val_signals)}, test {int(test.sum())}", flush=True)

    model = ECGDiagnosis(num_leads=len(leads)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.002, steps_per_epoch=(len(train) + 127) // 128, epochs=args.epochs,
    )
    best_score = -1.0
    for epoch in range(args.epochs):
        model.train()
        for indices in train[torch.randperm(len(train), device=device)].split(128):
            x = signals[indices]
            x = x * torch.empty((len(x), 1, 1), device=device).uniform_(0.85, 1.15)
            x = x + 0.01 * torch.randn_like(x)
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(model(x), labels[indices]).backward()
            optimizer.step()
            scheduler.step()
        logits = infer(model, val_signals)
        score = roc_auc_score(val_labels.cpu().numpy(), (logits[:, 1] - logits[:, 0]).cpu().numpy())
        print(f"Epoch {epoch + 1}: validation AUROC {score:.4f}", flush=True)
        if score > best_score:
            best_score = score
            best_model = {name: value.cpu().clone() for name, value in model.state_dict().items()}

    model.load_state_dict(best_model)
    candidates = [DiagnosisEnsemble([model]).to(device)]
    if args.ensemble_with:
        previous = ECGDiagnosis.from_checkpoint(args.ensemble_with).to(device)
        if any(member.features[0].in_channels != len(leads) for member in previous.members):
            raise ValueError("The ensemble checkpoint must use the same input leads.")
        for member in previous.members:
            member.temperature.fill_(1)
        previous.temperature.fill_(1)
        candidates.extend((previous, DiagnosisEnsemble([*previous.members, model]).to(device)))

    def validation_auc(candidate):
        scores = infer(candidate, val_signals)
        return roc_auc_score(val_labels.cpu().numpy(), (scores[:, 1] - scores[:, 0]).cpu().numpy())

    model = max(candidates, key=validation_auc)
    best_score = validation_auc(model)
    print(f"Selected {len(model.members)} model(s): validation AUROC {best_score:.4f}", flush=True)
    logits = infer(model, val_signals)
    log_temperature = torch.zeros((), device=device, requires_grad=True)
    calibration = torch.optim.LBFGS([log_temperature], max_iter=30, line_search_fn="strong_wolfe")

    def closure():
        calibration.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), val_labels)
        loss.backward()
        return loss

    calibration.step(closure)
    model.temperature.copy_(log_temperature.detach().exp())
    probabilities = infer(model, signals[test]).softmax(dim=1).cpu().numpy()
    expected = labels[test].cpu().numpy()
    predicted = probabilities.argmax(axis=1)
    metrics = {
        "validation_auroc": best_score,
        "test_auroc": roc_auc_score(expected, probabilities[:, 1]),
        "test_auprc": average_precision_score(expected, probabilities[:, 1]),
        "test_accuracy": float((expected == predicted).mean()),
        "test_balanced_accuracy": balanced_accuracy_score(expected, predicted),
        "test_macro_f1": f1_score(expected, predicted, average="macro"),
        "test_confusion_matrix": confusion_matrix(expected, predicted).tolist(),
        "test_records": len(expected),
    }
    print(json.dumps(metrics, indent=2), flush=True)
    export_samples(records[records.strat_fold.eq(10)].reset_index(drop=True), signals[test], probabilities, args.samples, leads, sample_names)
    path = local_file("timeseries", checkpoint)
    temporary = path.with_suffix(".tmp")
    torch.save({
        "members": [member.state_dict() for member in model.members],
        "temperature": float(model.temperature),
        "metrics": metrics,
    }, temporary)
    temporary.replace(path)
    if args.dashboard_metrics is not None:
        args.dashboard_metrics.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
