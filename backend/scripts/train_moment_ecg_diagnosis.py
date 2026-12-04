"""Fine-tune MOMENT-1-small for binary PTB-XL Lead II ECG classification.

Example:
  python -m backend.scripts.train_moment_ecg_diagnosis \
    --data-root /project/damin/dataset/ptb-xl-1.0.3 \
    --statements /project/damin/dataset/ptb-xl-1.0.3/scp_statements.csv

Uses PTB-XL folds 1-8 for training, 9 for model selection, and 10 once for the
final held-out report. It also exports correctly classified normal/abnormal demo
samples into sample_data/timeseries.
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, roc_auc_score,
)
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from backend.core.model_paths import local_file
from backend.models.moment_ecg_diagnosis import (
    CHECKPOINT, CLASSES, MODEL_ID, RECORD_LENGTH, SAMPLE_RATE, SAMPLES,
    MomentECGDiagnosis,
)


def make_labels(data_root: Path, statements_path: Path) -> pd.DataFrame:
    statements = pd.read_csv(statements_path, index_col=0)
    diagnostic = statements[statements.diagnostic.eq(1)].diagnostic_class.dropna().to_dict()

    def classify(raw_codes):
        codes = ast.literal_eval(raw_codes)
        classes = {diagnostic[c] for c in codes if c in diagnostic}
        if classes == {"NORM"}:
            return 0
        if classes and "NORM" not in classes:
            return 1
        return None

    rows = pd.read_csv(
        data_root / "ptbxl_database.csv",
        usecols=["ecg_id", "scp_codes", "strat_fold", "filename_lr"],
    )
    rows["target"] = rows.scp_codes.map(classify)
    return rows.dropna(subset=["target"]).astype({"target": int}).reset_index(drop=True)


def load_signals(data_root: Path, rows: pd.DataFrame) -> torch.Tensor:
    import wfdb

    values = []
    for row in rows.itertuples():
        waveform, fields = wfdb.rdsamp(str(data_root / row.filename_lr), channel_names=["II"])
        signal = waveform[:, 0]
        if signal.shape != (RECORD_LENGTH,) or fields["fs"] != SAMPLE_RATE or not np.isfinite(signal).all():
            raise ValueError(f"Invalid Lead II waveform for PTB-XL record {row.ecg_id}.")
        values.append(signal.astype(np.float32))
    return torch.from_numpy(np.stack(values))[:, None, :]


@torch.no_grad()
def predict(model, signals, device, batch_size=16):
    model.eval()
    result = []
    for batch in signals.split(batch_size):
        result.append(model(batch.to(device)).float().cpu())
    return torch.cat(result)


def evaluate(model, signals, labels, device):
    logits = predict(model, signals, device)
    probabilities = logits.softmax(dim=1).numpy()
    expected = labels.numpy()
    predicted = probabilities.argmax(axis=1)
    return {
        "auroc": float(roc_auc_score(expected, probabilities[:, 1])),
        "auprc": float(average_precision_score(expected, probabilities[:, 1])),
        "balanced_accuracy": float(balanced_accuracy_score(expected, predicted)),
        "macro_f1": float(f1_score(expected, predicted, average="macro")),
        "accuracy": float((expected == predicted).mean()),
        "confusion_matrix": confusion_matrix(expected, predicted).tolist(),
        "records": int(len(expected)),
    }, probabilities


def export_samples(rows, signals, probabilities, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    targets = rows.target.to_numpy()
    predicted = probabilities.argmax(axis=1)
    for target, filename in enumerate(SAMPLES):
        indices = np.flatnonzero((targets == target) & (predicted == target))
        if not len(indices):
            raise RuntimeError(f"No correctly classified held-out ECG for {filename}.")
        confidence = probabilities[indices, target]
        index = int(indices[np.argmax(confidence)])
        signal = signals[index, 0].numpy()
        pd.DataFrame({"II": signal}).to_csv(directory / filename, index=False)
        # Preserve waveform annotations generated for the existing UI where available.
        json_path = directory / filename.replace(".csv", ".json")
        try:
            import neurokit2 as nk
            cleaned = nk.ecg_clean(signal, sampling_rate=SAMPLE_RATE)
            _, peak_info = nk.ecg_peaks(cleaned, sampling_rate=SAMPLE_RATE)
            _, delineation = nk.ecg_delineate(
                cleaned, peak_info["ECG_R_Peaks"], sampling_rate=SAMPLE_RATE, method="dwt",
            )
            occupied = np.zeros(RECORD_LENGTH, dtype=bool)
            segments = []
            for wave, prefix in (("QRS", "R"), ("P", "P"), ("T", "T")):
                onsets, offsets = delineation[f"ECG_{prefix}_Onsets"], delineation[f"ECG_{prefix}_Offsets"]
                for beat, (start, end) in enumerate(zip(onsets, offsets)):
                    if not np.isfinite([start, end]).all():
                        continue
                    start, end = int(start), int(end) + 1
                    if 0 <= start < end <= RECORD_LENGTH and not occupied[start:end].any():
                        occupied[start:end] = True
                        segments.append({"wave": wave, "start": start, "end": end, "beat": beat})
            previous = {"wave": "", "end": 0, "beat": -1}
            regions = []
            gaps = {("P", "QRS"): "PR", ("QRS", "T"): "ST", ("T", "P"): "TP"}
            for span in sorted(segments, key=lambda item: item["start"]):
                if previous["end"] < span["start"]:
                    regions.append({"wave": gaps.get((previous["wave"], span["wave"]), "Other"),
                                    "start": previous["end"], "end": span["start"], "beat": previous["beat"]})
                regions.append(span)
                previous = span
            if previous["end"] < RECORD_LENGTH:
                regions.append({"wave": "Other", "start": previous["end"], "end": RECORD_LENGTH, "beat": -1})
            peaks = peak_info["ECG_R_Peaks"].tolist()
            middle = int(peaks[len(peaks) // 2]) if peaks else RECORD_LENGTH // 2
            start = int(np.clip(middle - 150, 0, RECORD_LENGTH - 300))
            metadata = {"r_peaks": peaks, "segments": regions, "view_start": start,
                        "view_end": start + 300}
        except Exception:
            metadata = {"r_peaks": [], "segments": [{"wave": "Other", "start": 0,
                        "end": RECORD_LENGTH, "beat": -1},], "view_start": 0,
                        "view_end": RECORD_LENGTH}
        metadata.update({"ecg_id": int(rows.iloc[index].ecg_id), "reference": int(target)})
        json_path.write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Exported {filename}: ECG {metadata['ecg_id']}, confidence {confidence.max():.3f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--statements", type=Path, required=True)
    parser.add_argument("--samples", type=Path, default=Path("sample_data/timeseries"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = make_labels(args.data_root, args.statements)
    signals = load_signals(args.data_root, rows)
    labels = torch.tensor(rows.target.to_numpy(), dtype=torch.long)
    train_idx = torch.as_tensor(rows.strat_fold.between(1, 8).to_numpy()).nonzero().flatten()
    val_idx = torch.as_tensor(rows.strat_fold.eq(9).to_numpy()).nonzero().flatten()
    test_idx = torch.as_tensor(rows.strat_fold.eq(10).to_numpy()).nonzero().flatten()
    print(f"Device: {device}; MOMENT: {MODEL_ID}; records: {len(rows)}", flush=True)
    for name, idx in (("train", train_idx), ("validation", val_idx), ("test", test_idx)):
        counts = torch.bincount(labels[idx], minlength=2).tolist()
        print(f"{name}: {len(idx)} (Normal={counts[0]}, Abnormal={counts[1]})", flush=True)

    model = MomentECGDiagnosis(full_finetuning=True).to(device)
    counts = torch.bincount(labels[train_idx], minlength=2).float()
    class_weights = counts.sum() / (2 * counts)
    dataset = TensorDataset(signals[train_idx], labels[train_idx])
    # Balanced sampling improves sensitivity to the less frequent normal class while
    # validation/test retain the natural PTB-XL fold distributions.
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score = -float("inf")
    best_state = None
    best_metrics = None

    for epoch in range(args.epochs):
        model.train()
        losses = []
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            # Mild gain/noise augmentation; temporal morphology stays aligned.
            gain = torch.empty((len(batch_x), 1, 1), device=device).uniform_(0.9, 1.1)
            batch_x = batch_x * gain + torch.randn_like(batch_x) * (batch_x.std(dim=-1, keepdim=True) * 0.005)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = F.cross_entropy(logits, batch_y, weight=class_weights.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()
        val_metrics, _ = evaluate(model, signals[val_idx], labels[val_idx], device)
        # AUROC and macro-F1 jointly reward discrimination and balanced class quality.
        selection = 0.7 * val_metrics["auroc"] + 0.3 * val_metrics["macro_f1"]
        print(json.dumps({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                          "validation": val_metrics}), flush=True)
        if selection > best_score:
            best_score, best_metrics = selection, val_metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best_state is None:
        raise RuntimeError("Training did not produce a usable MOMENT checkpoint.")
    model.load_state_dict(best_state)
    test_metrics, test_probabilities = evaluate(model, signals[test_idx], labels[test_idx], device)
    test_expected = labels[test_idx].numpy()
    test_predicted = test_probabilities.argmax(axis=1)
    print("Best validation:", json.dumps(best_metrics), flush=True)
    print("Held-out test:", json.dumps(test_metrics), flush=True)
    print(classification_report(test_expected, test_predicted, target_names=CLASSES, digits=4), flush=True)

    output = local_file("timeseries", CHECKPOINT)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save({"model_id": MODEL_ID, "revision": model.revision, "state_dict": best_state,
                "classes": CLASSES, "input_leads": ["II"], "context_length": 512,
                "validation_metrics": best_metrics, "test_metrics": test_metrics,
                "selection_score": best_score, "seed": args.seed, "full_finetuning": True}, temporary)
    temporary.replace(output)
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps({"validation": best_metrics, "test": test_metrics}, indent=2) + "\n")
    export_samples(rows.iloc[test_idx.numpy()].reset_index(drop=True), signals[test_idx],
                   test_probabilities, args.samples)
    print(f"Saved MOMENT classifier: {output}", flush=True)


if __name__ == "__main__":
    main()
