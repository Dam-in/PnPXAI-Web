"""Train the MOMENT heart-rate demo and export one held-out ECG example."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backend.core.model_paths import local_file
from backend.models.moment_heart_rate import (
    CHECKPOINT, CLASSES, RECORD_LENGTH, SAMPLE_RATE, SAMPLES, MomentHeartRate,
)


def read_waveforms(root, rows):
    signals = []
    for name in rows.filename_lr:
        waveform, info = wfdb.rdsamp(str(root / name), channel_names=["II"])
        signal = waveform[:, 0]
        if len(signal) != RECORD_LENGTH or info["fs"] != SAMPLE_RATE or not np.isfinite(signal).all():
            raise ValueError(f"Invalid PTB-XL waveform: {name}")
        signals.append(signal)
    return torch.tensor(np.stack(signals), dtype=torch.float32).unsqueeze(1)


def balanced_subset(rows, limit):
    groups = [group.sample(min(len(group), limit), random_state=42) for _, group in rows.groupby("target")]
    return pd.concat(groups).sort_values("ecg_id").reset_index(drop=True)


def describe_sample(signal):
    import neurokit2 as nk

    cleaned = nk.ecg_clean(signal, sampling_rate=SAMPLE_RATE)
    _, detected = nk.ecg_peaks(cleaned, sampling_rate=SAMPLE_RATE)
    peaks = detected["ECG_R_Peaks"].tolist()
    _, waves = nk.ecg_delineate(cleaned, peaks, sampling_rate=SAMPLE_RATE, method="dwt")
    occupied = np.zeros(RECORD_LENGTH, dtype=bool)
    segments = []
    for wave, prefix in (("QRS", "R"), ("P", "P"), ("T", "T")):
        for beat, (start, end) in enumerate(zip(waves[f"ECG_{prefix}_Onsets"], waves[f"ECG_{prefix}_Offsets"])):
            if not np.isfinite([start, end]).all():
                continue
            start, end = int(start), int(end) + 1
            if not 0 <= start < end <= RECORD_LENGTH or occupied[start:end].any():
                continue
            occupied[start:end] = True
            segments.append({"wave": wave, "start": start, "end": end, "beat": beat})
    if len(peaks) < 4:
        return None
    # Pick a three-beat view that contains at least one complete P–QRS–T cycle.
    by_beat = {}
    for segment in segments:
        by_beat.setdefault(segment["beat"], {})[segment["wave"]] = segment
    full_beats = [
        (waves["P"]["start"], waves["T"]["end"])
        for waves in by_beat.values()
        if {"P", "QRS", "T"} <= waves.keys()
        and waves["P"]["start"] < waves["QRS"]["start"] < waves["T"]["start"]
    ]
    # The shortest synthetic RR interval needs room for the unmodified waveform.
    latest_template_length = round(SAMPLE_RATE * 60 / 110) - 3
    views = []
    for i in range(1, len(peaks) - 2):
        start = (peaks[i - 1] + peaks[i]) // 2
        end = (peaks[i + 2] + peaks[i + 3]) // 2 if i + 3 < len(peaks) else RECORD_LENGTH
        complete = [(a, b) for a, b in full_beats if start <= a and b <= end]
        if any(b - a < latest_template_length for a, b in complete):
            views.append((len(complete), start, end))
    if not views:
        return None
    _, start, end = max(views, key=lambda view: (view[0], -abs(view[1] + view[2] - RECORD_LENGTH)))
    return {"r_peaks": peaks, "segments": sorted(segments, key=lambda s: s["start"]), "view_start": start, "view_end": end}


def export_samples(rows, signals, predictions, directory):
    name, = SAMPLES
    candidates = rows.assign(prediction=predictions)
    candidates = candidates[candidates.prediction.eq(candidates.target)]
    # Prefer a correctly classified example close to 120 BPM.
    candidates = candidates.assign(
        priority=candidates.target.ne(2), distance=(candidates.bpm - 120).abs(),
    ).sort_values(["priority", "distance", "ecg_id"])
    for row in candidates.itertuples():
        signal = signals[row.Index, 0].numpy()
        try:
            annotation = describe_sample(signal)
        except (ValueError, IndexError):
            continue
        if annotation is None:
            continue
        annotation.update(ecg_id=int(row.ecg_id), bpm=float(row.bpm), reference=CLASSES[row.target])
        pd.DataFrame({"II": signal}).to_csv(directory / name, index=False)
        (directory / name).with_suffix(".json").write_text(json.dumps(annotation, indent=2) + "\n")
        print(name, row.ecg_id, row.bpm, CLASSES[row.target], CLASSES[row.prediction], flush=True)
        return
    raise RuntimeError(f"No delineated test recording found for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True, help="PTB-XL+ 12sl_features.csv")
    parser.add_argument("--samples", type=Path, default=Path("sample_data/timeseries"))
    parser.add_argument("--train-per-class", type=int, default=600)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metadata = pd.read_csv(args.data_root / "ptbxl_database.csv", usecols=["ecg_id", "strat_fold", "filename_lr"])
    rates = pd.read_csv(args.features, usecols=["ecg_id", "HR__Global"]).rename(columns={"HR__Global": "bpm"})
    data = metadata.merge(rates, on="ecg_id", validate="one_to_one")
    data = data[np.isfinite(data.bpm) & data.bpm.gt(0)].copy()
    # Fixed research bins for the demo. Thresholds are part of the label definition.
    data["target"] = np.select([data.bpm.lt(60), data.bpm.gt(100)], [0, 2], default=1)
    partitions = {
        "train": balanced_subset(data[data.strat_fold.between(1, 8)], args.train_per_class),
        "validation": data[data.strat_fold.eq(9)].reset_index(drop=True),
        "test": data[data.strat_fold.eq(10)].reset_index(drop=True),
    }
    model = MomentHeartRate().to(device).eval()
    features = {}
    for split, rows in partitions.items():
        signals = read_waveforms(args.data_root, rows)
        with torch.no_grad():
            embeddings = torch.cat([model.encode(batch.to(device)) for batch in signals.split(64)])
        features[split] = (embeddings, torch.tensor(rows.target.to_numpy(), device=device))
        print(split, len(rows), flush=True)

    loader = DataLoader(TensorDataset(*features["train"]), batch_size=128, shuffle=True)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=1e-3)
    best_f1 = -1.0
    best_head = None
    for epoch in range(30):
        for embedding, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model.head(embedding), labels).backward()
            optimizer.step()
        with torch.no_grad():
            embedding, labels = features["validation"]
            predicted = model.head(embedding).argmax(dim=1).cpu().numpy()
        score = f1_score(labels.cpu().numpy(), predicted, average="macro")
        if score > best_f1:
            best_f1 = score
            best_head = {key: value.detach().cpu().clone() for key, value in model.head.state_dict().items()}
            print(f"Epoch {epoch + 1}: validation macro-F1 {score:.3f}", flush=True)
    model.head.load_state_dict(best_head)
    with torch.no_grad():
        embedding, labels = features["test"]
        predicted = model.head(embedding).argmax(dim=1).cpu().numpy()
    print(classification_report(labels.cpu().numpy(), predicted, target_names=CLASSES, digits=3), flush=True)
    print(confusion_matrix(labels.cpu().numpy(), predicted), flush=True)

    output = local_file("timeseries", CHECKPOINT)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"revision": model.revision, "head": best_head, "validation_macro_f1": best_f1}, output)
    args.samples.mkdir(parents=True, exist_ok=True)
    export_samples(partitions["test"], signals, predicted, args.samples)


if __name__ == "__main__":
    main()
