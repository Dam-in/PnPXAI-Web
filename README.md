# XAI Demo Platform

Interactive explanations for image classification, text classification, and time-series classification.

## Quick Start

Requirements: Python 3.10, Node.js 20, and the model weights described below.

From the repository root, create a Python environment and install the backend dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

In one terminal, start the API:

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

In another terminal, start the web app:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:3000>. The frontend forwards `/api` requests to the backend at `http://localhost:8000` by default. Ensure the required model weights are available to the backend. Image presets use ImageNet weights, Text uses fine-tuned ToxiGen BERT weights, and ECG uses a PTB-XL Lead II classifier checkpoint.

## Image Classification


**Models:**

- ResNet-50 — ImageNet pretrained
- VGG-16 — ImageNet pretrained
- DenseNet-121 — ImageNet pretrained

**Sample data:** Bird, cat, and goldfish images.

**Available explainers:**

| Model | Available explainers |
| --- | --- |
| ResNet-50 | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LRP (Uniform Epsilon), RAP, LIME, KernelSHAP |
| VGG-16 | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LRP (Uniform Epsilon), RAP, LIME, KernelSHAP |
| DenseNet-121 | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LIME, KernelSHAP |

**Evaluation metrics:**

| Metric | What it measures | Raw range | Preferred direction |
| --- | --- | --- | --- |
| MuFidelity | Spearman correlation between attribution on sampled regions and model output changes after masking. | `[-1, 1]` | Higher |
| AbPC (Area between Perturbation Curves) | Area between prediction curves for most-relevant-first (MoRF) and least-relevant-first (LeRF) removal. | `[-1, 1]` | Higher |
| Sensitivity | Attribution change after small input perturbations. | `[0, +∞)` | Lower |
| Complexity | Entropy of normalized attribution magnitudes (10-bin histogram). | `[0, ln(10)]` | Lower |

## Text Classification

**Model:**

- BERT fine-tuned on ToxiGen — predicts Less Toxic, Ambiguous, or Toxic.

**Sample datasets:**

- Lower annotator harm level
- Middle annotator harm level
- Higher annotator harm level

**Available explainers:**

| Model | Available explainers |
| --- | --- |
| BERT (ToxiGen) | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Feature Ablation, Occlusion, LRP (Uniform Epsilon), LIME, KernelSHAP |

**Evaluation metrics:**

| Property | Metric and meaning | Raw range | Preferred direction | Score range |
| --- | --- | --- | --- | --- |
| Robustness | Explanation Stability: mean Spearman correlation of token attribution ranks after meaning-preserving case changes, for variants with an unchanged prediction. | `[-1, 1]` | Higher | `[0, 1]` |
| Faithfulness | AOPC Comprehensiveness: mean target-class probability drop after removing the most relevant tokens at 5%, 10%, 20%, and 50%. | `[-1, 1]` | Higher | `[0, 1]` |
| Compactness | Complexity (Entropy): Shannon entropy of normalized absolute attribution over `N` content tokens. | `[0, ln(N)]` | Lower | `[0, 1]` |
| Correctness | Kendall's Tau LOO: rank correlation between each token's attribution and the target-class probability drop when that token is removed. | `[-1, 1]` | Higher | `[0, 1]` |

## Time-Series ECG Classification

**Models:**

- MOMENT-1-small fine-tuned on PTB-XL for Normal/Abnormal Lead II ECG classification (10 seconds at 100 Hz).

**Sample datasets:**

- Normal — single Lead II ECG
- Abnormal — single Lead II ECG

The MOMENT classifier checkpoint is trained locally (model weights are not stored in Git). With PTB-XL 1.0.3 records100 and `scp_statements.csv` available, run `python -m backend.scripts.train_moment_ecg_diagnosis --data-root <ptb-xl-1.0.3> --statements <ptb-xl-1.0.3/scp_statements.csv>`. Run `python -m backend.scripts.precompute_samples timeseries` to tune every MOMENT explainer for each built-in sample and cache those results locally.

**Available explainers:**

| Model | Available explainers |
| --- | --- |
| MOMENT-1-small ECG classifier | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, LIME, KernelSHAP, LRP (Uniform Epsilon) |

**Evaluation metrics:**

| Property | Metric and meaning | Raw range | Preferred direction | Score range |
| --- | --- | --- | --- | --- |
| Robustness | Max-Sensitivity: maximum relative attribution change over small input perturbations. | `[0, +∞)` | Lower | `[0, 1]` |
| Faithfulness | AbPC: area between MoRF and LeRF target-class probability curves as features are removed in attribution order. | `[-1, 1]` | Higher | `[0, 1]` |
| Compactness | Complexity (Entropy): Shannon entropy of normalized absolute attribution over `N` input features. | `[0, ln(N)]` | Lower | `[0, 1]` |
| Correctness | MuFidelity: Spearman correlation between attribution sums for random feature subsets and model output decreases after their removal. | `[-1, 1]` | Higher | `[0, 1]` |

## Notes

- Only explainers implemented and runtime-verified for the selected model are shown. RAP is omitted for MOMENT because its relevance propagation fails on the model's traced graph.
- Image Sensitivity and Complexity are sign-reversed in the stored ranking values; preferred directions in the table refer to the raw metrics.
- Text metrics exclude padding and special tokens. Signed explainers use signed attribution; directionless explainers use absolute attribution.
- Text and ECG results retain both raw metric values and normalized scores. ECG Correctness measures contribution to the model output, not agreement with medical ground truth.
