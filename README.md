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

Explainers are detected for the selected model and filtered for runtime compatibility.

**Models:**

- ResNet-50 — ImageNet pretrained
- VGG-16 — ImageNet pretrained
- DenseNet-121 — ImageNet pretrained

**Sample data:** Bird, cat, and goldfish images.

**Available explainers:**

| Model | Available explainers |
| --- | --- |
| ResNet-50, VGG-16 | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LRP (Uniform Epsilon), RAP, LIME, KernelSHAP |
| DenseNet-121 | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LIME, KernelSHAP |

**Evaluation metrics:** Image explanations use PnPXAI metrics. Ranking treats higher values as better; Sensitivity and Complexity are direction-reversed for ranking.

| Metric | What it measures | Preferred direction |
| --- | --- | --- |
| MuFidelity | Agreement between attribution on sampled regions and the model output change after masking those regions. | Higher |
| AbPC (Area between Perturbation Curves) | Area between prediction curves when regions are removed from highest attribution to lowest (MoRF) and in reverse order (LeRF). | Higher |
| Sensitivity | Attribution change after small input perturbations. | Lower |
| Complexity | Entropy of normalized attribution magnitudes; lower values indicate more concentrated explanations. | Lower |

## Text Classification

Explainers are detected for the selected model, with token-level Feature Ablation and Occlusion also supported.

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

**Evaluation metrics:** All four displayed scores are normalized to 0–1, and higher means a better explanation. Both raw metrics and normalized scores are retained. Padding and special tokens are excluded. Signed explainers use signed attribution; directionless explainers use absolute attribution.

| Property | Metric and meaning | Normalized score |
| --- | --- | --- |
| Robustness | **Explanation Stability:** Mean Spearman correlation of token attribution ranks after meaning-preserving case changes, considering only variants with the same predicted class. | `(Spearman + 1) / 2` |
| Faithfulness | **AOPC Comprehensiveness:** Mean target-class probability drop after removing the most relevant tokens at 5%, 10%, 20%, and 50%. | `(AOPC + 1) / 2` |
| Compactness | **Complexity (Entropy):** Shannon entropy of normalized absolute attribution over content tokens. `N` is the number of content tokens. | `1 - entropy / log(N)` |
| Correctness | **Kendall's Tau LOO:** Rank correlation between each token's attribution and the target-class probability drop when that token is removed. | `(Kendall's tau + 1) / 2` |

## Time-Series ECG Classification

**Model:**

- MOMENT — the name shown in the UI. The Normal/Abnormal Lead II classification uses a one-dimensional residual CNN (not MOMENT-1-small); it classifies a 10-second, 100 Hz ECG (1,000 samples).

**Sample datasets:**

- Normal — single Lead II ECG
- Abnormal — single Lead II ECG

**Available explainers:**

| Model | Available explainers |
| --- | --- |
| MOMENT (PTB-XL Lead II classifier) | Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LRP (Uniform Epsilon), LRP (Epsilon+), LRP (Epsilon-Gamma-Box), LRP (Alpha2-Beta1), RAP, LIME, KernelSHAP |

**Evaluation metrics:** All four XAI properties use 0–1 scores, and higher is better. Both raw metrics and normalized scores are retained.

| Property | Metric and meaning | Normalized score |
| --- | --- | --- |
| Robustness | **Max-Sensitivity:** Maximum relative attribution change over small input perturbations. | `1 / (1 + sensitivity)` |
| Faithfulness | **AbPC:** Area between MoRF and LeRF target-class probability curves as features are removed in attribution order. | `(AbPC + 1) / 2` |
| Compactness | **Complexity (Entropy):** Shannon entropy of normalized absolute attribution over all input samples. `N` is the number of attribution features. | `1 - entropy / log(N)` |
| Correctness | **MuFidelity:** Rank correlation between attribution sums for random feature subsets and the model output decrease when those subsets are removed. It measures contribution to the model output, not agreement with medical ground truth. | `(MuFidelity + 1) / 2` |
