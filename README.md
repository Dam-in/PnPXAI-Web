# XAI Demo Platform

Interactive explanations for image classification, text classification, and ECG time-series classification.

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

Open <http://localhost:3000>. The frontend forwards `/api` requests to the backend at `http://localhost:8000` by default. Put model weights in the repository's `models/` directory (or set `PNPXAI_MODEL_DIR` to their location). Image presets use ImageNet weights, Text uses the local ToxiGen BERT weights, and ECG uses the PTB-XL Lead II checkpoint.

## Image Classification

**Models:** ResNet-50, VGG-16, and DenseNet-121, pretrained on ImageNet.

**Built-in samples:** `bird.png`, `cat.jpg`, and `goldfish.JPEG` in `sample_data/image/`.

**Available explainers:** Explainers are detected for each model and filtered for runtime compatibility. ResNet-50 and VGG-16 currently provide Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LRP (Uniform Epsilon), RAP, LIME, and KernelSHAP. DenseNet-121 provides the same set except LRP and RAP. The available set may vary with the selected model.

**Evaluation metrics:** Image explanations use PnPXAI's MuFidelity, AbPC, Sensitivity, and Complexity.

- **MuFidelity:** Agreement between attribution assigned to sampled regions and the model output change when those regions are masked. Higher is better.
- **AbPC (Area between Perturbation Curves):** Area between prediction curves when regions are removed from highest attribution to lowest (MoRF) and in the reverse order (LeRF). Higher is better.
- **Sensitivity:** Change in attribution after small input perturbations. Lower is better; ranking reverses its direction.
- **Complexity:** Entropy of the normalized attribution magnitudes. Lower means the explanation is more concentrated; ranking reverses its direction.

## Text Classification

**Model:** BERT fine-tuned on ToxiGen. It predicts three toxicity bands: Less Toxic, Ambiguous, and Toxic.

**Built-in samples:** `toxigen_l1_mexican.txt`, `toxigen_l3_black.txt`, and `toxigen_l5_native_american.txt` in `sample_data/text/`. The samples represent lower, middle, and higher ToxiGen annotator harm levels.

**Available explainers:** Model-detected methods plus token-level Feature Ablation and Occlusion. For the bundled BERT model, the available methods are Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Feature Ablation, Occlusion, LRP (Uniform Epsilon), LIME, and KernelSHAP.

**Evaluation metrics:** All four displayed scores are normalized to 0–1, with higher scores indicating a better explanation. Raw metrics and normalized scores are both retained. Padding and special tokens are excluded. Signed explainers use signed attribution; directionless explainers use absolute attribution.

- **Robustness — Explanation Stability:** Mean Spearman correlation of token attribution ranks after meaning-preserving case changes, evaluated only when the prediction class is unchanged. Score: `(Spearman + 1) / 2`.
- **Faithfulness — AOPC Comprehensiveness:** Mean target-class probability drop after removing the most relevant tokens at 5%, 10%, 20%, and 50%. Score: `(AOPC + 1) / 2`.
- **Compactness — Complexity (Entropy):** Shannon entropy of normalized absolute token attribution over content tokens. Score: `1 - entropy / log(N)`.
- **Correctness — Kendall's Tau LOO:** Rank correlation between each token's attribution and the target-class probability drop when that token is removed. Score: `(Kendall's tau + 1) / 2`.

## Time-Series ECG Classification

**Model:** PTB-XL Lead II binary classifier, implemented as a one-dimensional residual CNN. It classifies a 10-second, 100 Hz ECG (1,000 samples) as Normal or Abnormal. The checkpoint is `models/timeseries/ptbxl_diagnosis_lead_ii.pt`.

**Built-in samples:** `PTB-XL_lead_ii_normal.csv` and `PTB-XL_lead_ii_abnormal.csv` in `sample_data/timeseries/`. Each is a single Lead II ECG labeled Normal or Abnormal.

**Available explainers:** Gradient, Gradient × Input, SmoothGrad, VarGrad, Integrated Gradients, Grad-CAM, Guided Grad-CAM, LRP (Uniform Epsilon), LRP (Epsilon+), LRP (Epsilon-Gamma-Box), LRP (Alpha2-Beta1), RAP, LIME, and KernelSHAP.

**Evaluation metrics:** The four XAI properties use 0–1 scores, where higher is better. The raw metric and normalized score are retained.

- **Robustness — Max-Sensitivity:** Maximum relative attribution change over small input perturbations. Score: `1 / (1 + sensitivity)`.
- **Faithfulness — AbPC:** Area between MoRF and LeRF target-class probability curves as features are removed in attribution order. Score: `(AbPC + 1) / 2`.
- **Compactness — Complexity (Entropy):** Shannon entropy of normalized absolute attribution over all input samples. Score: `1 - entropy / log(N)`.
- **Correctness — MuFidelity:** Rank correlation between attribution sums for random feature subsets and the model output decrease when those subsets are removed. This measures contribution to the model output, not agreement with medical ground truth. Score: `(MuFidelity + 1) / 2`.
