# XAI Demo Platform

<img width="563" height="163" alt="image" src="https://github.com/user-attachments/assets/e07ecafa-5d7d-4827-ba5b-fc015625f3f7" />


An interactive **Explainable AI (XAI)** demo platform supporting **Image Classification**, **Text Classification**, and **Time-Series ECG Classification**.

The platform enables users to upload data, select pre-trained models and XAI explainers, visualize attribution maps, and compare explanation quality using multiple evaluation metrics.

---

## Features

### Supported Tasks

### Image Classification
- ResNet-50
- VGG-16
- DenseNet-121

All three are torchvision ImageNet-pretrained models.

### Text Classification
- BERT (ToxiGen) — less toxic / ambiguous / toxic

Fine-tuned locally on ToxiGen (ACL 2022) with `backend/scripts/train_toxigen.py`. The
three classes are the paper's own harm bands (<3, =3, >3 on the 1–5 annotator scale).

### Time-Series ECG Classification

Select **MOMENT** in the Time series demo to run the Lead II ECG classifier,
implemented as a 1D residual CNN. It takes ten seconds at 100 Hz (1,000 input values) and explains the
abnormal-versus-normal logit margin. The two bundled examples are correctly
classified records from the held-out test fold. The results show the five
strongest delineated intervals and per-waveform sums across the full record.
The sample waveforms are from PTB-XL and are distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Labels use the PTB-XL diagnostic superclasses. Normal requires NORM alone.
Abnormal requires a diagnostic superclass other than NORM. Records with mixed
normal/abnormal or missing diagnostic labels are excluded. Train on folds 1–8,
select and probability-calibrate on fold 9, and evaluate on fold 10.

Install the training dependencies `wfdb` and `neurokit2`, then run from the
repository root with the [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
waveforms and official `scp_statements.csv`:

```bash
python -m backend.scripts.train_ecg_diagnosis \
  --data-root /path/to/ptb-xl-1.0.3 \
  --statements /path/to/scp_statements.csv --epochs 22
python -m backend.scripts.train_ecg_diagnosis \
  --data-root /path/to/ptb-xl-1.0.3 \
  --statements /path/to/scp_statements.csv --epochs 28 --seed 71 \
  --ensemble-with models/timeseries/ptbxl_diagnosis.pt
```

For the single-lead demo, train with the separate Lead II checkpoint and
write its dashboard metrics:

```bash
python -m backend.scripts.train_ecg_diagnosis \
  --data-root /path/to/ptb-xl-1.0.3 \
  --statements /path/to/scp_statements.csv --univariate --epochs 24 \
  --dashboard-metrics frontend/src/data/ecg-diagnosis-lead-ii-metrics.json
```

The respective checkpoint files in the configured `timeseries/` model folder
are `ptbxl_diagnosis.pt` (12-lead) and `ptbxl_diagnosis_lead_ii.pt` (Lead II).
The two models use separate sample files and waveform annotations. Only the
Lead II model appears in the demo's model picker.

The 1D CAM methods retain both signs of the abnormal-minus-normal contrast.
Guided Grad-CAM gates gradients through GELU activations for each direction.
LRP and RAP operate on an equivalent signed model head. LIME and KernelSHAP
mask 250 ms time groups against the same smoothed ECG reference and distribute
each group coefficient across its samples.

#### ECG explanation evaluation

The ECG classifier evaluates each explainer at lead-by-time sample resolution.
Perturbations replace masked samples with a 250 ms moving-average reference.
The deletion and subset tests measure changes in the abnormal class probability.
The score cards display normalized XAI scores, with the top explainer’s
scores shown under Output. Test-set classifier metrics are saved separately.

| Property | Raw metric | Display score |
| --- | --- | --- |
| Robustness | Max-Sensitivity, the maximum relative L2 change over 8 perturbations with uniform noise bounded by 2% of each lead's standard deviation | `1 / (1 + sensitivity)` |
| Faithfulness | AbPC, the signed trapezoidal area of LeRF probability minus MoRF probability over 20 removal steps, ranked by signed attribution | `(AbPC + 1) / 2` |
| Compactness | Shannon entropy in nats over normalized absolute attribution values across all N samples | `1 - entropy / ln(N)` |
| Correctness | MuFidelity, Spearman correlation of signed attribution sums with probability drops over 150 random subsets masking 20% of features | `(MuFidelity + 1) / 2` |

Undefined values are stored as null and shown as n/a. Ranking uses the
weighted mean of the selected scores, with equal weights by default. An
unavailable score counts as zero, and explainers with no available selected
score remain unranked. Both values appear
in each result's `xai_metrics` and in `xai_metrics.json` in the job output
directory for the job's retention period.

### Custom Models
The image UI supports custom models. The REST API also provides model validation
and weight upload endpoints. The compatible explainers depend on the model.

---

## XAI Explainers

Image and text use **PnPXAI architecture detection** to determine available
explainers. The ECG classifier offers the gradient family and nine additional
methods adapted to the 1D ECG model.

| Task | Model | Explainers |
|---|---|---|
| Image | ResNet-50, VGG-16 | 11 — Gradient, Gradient×Input, SmoothGrad, VarGrad, IntegratedGradients, GradCAM, GuidedGradCAM, LRP (Uniform Epsilon), RAP, LIME, KernelSHAP |
| Image | DenseNet-121 | 9 — the above minus LRP and RAP |
| Text | BERT (ToxiGen) | 10 — gradient family + LRP (Uniform Epsilon) + LIME + KernelSHAP + Feature Ablation + Occlusion |
| Time-Series | Lead II ECG classifier | 14 — gradient family, Grad-CAM, Guided Grad-CAM, four LRP variants, RAP, LIME, and KernelSHAP |

"Gradient family" = Gradient, Gradient×Input, SmoothGrad, VarGrad, IntegratedGradients.

Detection can over-report: it recommends methods whose assumptions don't hold for the
concrete model. Those are filtered out per model/modality, verified by actually running
every sample × model × explainer combination:

- **Concatenating architectures break zennit's LRP** — DenseNet's dense blocks hit
  `size of tensor a (32) must match tensor b (96)`.
- **RAP** has no rule for `adaptive_avg_pool2d` (DenseNet).
- **Image shows one LRP variant only** — PnPXAI also recommends Epsilon+, Epsilon-γ-box
  and α2β1, but only Uniform Epsilon is exposed for image models.
- Text also includes token-level Feature Ablation and Occlusion on the BERT embedding
  wrapper. PnPXAI's other package explainers are not all text attribution methods:
  DeepLiftShap is convolution-only, LEAR generates counterfactuals, and the attention
  rollout methods are not part of `TextModality`'s supported explainer set. The three
  extra LRP rules exposed by `TextModality` returned non-finite values on the bundled
  BERT model, so they are omitted.

Text uses the model-detected list plus the two verified token-perturbation methods above.

### Evaluation Metrics
| Task | Metrics |
|---|---|
| Image | MuFidelity, AbPC, Sensitivity, Complexity |
| Text | AbPC, Sensitivity, Complexity |
| Time-Series | Robustness, Faithfulness, Compactness, Correctness |

Results are ranked by the weighted average of the enabled metrics.

### Hyperparameter Optimization (HPO)
- Image and text only: optionally tune each explainer's hyperparameters and attribution
  postprocessing (pooling + normalization) with Optuna before explaining
  (AbPC, 20 trials, seed 42)
- The UI shows an estimated run time first, from measured times in
  `backend/precomputed/hpo_timing.json`

### Visualization
- **Image**: Attribution heatmaps with side-by-side comparison
- **Text**: Token-level attribution highlighting + bar chart
- **Time-Series**: ECG waveforms with the five highest-attribution intervals highlighted
  and signed attribution totals by waveform type
  - Click a graph to zoom in around that point, scroll horizontally to pan, and
    click again to restore the full recording.
  - The best explainer appears alongside the input and classification output.
    Other explainers appear in a separate comparison panel.

### Data Handling
- Sample data with dataset info & source links
  - Image: `bird.jpg`, `cat.jpg`, `goldfish.JPEG`
  - Text: five ToxiGen statements, one per annotator harm level (`toxigen_l1` … `toxigen_l5`)
  - Time-Series: `ECG sample 1` and `ECG sample 2` (held-out Lead II ECG records)
- Drag-and-drop upload (images up to 10MB, other data files up to 100MB)

### Optimizer Page
- Hyperparameter optimization for XAI explainers
- History tracking with result comparison (last 5 runs)

## Tech Stack

- **Frontend**: Next.js 14 + React 18 + TypeScript + Tailwind CSS (Node 20)
- **Backend**: FastAPI + PyTorch + PnPXAI (Python 3.10, GPU recommended)
- **Time-Series Models**: 1D residual ECG classifiers trained on PTB-XL
- **Metrics**: PnPXAI evaluator for image and text, ECG-specific implementations for time series
- **HPO**: Optuna (via PnPXAI)

## Operating Model

The **backend** (FastAPI, Python) runs on a GPU machine; the **frontend** (Next.js, Node)
proxies every `/api/*` request to it via a rewrite in `frontend/next.config.js`.

```
frontend (Next.js) :3000  ──/api/*──►  backend (FastAPI/uvicorn) :8000
                                         ├── models/       model weights
                                         └── sample_data/  built-in samples
```

Ports: **frontend `:3000`**, **backend `:8000`**. If the backend runs elsewhere, point the
frontend at it with `BACKEND_URL` in `frontend/.env.local` (default `http://localhost:8000`).

## Quick Start

### 1. Backend

From the repo root:

```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Backend runs at http://localhost:8000. Model weights must be in `models/` first
(see [Model Storage](#model-storage)).

### 2. Frontend

```bash
cd frontend
npm install
npm run dev
```

App runs at http://localhost:3000

## Precomputed Sample Results (optional)

XAI results for the built-in sample data can be precomputed so `/explain` serves an
identical request instantly instead of recomputing:

```bash
python -m backend.scripts.precompute_samples [task ...] [--force]
```

- The default precomputes **image and text**. ECG classifier explanations are computed on demand.
- Image and text samples are precomputed **with HPO**, and the measured HPO times are
  written to `backend/precomputed/hpo_timing.json` (used for the HPO time estimate).
- Split across GPUs with one process per GPU: `CUDA_VISIBLE_DEVICES=2 … --shard 0/2`.

- Cache lives in `backend/precomputed/` and is **git-ignored** — regenerate after cloning.
- Matched by **file SHA-256 + model name**, so it only hits when the uploaded file is
  byte-identical to a sample. Everything else computes normally.
- **Self-invalidating**: each entry records `CACHE_VERSION` and a fingerprint of the
  model's weights. Swapping in a retrained/re-architected model makes stale entries
  recompute automatically — no manual clearing. Bump `CACHE_VERSION` in
  `backend/core/precompute_cache.py` when pipeline/rendering logic changes (weights are
  unchanged then, so the fingerprint can't catch it).
- Cached hits are revealed one explainer at a time (2s each) so progress still shows;
  set `PNPXAI_PRECOMPUTE_STEP_DELAY=0` to serve instantly.

## Compute Device (GPU)

Models and all inference/attribution tensors run on GPU when one is available.

- Resolution order (`backend/core/device.py`): **`$PNPXAI_DEVICE`** (e.g. `cuda`, `cuda:1`,
  `cpu`) → else `cuda` if available → else `cpu`.
- Models are moved to the device on load; the pipeline moves inputs/targets to the
  *model's own* device, so everything stays consistent.
- Force CPU with `PNPXAI_DEVICE=cpu` (useful for debugging).

### VRAM release when idle

Models are **offloaded back to CPU as soon as the last in-flight job finishes**, so an
idle server holds no model VRAM. A job counter guards this — concurrent jobs never have
their models pulled out from under them.

The model objects stay cached in the task handlers, so the next job only pays a
host→device copy (no re-download or re-instantiation). Measured on VGG-16:

| | torch allocated | model device |
|---|---|---|
| after GPU load | 554.7 MB | `cuda:0` |
| after offload | **0 MB** | `cpu` |

A residual ~160–230 MiB stays in `nvidia-smi` while the server runs — that's PyTorch's
**CUDA context**, which cannot be freed without exiting the process. All model memory is
returned.

Set `PNPXAI_KEEP_ON_GPU=1` to disable offloading (lowest latency, holds VRAM).

Verify it's actually on GPU:
```bash
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
```

> GPU matters a lot here: Integrated Gradients on ResNet-50 measured **11.4s on CPU vs
> 0.067s on GPU (~170×)**. If `torch.cuda.is_available()` is False (e.g. a CPU-only torch
> build or a missing driver), it silently falls back to CPU.

## Model Storage

Model weights are stored in a project directory instead of the `~/.cache` default.

- **Location**: `$PNPXAI_MODEL_DIR`, else `<repo>/models`. Resolved by
  `backend/core/model_paths.py`.
- **Layout**:

  ```
  models/
    image/resnet50.pth, vgg16.pth, densenet121.pth   (torchvision state_dicts)
    text/toxigen-bert/                               (transformers save_pretrained)
    timeseries/ptbxl_diagnosis_lead_ii.pt, ptbxl_diagnosis.pt
  ```

- **Populate**:
  - Image: `python -m backend.scripts.download_models --only image`
  - Text: `python -m backend.scripts.train_toxigen` — the model is fine-tuned here and
    exists on no hub. (`download_models --only text` fetches `hatexplain-bert`, a retired
    preset kept only as the baseline for `backend/scripts/eval_toxigen.py`.)
  - Time-Series: train the ECG checkpoints using the commands under
    [Time-Series ECG Classification](#time-series-ecg-classification).
- **Loading**: missing text or ECG checkpoints produce an error naming the
  missing path. Image models fall back to torchvision when absent.
- Weights are git-ignored (`models/.gitignore`); repopulate on a new deployment.

## Architecture

```
User
 │
 ├── Upload Data
 │
 ├── Select Model
 │
 ├── Select Explainers
 │
 ▼
Frontend (Next.js)
 │
 ▼
FastAPI Backend
 │
 ├── Load Model
 ├── Prediction
 ├── Attribution
 ├── Evaluation Metrics
 └── Visualization
 │
 ▼
Frontend Visualization
```

---

# REST API

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/api/tasks` | Supported tasks |
| GET | `/api/models` | Supported models |
| GET | `/api/explainers` | Supported explainers (detected per model) |
| GET | `/api/recommend` | Detected architectures + recommended explainers |
| GET | `/api/samples/{task}` | Sample data list |
| GET | `/api/samples/{task}/{filename}` | Sample data file |
| GET | `/api/validate-model` | Validate a HuggingFace model ID (or checkpoint URL for time-series) |
| POST | `/api/upload-model` | Upload model weights |
| GET | `/api/hpo/estimate` | Estimated HPO run time |
| POST | `/api/explain` | Run explanation (async job) |
| GET | `/api/jobs/{id}` | Job status |
| POST | `/api/jobs/{id}/cancel` | Cancel a job |
| GET | `/api/jobs/{id}/visualizations/{name}` | Visualization |
| GET | `/api/jobs/{id}/original/{name}` | Original input data (image / text / CSV) |
| POST | `/api/detect-rank` | Start explainer detection + ranking job |
| GET | `/api/detect-rank/{id}` | Detection + ranking job status |
| GET | `/api/optimizer/params/{explainer}` | Tunable parameters of an explainer |
| POST | `/api/optimizer/optimize` | Hyperparameter optimization |
| POST | `/api/optimizer/custom` | Run with custom parameters |
| GET | `/api/optimizer/history` | Optimizer history |
| GET / DELETE | `/api/optimizer/history/{id}` | Get / delete a history record |
| POST | `/api/optimizer/history/{id}/custom` | Re-run a history record with custom parameters |

---

# Project Structure

```
backend/
    api/          REST routes + schemas
    core/         pipeline, explainer detection, HPO, jobs, precompute cache
    models/       model architectures, including the ECG classifiers
    tasks/        per-task handlers (image, text, timeseries)
    renderers/    heatmap / token / time-series rendering
    optimizer/    Optimizer page service
    scripts/      model download, ToxiGen and ECG training, sample precompute
    tests/

frontend/
    src/app/         pages (main, /optimizer)
    src/components/
    src/hooks/
    src/lib/         API client, types
    public/

models/

sample_data/
```

---

# Notes

- Keep `setuptools<81`: newer setuptools removes `pkg_resources`, which breaks the
  librosa → transformers audio import chain.
- LIME and KernelSHAP are slower (~20-30s) due to the perturbation-based approach.
- LRP explainers use deep-copied models to prevent state corruption.
