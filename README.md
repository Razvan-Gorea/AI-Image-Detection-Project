# AI Image Detection Pipeline

A multi-phase machine learning pipeline that classifies images as **Real** or **AI-Generated**. It combines 81 hand-crafted signal-processing features with deep CNN embeddings (EfficientNet-B3), fusing both branches through an MLP head for a final prediction.

---

## Table of Contents

1. [Overview](#overview)
2. [Requirements](#requirements)
3. [Google Drive Setup](#google-drive-setup)
4. [Dataset Structure](#dataset-structure)
5. [Running the Notebook](#running-the-notebook)
6. [Pipeline Phases](#pipeline-phases)
7. [Saved Artefacts](#saved-artefacts)
8. [Inference](#inference)
9. [Session Restart Recovery](#session-restart-recovery)
10. [Testing](#testing)

---

## Overview

The pipeline is built to run in **Google Colab** and reads/writes all data from **Google Drive**. It processes four AI-generator datasets (DALL-E 3, GLIDE, Imagen, Stable Diffusion), each containing real and AI-generated image pairs, and trains a two-branch fusion classifier:

```
Branch 1 — Handcrafted features (81) → XGBoost → probability
Branch 2 — EfficientNet-B3 embeddings → PCA (100 components) → CNN vector

[XGBoost prob (1) + PCA CNN (100)] → StandardScaler → MLP Fusion Head → Real / AI-Generated
```

---

## Requirements

### Platform

Google Colab is required. The notebook uses `google.colab`, `/content/drive/`, and Colab's local SSD (`/content/`) — it will not run directly on a local machine without significant modification.

- **Runtime type**: GPU (T4 or better recommended)
  - Runtime → Change runtime type → T4 GPU

### Python Packages

Most packages come pre-installed on Colab. Install the missing ones by running this cell **before anything else**:

```python
!pip install PyWavelets xgboost scikit-image datasets
```

Full dependency list:

| Package | Purpose |
|---|---|
| `Pillow` | Image loading and preprocessing |
| `opencv-python` (`cv2`) | Edge detection, image ops |
| `numpy` / `scipy` | Numerical computing, FFT, DCT |
| `scikit-image` (`skimage`) | LBP texture features, GLCM |
| `PyWavelets` (`pywt`) | Wavelet transforms (noise residual) |
| `torch` / `torchvision` | EfficientNet-B3 CNN, MLP training |
| `xgboost` | Handcrafted feature classifier |
| `scikit-learn` | PCA, StandardScaler, metrics |
| `joblib` | Model serialisation |
| `pandas` / `matplotlib` | Data handling and plots |
| `tqdm` | Progress bars |
| `datasets` | HuggingFace datasets (Phase 7 testing) |

---

## Google Drive Setup

### Step 1 — Upload the notebook

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. **File → Upload notebook** → select `AI_Image_Detection_Pipeline.ipynb`

### Step 2 — Create the Drive folder

All data must live at this exact path in your Google Drive:

```
MyDrive/AI Image Detection Project/DeepGuardDB Collection/
```

The notebook hardcodes this path as:

```python
DATASET_ROOT = '/content/drive/MyDrive/AI Image Detection Project/DeepGuardDB Collection'
```

Do not rename the folder or change the path without also updating `DATASET_ROOT` in the notebook.

---

## Dataset Structure

Build this folder layout inside `DeepGuardDB Collection/`:

```
DeepGuardDB Collection/
├── DALLE_dataset/
│   ├── REAL/          ← real photographs (.jpg, .jpeg, .png, .webp, .bmp)
│   └── FAKE/          ← DALL-E 3 generated images
├── GLIDE_dataset/
│   ├── REAL/
│   └── FAKE/
├── IMAGEN_dataset/
│   ├── REAL/
│   └── FAKE/
├── SD_dataset/
│   ├── REAL/
│   └── FAKE/
├── json_files/
│   ├── dalle3_json.json
│   ├── glide_json.json
│   ├── imagen_json.json
│   └── sd_json.json
├── splits/              ← created automatically by Phase 1
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── features/            ← created automatically by Phases 2–5
├── plots/               ← created automatically by Phase 5
└── robustness_results/  ← must be created manually before Phase 7
```

### JSON File Format

Each JSON file in `json_files/` maps image filenames to metadata. The notebook expects a list of entries that reference filenames present in the corresponding `REAL/` and `FAKE/` folders. The JSON-to-folder mapping is:

| JSON file | Dataset folder |
|---|---|
| `dalle3_json.json` | `DALLE_dataset/` |
| `glide_json.json` | `GLIDE_dataset/` |
| `imagen_json.json` | `IMAGEN_dataset/` |
| `sd_json.json` | `SD_dataset/` |

### Train / Val / Test Split

The split is created automatically (Phase 1, Cell 25) using a **70 / 15 / 15** ratio with `random_seed=42`. The resulting CSVs are saved to `splits/` on Drive.

---

## Running the Notebook

### Quick-start checklist

- [ ] Notebook open in Google Colab with a GPU runtime
- [ ] Drive folder structure created with images in place
- [ ] `!pip install PyWavelets xgboost scikit-image datasets` run first
- [ ] Cell 2 (Drive mount) authorised and showing `Mounted at /content/drive`
- [ ] Cell 3 confirms `Dataset root found`

### Cell execution order

Run all cells **top to bottom in order**. Each phase depends on artefacts produced by the previous one. Do not skip phases on a first run.

---

## Pipeline Phases

### Phase 1 — Data Preparation

| Cell | What it does |
|---|---|
| Mount Drive | Authorises and mounts Google Drive at `/content/drive` |
| Class imbalance check | Counts REAL vs FAKE images per generator folder |
| JSON preview | Verifies metadata files are readable |
| Dimension check | Reports all unique image resolutions found |
| Resolution normalisation | Centre-crops and resizes all images to **512×512** in-place using Lanczos interpolation; saves a log to `preprocessing_log.csv`; skips images already at 512×512 |
| Discard near-miss images | Removes images that are close to but not exactly 512×512 after normalisation |
| Metadata stripping | Removes EXIF and other embedded metadata from all images |
| Grayscale / Cb/Cr channels | Generates Y, Cb, Cr channel variants used by feature extractors |
| JSON audit | Validates that every entry in each JSON file has a matching image on disk |
| Train/val/test split | Creates `splits/train.csv`, `splits/val.csv`, `splits/test.csv` (70/15/15) |

### Phase 2 — Handcrafted Feature Extraction

All features are extracted per image across Y, Cb, and Cr channels and saved to CSV files in `features/`.

| Feature group | Dimensions | Description |
|---|---|---|
| FFT Frequency Analysis | 6 | Energy ratio and spectral peaks per channel |
| Noise Residual | 12 | Mean, variance, skewness, kurtosis per channel |
| LBP Texture | 30 | Local Binary Pattern histogram bins per channel |
| DCT Block Statistics | 15 | AC energy, high-freq energy, block variance, DC std per channel |
| Saturation Distribution (HSV) | 6 | Mean, variance, skewness, kurtosis, low/high ratio |

### Phase 3 — Semantic & Physical Constraint Extraction

| Feature group | Dimensions | Description |
|---|---|---|
| Edge Detection (Canny) | 2 | Edge density and edge continuity |
| Global Smoothness | 1 | Gradient magnitude |
| Glint / Reflection Check | 1 | Presence of specular highlights |
| Face Detection | 1 | Whether a face is detected |

**Total handcrafted features: 81**

### Phase 4 — Deep Feature Extraction (CNN)

- Copies the full dataset from Google Drive to Colab's local SSD (`/content/DeepGuardDB`) for faster I/O
- Fine-tunes **EfficientNet-B3** on the training split
- Extracts 1,536-dimensional embeddings from the penultimate layer for every image in train/val/test
- Saves embeddings to `features/` as CSV files
- Saved model weights: `features/efficientnet_b3_finetuned.pth`

### Phase 5 — Feature Assembly & Classification

#### Merge
Concatenates handcrafted feature CSVs into a single feature matrix per split.

#### PCA
Reduces the 1,536-dim CNN embeddings to **100 principal components** (retaining 93.06% of variance). Saved as `features/pca_embeddings.joblib`.

#### NaN Imputation
Fills any missing feature values before training.

#### XGBoost Training
Trains an XGBoost classifier on the 81 handcrafted features. Outputs a probability score (0.0–1.0) per image. Saved as `features/xgboost_model.joblib`.

#### MLP Fusion Head
Trains a small neural network that combines both branches:

```
Input (101) → Linear(256) → BatchNorm → ReLU → Dropout(0.3)
           → Linear(128) → BatchNorm → ReLU → Dropout(0.3)
           → Linear(64)  → BatchNorm → ReLU → Dropout(0.2)
           → Linear(2)   → Softmax
```

- **Input**: XGBoost probability (1) + PCA CNN components (100) = 101 features
- **Optimiser**: Adam (lr=1e-3), **Scheduler**: CosineAnnealingLR
- **Epochs**: 50, **Batch size**: 256
- Best model checkpoint saved by validation AUC
- Saved as `features/mlp_fusion.pth` and `features/mlp_scaler.joblib`

### Phase 6 — Inference Pipeline

Assembles all saved artefacts into a single `predict()` function that accepts a PIL image and returns:

```python
{
    'prediction': 'AI-Generated' | 'Real',
    'prob_ai': float,       # 0.0–1.0
    ...                     # optional details
}
```

Full inference flow per image:
```
New Image
  → FFT + Noise Residual + LBP + GLCM + Semantic + DCT + Saturation  (81 features)
  → XGBoost → probability (1)
  → EfficientNet-B3 → 1,536-dim → PCA → 100 components
  → [prob + components] → StandardScaler → MLP → prediction
```

### Phase 7 — Testing

Evaluates the pipeline against the **Nano Banana** dataset from HuggingFace (`bitmind/nano-banana`), a cross-generator benchmark of 2,000 AI-generated images not seen during training. Reports fake recall, mean confidence, and misclassification count. Results saved to `robustness_results/`. **This folder is not created automatically** — create it in your Drive before running Phase 7, or add `os.makedirs(RESULTS_FOLDER, exist_ok=True)` to Cell 80.

---

## Saved Artefacts

After a full training run, the following folders and files will be written to Drive:

**`features/`** (Phases 2–5):

| File | Phase | Purpose |
|---|---|---|
| `efficientnet_b3_finetuned.pth` | 4 | CNN feature extractor weights |
| `pca_embeddings.joblib` | 5 | PCA model (1,536 → 100 dims) |
| `xgboost_model.joblib` | 5 | XGBoost handcrafted classifier |
| `mlp_fusion.pth` | 5 | MLP fusion head weights |
| `mlp_scaler.joblib` | 5 | StandardScaler for MLP inputs |
| `train_merged_pca.csv` | 5 | PCA-reduced CNN embeddings (train) |
| `val_merged_pca.csv` | 5 | PCA-reduced CNN embeddings (val) |
| `test_merged_pca.csv` | 5 | PCA-reduced CNN embeddings (test) |
| `train_xgb_probs.csv` | 5 | XGBoost output probabilities (train) |
| `val_xgb_probs.csv` | 5 | XGBoost output probabilities (val) |
| `test_xgb_probs.csv` | 5 | XGBoost output probabilities (test) |
| `mlp_training_history.csv` | 5 | Loss/AUC per epoch |
| `preprocessing_log.csv` | 1 | Record of all resizing operations |

**`plots/`** (Phase 5):

| File | Purpose |
|---|---|
| `mlp_learning_curves.png` | Train/val loss and AUC over epochs |
| `feature_importance_top20.png` | Top 20 XGBoost feature importances |
| `feature_importance_groups.png` | Feature importance grouped by category |

**`robustness_results/`** (Phase 7, must be created manually):

| File | Purpose |
|---|---|
| `cross_generator_nano_banana.csv` | Per-image predictions on the Nano Banana test set |
| `cross_generator_nano_banana_summary.csv` | Aggregate metrics (recall, confidence, error counts) |

---

## Inference

Once Phase 6 has been run in the session (loading all artefacts into memory), call `predict()` on any PIL image:

```python
from PIL import Image

img = Image.open('my_image.jpg').convert('RGB')
result = predict(img, return_details=True)

print(result['prediction'])   # 'Real' or 'AI-Generated'
print(result['prob_ai'])      # e.g. 0.9731
```

All model components are frozen at inference time — no retraining occurs.

---

## Session Restart Recovery

Colab sessions disconnect after inactivity. If your session restarts **after Phase 3 but before finishing Phase 5**, Drive I/O becomes the bottleneck. Run the **Session Restart Recovery cell** (Cell 75) to re-copy the dataset from Drive to local SSD before continuing:

```python
# Only run this if the session restarted mid-pipeline
# It re-copies images to /content/DeepGuardDB for fast local access
```

After running it, re-mount Drive and re-run any cells that set in-memory variables (`DATASET_ROOT`, model objects, scalers, etc.) before continuing from where you left off.

---

## Notes

- All image preprocessing is done **in-place** on Drive — back up your dataset before running Phase 1 for the first time.
- The CNN training cell (Phase 4) copies data to local SSD first. Ensure you have sufficient Colab disk quota (~15 GB free recommended for a full dataset run).
- The `splits/` folder is only created once. If you re-run the split cell it will overwrite existing CSVs, changing which images are in train/val/test.
