# AI-Powered Medical Image Analysis

**Developed by Mohammad Tashfeen**

An end-to-end computer vision, deep-learning, and full-stack web application demonstrating **Chest X-Ray Classification (`NORMAL` vs `PNEUMONIA`)** using public, de-identified research data (Kermany et al., 2018, **CC BY 4.0**), strict patient-level leakage auditing, genuine **TensorFlow/Keras** models (**Custom Grayscale CNN** and **MobileNetV2 Transfer Learning**), **Grad-CAM** visual explainability, a validated **Flask REST API**, and a responsive PACS-inspired web application with **Guest Access**.

**Hosted demonstration:** [Open the live Project 4 application](https://ai-powered-medical-image-analysis-vt5n.onrender.com). The current deployment uses a single Render Free instance; it can spin down after inactivity and may take about a minute to wake. The hosted demo uses a local SQLite database on an ephemeral filesystem, so guest sessions, user accounts, and prediction history are demonstration data and may be cleared on a restart, spin-down, or redeploy. See [deployment and operating limits](docs/DEPLOYMENT_GUIDE.md).

> **Medical Safety Disclaimer:** Educational AI demonstration only. This model is not a medical diagnostic tool and must not be used to make medical decisions. Results are generated from a public research dataset and require independent clinical evaluation. Consult a qualified healthcare professional for medical concerns.

---

## Table of Contents

1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Objectives & Scope](#2-objectives--scope)
3. [Technology Stack](#3-technology-stack)
4. [Dataset Source, License & Integrity Audit](#4-dataset-source-license--integrity-audit)
5. [Architecture & Data Flow](#5-architecture--data-flow)
6. [Image Preprocessing & Augmentation](#6-image-preprocessing--augmentation)
7. [Model Comparison & Verified Evaluation Results](#7-model-comparison--verified-evaluation-results)
8. [Explainability (Grad-CAM) & Safety Limits](#8-explainability-grad-cam--safety-limits)
9. [Flask REST API Reference](#9-flask-rest-api-reference)
10. [Quick Start (Windows & Linux/macOS)](#10-quick-start)
11. [Guest Access & Authentication Status](#11-guest-access--authentication-status)
12. [Application Screenshots](#12-application-screenshots)
13. [Testing Summary](#13-testing-summary)
14. [Privacy, Limitations & Future Work](#14-privacy-limitations--future-work)
15. [Folder Structure & Developer Info](#15-folder-structure--developer-info)

---

## 1. Project Overview & Problem Statement

Medical imaging generates large numbers of radiographs that require careful interpretation by trained specialists. Manual review is time-consuming and subject to visual variability. This project demonstrates how deep learning can learn visual patterns from labeled public research datasets to support educational exploration of automated image classification.

**Primary classification task:** Binary chest X-ray classification — **`NORMAL` (0) vs `PNEUMONIA` (1)**.

While the project specification mentions X-rays, brain MRI, and CT scans as motivating healthcare domains, this implementation intentionally focuses on a single well-scoped, reproducible task (**pediatric AP chest radiographs**) rather than claiming to detect all diseases.

---

## 2. Objectives & Scope

- Audit and validate a legitimate public medical-image dataset with duplicate and patient-ID overlap checks.
- Implement a shared **OpenCV / NumPy** preprocessing pipeline consistent across training and inference.
- Train and evaluate both a **Custom Grayscale CNN (256×256×1)** baseline and **MobileNetV2 Transfer Learning (224×224×3)**.
- Measure clinically relevant metrics on a **strictly held-out test set** (`n = 624`): Accuracy, Precision, Sensitivity (Recall), Specificity, NPV, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrix.
- Provide **Grad-CAM** attention visualizations with honest explanation limitations.
- Deploy real inference through a **Flask API** integrated into a complete responsive website with **virtual hospital-free simulation**.

---

## 3. Technology Stack

| Layer | Technologies Used |
|---|---|
| **Deep Learning** | TensorFlow 2.22.0 (`tensorflow-cpu`), Keras 3.16.0, Custom CNN, MobileNetV2 (ImageNet backbone) |
| **Image Processing** | OpenCV (`cv2`) 4.11, NumPy 2.3.5, Pillow 13.0, `imagehash` (pHash) |
| **Evaluation & Charts** | scikit-learn 1.6.1, Matplotlib 3.11.2, Grad-CAM (`tf.GradientTape`) |
| **Backend & API** | Flask 3.1.3, Flask-CORS, SQLite, Werkzeug password hashing |
| **Frontend Website** | Modular ES6 SPA, CSS3 Clinical UI, Dark PACS-style viewport, Dependency-free Canvas charts |
| **QA & Deliverables** | `pytest` 9.0, Playwright + Chromium (live screenshot capture), `python-pptx` |

---

## 4. Dataset Source, License & Integrity Audit

- **Dataset:** *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification* — Chest X-Ray subset (**Kermany, Zhang & Goldbaum, 2018**, *Cell*)
- **Original Record:** [Mendeley Data V2 (`doi:10.17632/rscbjbr9sj.2`)](https://data.mendeley.com/datasets/rscbjbr9sj/2)
- **Public Mirror Used:** [`hf-vision/chest-xray-pneumonia`](https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia)
- **License:** **CC BY 4.0** (Attribution 4.0 International)
- **Modality:** Anterior-Posterior (AP) pediatric chest radiographs (ages 1–5), Guangzhou Women and Children's Medical Center
- **Download Date:** 2026-12-17

### Automated Integrity & Leakage Audit Findings

| Check | Result |
|---|---|
| Total images audited (train + official val + test) | **5,856** (`5,216` train, `16` off. val, `624` test) |
| Missing or corrupted files | **0** missing, **0** corrupted |
| Label vs filename consistency mismatches | **0** |
| Intra-train exact SHA-256 duplicates removed | **26** |
| Train–test exact SHA-256 overlap | **0** |
| Train–test identical perceptual hash (`pHash`) matches | **0** |
| Scoped patient-ID overlaps (`train` vs `test`) conservatively excluded from training | **170** tokens (`457` images + `22` unique dup hashes in mitigation total) |
| Final split used (after mitigation) | `train_sub`: **4,024** (`1,139` Normal, `2,885` Pneumonia) · `val_sub`: **713** (`201` Normal, `512` Pneumonia) · `test` (held-out): **624** (`234` Normal, `390` Pneumonia) |
| Verified `train_sub` ↔ `val_sub` overlap | **0** patient-ID overlap · **0** exact SHA-256 overlap |

> **Why we did not use the official `val` folder for tuning:** The official `validation` split contains only **16 images** (8 Normal, 8 Pneumonia), which is statistically insufficient for early stopping, learning-rate scheduling, or threshold selection. We created a deterministic **patient-grouped 85/15 split** from the de-duplicated official training pool while keeping the official **624-image `test` split strictly untouched**.

See `docs/DATASET_DOCUMENTATION.md` and `reports/dataset_inspection_report.json` for full details.

---

## 5. Architecture & Data Flow

```text
Public Dataset (Kermany CC BY 4.0)
        │
        ▼
scripts/download_dataset.py ──► scripts/prepare_and_inspect_dataset.py
                                (Decode, SHA-256, pHash, Patient-ID Grouping, 256×256 cache)
        │
        ▼
src/preprocessing/preprocessor.py (Shared Train & Inference Pipeline)
  ├─ Custom CNN:    Grayscale -> 256×256×1 -> [0.0, 1.0] + Train-only augmentation
  └─ MobileNetV2:   Grayscale -> 224×224×3 -> [-1.0, 1.0] (RGB channel replication)
        │
        ▼
Model Training & Evaluation (src/models/, scripts/train_*.py, scripts/evaluate_and_compare.py)
  ├─ models/mobilenetv2_224.keras   (9.81 MB, Selected Production Model)
  ├─ models/custom_cnn_256.keras    (1.29 MB, Baseline Model)
  └─ models/active_model_metadata.json + outputs/metrics/*.json + outputs/charts/*.png
        │
        ▼
src/prediction/engine.py + src/explainability/gradcam.py + src/image_validation/validator.py
        │
        ▼
backend/app.py (Flask REST API + SQLite DB) ◄──► frontend/ (Responsive SPA + PACS Viewport)
```

---

## 6. Image Preprocessing & Augmentation

- **File Validation (`src/image_validation/validator.py`):** Checks non-empty payload, 10 MB upper bound, extension, **magic-byte signatures** (JPEG/PNG), full Pillow integrity decode, dimension bounds (`32–8192 px`), OpenCV grayscale decode, and zero-contrast blank rejection. Color images trigger an explicit out-of-domain warning.
- **Resizing:** `cv2.INTER_AREA` when downscaling (reduces aliasing), `cv2.INTER_LINEAR` when upscaling.
- **Conservative Training-Only Augmentation:** Rotation `±8°`, shift `±6%`, zoom `±8%`, brightness jitter `±8%`. **Horizontal flip is intentionally disabled** because AP chest radiographs have asymmetric anatomy (cardiac silhouette on left, liver dome on right). Validation and test sets are **never augmented**.

---

## 7. Model Comparison & Verified Evaluation Results

Three approaches from the specification were evaluated:

1. **Option A — Custom Grayscale CNN (`256×256×1`):** **Implemented, Trained & Evaluated.** 4 `Conv2D-BN-MaxPool` blocks (stride-2 stem) + `GAP` + `Dense(64)` + `Dropout(0.4)` + `Sigmoid` (`106,433` params, `1.29 MB`).
2. **Option B/C — MobileNetV2 Transfer Learning (`224×224×3`):** **Implemented, Trained, Evaluated & Selected.** Frozen ImageNet backbone (`2,257,984` params) + `GAP` + `Dense(128)` + `Dropout(0.35)` + `Sigmoid` (`9.81 MB`). Verified exact bit-for-bit numerical equivalence (`0.00e+00` max abs diff) between cached-feature head training and the saved end-to-end `.keras` model.
3. **Option B — ResNet50 Transfer Learning:** **Assessed for compatibility only (NOT trained).** Deferred due to its ~23.6M backbone parameters (~98 MB weights) to keep safe memory headroom on 2-vCPU / 1.9 GiB RAM CPU-only hardware.

### Strictly Held-Out Official Test Set (`n = 624`: `234 NORMAL`, `390 PNEUMONIA`)

| Metric | MobileNetV2 (val-tuned thr=`0.555`) | MobileNetV2 (`thr=0.50`) | Custom CNN (val-tuned thr=`0.260`) | Custom CNN (`thr=0.50`) |
|---|---|---|---|---|
| **Accuracy** | **83.17%** | 82.05% | 75.96% | 81.89% |
| **Precision** | **78.90%** | 77.80% | 72.39% | 77.98% |
| **Sensitivity (Recall)** | **99.74%** | 99.74% | 99.49% | 98.97% |
| **Specificity (TNR)** | **55.56%** | 52.56% | 36.75% | 53.42% |
| **F1-Score** | **0.8811** | 0.8742 | 0.8380 | 0.8723 |
| **ROC-AUC** | **0.9599** | 0.9599 | 0.9458 | 0.9458 |
| **PR-AUC** | **0.9728** | 0.9728 | 0.9506 | 0.9506 |
| **Confusion Matrix (TN / FP / FN / TP)** | **130 / 104 / 1 / 389** | 123 / 111 / 1 / 389 | 86 / 148 / 2 / 388 | 125 / 109 / 4 / 386 |
| **Validation ROC-AUC (`val_sub`, n=713)** | **0.9961** | — | 0.9941 | — |
| **Saved Model Size / CPU Forward Pass** | 9.81 MB / ~90 ms | — | **1.29 MB / ~54 ms** | — |

### Clinical Error Analysis & Distribution Shift

- **False Negatives (`FN = 1` for MobileNetV2):** Potentially serious in screening contexts because missed pneumonia patterns could delay clinical review.
- **False Positives (`FP = 104` for MobileNetV2):** High false-positive rate reflects the well-documented **Kermany-2018 train-to-test distribution shift** and training class imbalance (~72% Pneumonia). On validation (`val_sub`), specificity was **97.51%**; on the shifted official test set it dropped to **55.56%**. This demonstrates why raw validation accuracy alone is never sufficient for medical AI deployment.

---

## 8. Explainability (Grad-CAM) & Safety Limits

Both models support **Grad-CAM** (`src/explainability/gradcam.py`):
- **MobileNetV2:** Nested backbone `out_relu` (`7×7` spatial map), upsampled smoothly to `256×256` with Jet colormap overlay (`α=0.42`).
- **Custom CNN:** `gradcam_conv_layer` (`16×16` spatial map).

**Important observation from actual runs:** On sample `SAMPLE_PNEUMONIA_01.jpg`, Grad-CAM highlights mediastinal/lung regions *as well as* high contrast near the radiographic `"R"` marker / shoulder edge. This illustrates why heatmaps indicate **relative model sensitivity only** and must **never** be interpreted as proof of disease or clinically validated localization.

---

## 9. Flask REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/health` or `/api/health` | `GET` | Service status, active model key, file availability (`200` or `503`) |
| `/model-info` or `/api/model-info` | `GET` | Loaded model metadata, preprocessing method, class mapping, threshold |
| `/metrics` or `/api/metrics` | `GET` | Full validation, test, and training-epoch history (`?model_key=...`) |
| `/predict` or `/api/predict` | `POST` | Accepts multipart `image` file OR JSON `{"sample_id": "..."}` |
| `/api/comparison` | `GET` | Model comparison metrics, ledger & selection rationale |
| `/api/dataset-info` | `GET` | Full integrity & leakage audit JSON |
| `/api/samples` | `GET` | Lists 20 anonymized public test-split demo radiographs |
| `/api/preprocess-preview` | `POST` | Returns resizing, grayscale, normalization & histogram preview |
| `/api/auth/*` | `GET/POST/PUT` | Signup, login, local demo verify, guest (`Mohammad Tashfeen`), profile, settings |
| `/api/history` & `/api/reports/*` | `GET/POST/DELETE` | Anonymized session prediction history & printable HTML/JSON report export |

Example request:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -F "image=@data/sample/PNEUMONIA/SAMPLE_PNEUMONIA_01.jpg" \
  -F "model_key=mobilenetv2_224"
```

---

## 10. Quick Start

### Windows (One-Click Launcher)
1. Double-click **`START_APPLICATION.bat`**.
2. The script automatically detects Python 3.12+, creates `.venv`, installs dependencies if needed, sets `TF_ENABLE_ONEDNN_OPTS=0`, starts the Flask server at `http://127.0.0.1:5000`, and opens your browser.
3. Click **`Continue as Guest`** (enters as **`Mohammad Tashfeen`**).
4. Run **`STOP_APPLICATION.bat`** (or press `Ctrl+C`) to stop.

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export TF_ENABLE_ONEDNN_OPTS=0
python3 main.py
# Open http://127.0.0.1:5000
```

### Reproducing Dataset Download & Model Training (Optional — trained models already included!)
```bash
python3 scripts/download_dataset.py
python3 scripts/prepare_and_inspect_dataset.py
python3 scripts/train_mobilenetv2.py
python3 scripts/train_custom_cnn.py
python3 scripts/evaluate_and_compare.py
```

---

## 11. Guest Access & Authentication Status

- **Continue as Guest:** Fully working with display name **`Mohammad Tashfeen`**. Grants full access to Dashboard, Sample Library, Upload, Preprocessing, Prediction, Grad-CAM, Evaluation, Model Comparison, History, and Reports.
- **Email/Password Signup & Login:** Fully working locally using SQLite and salted Werkzeug password hashing, with `HttpOnly`, `SameSite=Lax` session cookies.
- **Google OAuth 2.0:** **Not configured in local demo** (no Google credentials provided). Set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, and `GOOGLE_REDIRECT_URI` in `.env` to enable live OAuth.
- **Email Verification:** **Local demo fallback active** when SMTP credentials are unset. No real emails are sent; a clearly labeled local verification token is displayed inside the app to test the flow honestly.

---

## 12. Application Screenshots

All screenshots in `screenshots/` were captured automatically via Playwright from the real running Flask application (zero mockups, zero console errors, zero failed requests):

- `01_Homepage.png` — Public landing page with **`Developed by Mohammad Tashfeen`** header & hero credit
- `02_Login.png`, `03_Signup.png`, `04_Guest_Access.png` — Complete auth & guest entry screens
- `05b_Dashboard_With_Activity.png` — Main dashboard with real KPIs, Canvas split chart & session log
- `06_Dataset_Overview.png` — Integrity & patient-ID leakage audit dashboard
- `07_Image_Upload.png`, `08_Image_Preview.png` — Drag-and-drop upload & 20-scan public sample library
- `09_Preprocessing.png` — Live 256×256 grayscale, normalization, CLAHE preview & histogram
- `15_Prediction_Result.png` — Live MobileNetV2 prediction (`p=1.0000`) with Grad-CAM overlay
- `16_Confusion_Matrix.png` — Interactive confusion matrix, curves & misclassified test examples
- `13_Model_Comparison.png` — Head-to-head comparison & threshold-shift discussion
- `18_Grad_CAM.png` — Explainability explorer with safety limitations
- `19_Reports.png`, `20_Profile.png`, `21_Settings.png`, `22_Prediction_History.png` — Account & records views
- `23_Mobile_Homepage.png` — Responsive 390px mobile layout

---

## 13. Testing Summary

Run automated tests anytime:
```bash
python3 -m pytest -v tests/test_suite.py
```
Latest result: **`18 passed, 0 failed`** (`reports/pytest_report.txt`), plus Playwright live browser check with **0 console errors and 0 failed HTTP requests** (`reports/browser_test_report.json`). See `docs/TEST_REPORT.md` for full evidence.

---

## 14. Privacy, Limitations & Future Work

- **Privacy:** Uploaded image bytes are processed strictly in memory and immediately discarded. Only anonymized prediction metadata is logged. Zero real patient identifiers or hospital systems are used.
- **Limitations:** Single-center pediatric cohort (ages 1–5), binary Normal/Pneumonia scope only, train-to-test contrast shift causing elevated false positives on `test`, no multi-hospital external validation, and no regulatory clearance.
- **Future Work:** External validation on multi-center datasets (e.g., NIH ChestX-ray14 / CheXpert), probability calibration (temperature/Platt scaling), lung-field segmentation preprocessing to reduce radiographic marker shortcuts, bacterial vs viral 3-class classification, and cloud WSGI deployment with HTTPS.

---

## 15. Folder Structure & Developer Info

```text
AI-Powered-Medical-Image-Analysis/
├── backend/              # Flask REST API (app.py) & SQLite DB repository (db/database.py)
├── frontend/             # Responsive SPA (index.html, css/styles.css, js/pages/*)
├── src/
│   ├── image_validation/ # Content/magic-byte image validator
│   ├── preprocessing/    # Shared OpenCV resize/normalize/augmentation pipeline
│   ├── models/           # Custom CNN & MobileNetV2 Keras architectures
│   ├── evaluation/       # Metrics, validation threshold tuning & plot generators
│   ├── explainability/   # Grad-CAM engine (supports nested MobileNetV2 & Custom CNN)
│   └── prediction/       # Thread-safe model loader & real-time inference engine
├── models/               # Saved .keras models + active_model_metadata.json
├── data/sample/          # 20 anonymized public CC BY 4.0 test-split demo radiographs
├── outputs/              # Genuine charts, preprocessing figures, Grad-CAMs & metrics JSON
├── scripts/              # Dataset download/audit, training, evaluation & Playwright capture
├── tests/                # pytest automated test suite (18 tests)
├── screenshots/          # Genuine live app captures & model charts
├── presentation/         # 15-slide PowerPoint presentation (.pptx)
├── reports/              # Inspection, pytest & browser verification reports
├── docs/                 # Architecture, dataset, test, deployment & portfolio docs
├── main.py               # Convenience Flask launcher
├── requirements.txt      # Dependency manifest
├── START_APPLICATION.bat # One-click Windows launcher
└── STOP_APPLICATION.bat  # Clean Windows shutdown script
```

**Developed by Mohammad Tashfeen**
