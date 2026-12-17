# System Architecture Documentation

**Developed by Mohammad Tashfeen**

## 1. Layered Architecture Overview

The application strictly separates data engineering, deep-learning modeling, real-time inference, REST API orchestration, persistence, and presentation:

| Module | Path | Responsibility |
|---|---|---|
| **Image Validation** | `src/image_validation/validator.py` | Size bounds, extension, JPEG/PNG magic-byte signature, Pillow integrity decode, OpenCV grayscale decode, blank/color warnings |
| **Preprocessing** | `src/preprocessing/preprocessor.py` | Shared training/inference resize (`INTER_AREA`/`INTER_LINEAR`), grayscale conversion, `[0,1]` CNN scaling, `[-1,1]` MobileNetV2 RGB replication, conservative training-only augmentation |
| **Model Definitions** | `src/models/architectures.py` | `CustomGrayscaleCNN` (`256×256×1`, stride-2 stem, 106,433 params) and `MobileNetV2_Transfer` (`224×224×3`, ImageNet frozen backbone + Dense head, 2,422,081 params) |
| **Evaluation** | `src/evaluation/evaluator.py` | Validation-only threshold tuning, binary classification metrics, ROC/PR curves, confusion matrix, error-analysis grids |
| **Explainability** | `src/explainability/gradcam.py` | `tf.GradientTape` Grad-CAM for both nested MobileNetV2 (`out_relu`, `7×7`) and Custom CNN (`gradcam_conv_layer`, `16×16`) |
| **Prediction Engine** | `src/prediction/engine.py` | Thread-safe lazy/preloaded Keras model cache, validation -> preprocessing -> inference -> Grad-CAM -> structured JSON response |
| **Persistence** | `backend/db/database.py` | SQLite schema (`users`, `sessions`, `user_settings`, `predictions`, `reports`, `metadata_store`) |
| **API Server** | `backend/app.py` | Flask 3.1 REST endpoints, security headers, cookie sessions, SPA routing fallback |
| **Web Frontend** | `frontend/` | Modular zero-build ES6 SPA with dark PACS-style radiology viewport & Canvas charts |

## 2. Prediction Request Lifecycle

1. Client sends `POST /api/predict` (multipart file upload OR JSON `sample_id`).
2. `validate_image_bytes()` verifies bytes, magic header, dimensions, and decodes grayscale uint8 array in RAM.
3. `MedicalPredictionEngine` reads model-specific preprocessing metadata from `models/active_model_metadata.json`.
4. `preprocess_by_method()` generates the exact tensor shape & scaling used during training.
5. `model.predict(tensor)` returns sigmoid probability `p(PNEUMONIA)`.
6. Binary label applies the validation-tuned threshold (`0.555` for MobileNetV2, `0.260` for Custom CNN, or user-selected override).
7. Optional `generate_gradcam_artifacts()` computes gradient-weighted activation map and base64 overlay PNG.
8. Anonymized metadata (never raw uploaded pixels) is logged to SQLite `predictions`.
9. Raw uploaded bytes are discarded when the request context finishes.

## 3. CPU Stability Design Choice

During environment benchmarking on 2-vCPU / 1.9 GiB RAM hardware, TensorFlow 2.22 with default oneDNN custom ops occasionally deadlocked during eager MobileNetV2 inference. Setting `TF_ENABLE_ONEDNN_OPTS=0` resolved the deadlock cleanly and kept resident memory near ~620–700 MB with ~90 ms single-image CPU inference.
