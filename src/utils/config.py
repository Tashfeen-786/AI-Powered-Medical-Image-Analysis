"""Central configuration for AI-Powered Medical Image Analysis."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHARTS_DIR = OUTPUTS_DIR / "charts"
VIZ_DIR = OUTPUTS_DIR / "visualizations"
METRICS_DIR = OUTPUTS_DIR / "metrics"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = PROJECT_ROOT / "screenshots"

# External cache (excluded from workspace snapshots / ZIP)
CACHE_ROOT = Path(os.environ.get("MEDICAL_AI_CACHE_DIR", Path.home() / ".cache"))
HF_RAW_DIR = CACHE_ROOT / "hf_raw"
DATASET_CACHE_DIR = CACHE_ROOT / "dataset_cache"

# Ensure core project directories exist
for _d in (
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR,
    MODELS_DIR, OUTPUTS_DIR, CHARTS_DIR, VIZ_DIR, METRICS_DIR,
    GRADCAM_DIR, REPORTS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# Classification task metadata
TASK_NAME = "Chest X-Ray Classification: Normal vs Pneumonia"
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
CLASS_TO_INDEX = {"NORMAL": 0, "PNEUMONIA": 1}
INDEX_TO_CLASS = {0: "NORMAL", 1: "PNEUMONIA"}

# Image preprocessing defaults (aligned with project PDF)
CNN_IMAGE_SIZE = (256, 256)        # Grayscale 256x256x1 as specified in project PDF
MOBILENET_IMAGE_SIZE = (224, 224)  # Native pretrained MobileNetV2 input resolution
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 8192

# Developer attribution (exact required wording)
DEVELOPER_CREDIT = "Developed by Mohammad Tashfeen"
GUEST_DISPLAY_NAME = "Mohammad Tashfeen"

# Mandatory medical safety disclaimer
MEDICAL_DISCLAIMER = (
    "Educational AI demonstration only. This model is not a medical diagnostic tool "
    "and must not be used to make medical decisions. Results are generated from a "
    "public research dataset and require independent clinical evaluation. Consult a "
    "qualified healthcare professional for medical concerns."
)

DATASET_METADATA = {
    "name": "Chest X-Ray Images (Pneumonia) — Kermany et al. (2018)",
    "short_name": "Kermany Pediatric Chest X-Ray (V2)",
    "source_repository": "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia",
    "original_source_url": "https://data.mendeley.com/datasets/rscbjbr9sj/2",
    "paper_url": "https://doi.org/10.1016/j.cell.2018.02.010",
    "doi": "10.17632/rscbjbr9sj.2",
    "license": "CC BY 4.0 (Attribution 4.0 International)",
    "modality": "Anterior-Posterior (AP) Pediatric Chest Radiographs (JPEG)",
    "cohort": (
        "Retrospective cohort of pediatric patients aged 1 to 5 years old from "
        "Guangzhou Women and Children's Medical Center, Guangzhou, China."
    ),
    "labeling_protocol": (
        "Low-quality or unreadable scans were screened out; diagnoses were graded by "
        "two expert physicians, and the evaluation set was additionally verified by a third expert."
    ),
    "download_date": "2026-12-17",
    "limitations": [
        "Single-center pediatric cohort (ages 1–5); does not represent adults or other hospitals.",
        "Contains only AP radiographs from one clinical setting; may not generalize to PA/lateral views or different scanner vendors.",
        "Significant class imbalance in the official training set (~74% Pneumonia, ~26% Normal).",
        "Official validation folder contains only 16 images (8 Normal, 8 Pneumonia), which is too small for reliable early stopping or threshold tuning.",
        "Binary task collapses bacterial and viral pneumonia into a single PNEUMONIA label; does not detect other thoracic pathologies (e.g., effusion, pneumothorax, nodules, fractures).",
        "No independent external multi-hospital validation dataset is included.",
    ],
}

# Database path (SQLite for lightweight portable deployment)
DB_PATH = Path(os.environ.get("MEDICAL_AI_DB_PATH", PROJECT_ROOT / "backend" / "db" / "app.db"))
