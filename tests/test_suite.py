"""Comprehensive automated test suite for AI-Powered Medical Image Analysis."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import pytest
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import create_app
from src.evaluation.evaluator import compute_binary_metrics
from src.image_validation.validator import validate_image_bytes
from src.prediction.engine import MedicalPredictionEngine
from src.preprocessing.preprocessor import (
    apply_training_augmentation,
    preprocess_for_cnn,
    preprocess_for_mobilenet,
    resize_grayscale,
)
from src.utils.config import DATASET_CACHE_DIR, METRICS_DIR, MODELS_DIR, SAMPLE_DATA_DIR


# ---------- 1. Dataset & Leakage Integrity Tests ----------

def test_dataset_report_and_leakage_integrity():
    report_path = METRICS_DIR / "dataset_inspection_report.json"
    assert report_path.exists(), "Dataset inspection report missing"
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["official_splits"]["total_images"] == 5856
    aud = rep["integrity_and_leakage_audit"]
    assert aud["train_test_exact_sha256_overlap"] == 0
    assert aud["train_test_identical_phash_matches"] == 0
    assert aud["label_filename_mismatches"] == 0
    ver = rep["splits_after_leakage_mitigation"]["split_verification"]
    assert ver["train_val_patient_overlap"] == 0
    assert ver["train_val_exact_hash_overlap"] == 0


def test_sample_library_exists_and_valid():
    manifest = json.loads((SAMPLE_DATA_DIR / "sample_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 20
    classes = {m["true_label"] for m in manifest}
    assert classes == {"NORMAL", "PNEUMONIA"}
    for m in manifest:
        p = PROJECT_ROOT / m["relative_path"]
        assert p.exists() and p.stat().st_size > 1000


# ---------- 2. Image Validation Tests ----------

def _make_sample_bytes() -> bytes:
    p = next((SAMPLE_DATA_DIR / "NORMAL").glob("*.jpg"))
    return p.read_bytes()


def test_validator_accepts_valid_chest_xray():
    res, gray = validate_image_bytes(_make_sample_bytes(), filename="sample.jpg")
    assert res.valid is True
    assert res.format == "JPEG"
    assert gray is not None and gray.ndim == 2


def test_validator_rejects_empty_file():
    res, gray = validate_image_bytes(b"", filename="empty.jpg")
    assert res.valid is False and "empty" in res.error.lower()
    assert gray is None


def test_validator_rejects_disguised_text_as_jpg():
    res, gray = validate_image_bytes(b"This is plain text pretending to be an X-ray", filename="fake.jpg")
    assert res.valid is False and "magic" in res.error.lower()


def test_validator_rejects_corrupted_jpeg():
    res, gray = validate_image_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 128, filename="bad.jpg")
    assert res.valid is False and gray is None


def test_validator_rejects_unsupported_extension():
    res, _ = validate_image_bytes(_make_sample_bytes(), filename="scan.bmp")
    assert res.valid is False and "unsupported" in res.error.lower()


def test_validator_rejects_too_small_image():
    buf = io.BytesIO()
    Image.fromarray(np.random.randint(0, 255, (16, 16), dtype=np.uint8)).save(buf, format="PNG")
    res, _ = validate_image_bytes(buf.getvalue(), filename="tiny.png")
    assert res.valid is False and "small" in res.error.lower()


def test_validator_rejects_blank_image():
    buf = io.BytesIO()
    Image.fromarray(np.full((128, 128), 120, dtype=np.uint8)).save(buf, format="PNG")
    res, _ = validate_image_bytes(buf.getvalue(), filename="blank.png")
    assert res.valid is False and "blank" in res.error.lower()


def test_validator_rejects_oversized_payload():
    res, _ = validate_image_bytes(b"\xff\xd8\xff" + b"0" * (11 * 1024 * 1024), filename="huge.jpg")
    assert res.valid is False and "maximum" in res.error.lower()


# ---------- 3. Preprocessing & Augmentation Tests ----------

def test_preprocessing_shapes_and_ranges():
    gray = cv2.imread(str(next((SAMPLE_DATA_DIR / "NORMAL").glob("*.jpg"))), cv2.IMREAD_GRAYSCALE)
    r = resize_grayscale(gray, (256, 256))
    assert r.shape == (256, 256) and r.dtype == np.uint8

    cnn_t = preprocess_for_cnn(gray, (256, 256))
    assert cnn_t.shape == (1, 256, 256, 1) and cnn_t.dtype == np.float32
    assert 0.0 <= float(cnn_t.min()) and float(cnn_t.max()) <= 1.0

    mb_t = preprocess_for_mobilenet(gray, (224, 224))
    assert mb_t.shape == (1, 224, 224, 3) and mb_t.dtype == np.float32
    assert -1.0 <= float(mb_t.min()) and float(mb_t.max()) <= 1.0
    # Verify channels are replicated identically
    assert np.allclose(mb_t[..., 0], mb_t[..., 1]) and np.allclose(mb_t[..., 1], mb_t[..., 2])


def test_augmentation_preserves_shape_and_dtype():
    gray = cv2.imread(str(next((SAMPLE_DATA_DIR / "PNEUMONIA").glob("*.jpg"))), cv2.IMREAD_GRAYSCALE)
    batch = np.repeat(resize_grayscale(gray, (256, 256))[None, ...], 4, axis=0)
    aug = apply_training_augmentation(batch, np.random.default_rng(123))
    assert aug.shape == batch.shape and aug.dtype == np.uint8
    assert not np.array_equal(aug[0], batch[0])


# ---------- 4. Model Evaluation Metrics Verification ----------

def test_evaluation_metrics_match_saved_results():
    # Raw dataset cache is intentionally external to the release ZIP. When it is
    # present, recompute the metrics from ground-truth labels. In a clean clone or
    # CI runner, validate the checked-in probability vectors and saved evaluation
    # ledger without silently downloading the 1.2 GB training dataset.
    labels_path = DATASET_CACHE_DIR / "test_labels.npy"
    y_test = np.load(labels_path) if labels_path.exists() else None

    for key, prob_file, json_file in [
        ("mobilenetv2_224", "mobilenetv2_test_probs.npy", "mobilenetv2_results.json"),
        ("custom_cnn_256", "custom_cnn_test_probs.npy", "custom_cnn_results.json"),
    ]:
        probs = np.load(METRICS_DIR / prob_file)
        saved = json.loads((METRICS_DIR / json_file).read_text(encoding="utf-8"))
        metrics = saved["test_metrics"]
        assert probs.ndim == 1
        assert probs.size == metrics["sample_count"] == 624
        assert np.isfinite(probs).all()
        assert np.all((probs >= 0.0) & (probs <= 1.0))

        cm = metrics["confusion_matrix"]["matrix"]
        assert len(cm) == 2 and all(len(row) == 2 for row in cm)
        assert sum(sum(int(value) for value in row) for row in cm) == probs.size

        if y_test is not None:
            thr = saved["selected_threshold"]
            recomp = compute_binary_metrics(y_test, probs, threshold=thr)
            assert recomp["accuracy"] == metrics["accuracy"]
            assert recomp["f1_score"] == metrics["f1_score"]
            assert recomp["roc_auc"] == metrics["roc_auc"]
            assert recomp["confusion_matrix"]["matrix"] == cm


# ---------- 5. Saved Model Reload & Prediction Engine Tests ----------

@pytest.fixture(scope="module")
def app_client(tmp_path_factory):
    db_file = tmp_path_factory.mktemp("db") / "test_app.db"
    app = create_app({"TESTING": True, "DB_PATH": str(db_file), "SKIP_MODEL_PRELOAD": False})
    return app.test_client()


def test_both_models_predict_and_gradcam(app_client):
    norm_path = next((SAMPLE_DATA_DIR / "NORMAL").glob("*.jpg"))
    pneum_path = next((SAMPLE_DATA_DIR / "PNEUMONIA").glob("*.jpg"))

    for model_key in ("mobilenetv2_224", "custom_cnn_256"):
        with open(pneum_path, "rb") as f:
            r = app_client.post(
                "/api/predict",
                data={"image": (f, pneum_path.name), "model_key": model_key, "include_gradcam": "true"},
                content_type="multipart/form-data",
            )
        assert r.status_code == 200, r.get_data(as_text=True)
        d = r.get_json()
        assert d["status"] == "success"
        assert d["predicted_class"] in ("NORMAL", "PNEUMONIA")
        assert 0.0 <= d["pneumonia_probability"] <= 1.0
        assert d["gradcam"]["overlay_png"].startswith("data:image/png;base64,")
        assert "not a medical diagnosis" in d["classification_label"].lower()

    # Verify NORMAL sample prediction works cleanly on default model
    with open(norm_path, "rb") as f:
        r2 = app_client.post("/predict", data={"image": (f, norm_path.name)}, content_type="multipart/form-data")
    assert r2.status_code == 200
    assert r2.get_json()["predicted_class"] in ("NORMAL", "PNEUMONIA")


# ---------- 6. Flask API Endpoints & Error Handling Tests ----------

def test_api_health_model_info_metrics(app_client):
    h = app_client.get("/health")
    assert h.status_code == 200
    assert h.get_json()["status"] == "ok"
    assert h.get_json()["developer_credit"] == "Developed by Mohammad Tashfeen"

    mi = app_client.get("/model-info")
    assert mi.status_code == 200
    assert mi.get_json()["active_model_key"] == "mobilenetv2_224"

    mt = app_client.get("/metrics")
    assert mt.status_code == 200
    assert mt.get_json()["metrics"]["test_metrics"]["sample_count"] == 624

    ds = app_client.get("/api/dataset-info")
    assert ds.status_code == 200
    assert ds.get_json()["sample_count"] == 20

    sm = app_client.get("/api/samples")
    assert sm.status_code == 200 and len(sm.get_json()["samples"]) == 20

    # Artifact serving & traversal rejection
    art = app_client.get("/api/artifacts/charts/model_comparison_bars.png")
    assert art.status_code == 200
    bad_art = app_client.get("/api/artifacts/charts/../../backend/app.py")
    assert bad_art.status_code in (400, 404)


def test_api_predict_error_cases(app_client):
    # Missing field
    r1 = app_client.post("/predict", data={}, content_type="multipart/form-data")
    assert r1.status_code == 400
    # Empty file
    r2 = app_client.post("/predict", data={"image": (io.BytesIO(b""), "empty.jpg")}, content_type="multipart/form-data")
    assert r2.status_code == 400
    # Corrupted bytes
    r3 = app_client.post("/predict", data={"image": (io.BytesIO(b"\xff\xd8\xff\x00bad"), "bad.jpg")}, content_type="multipart/form-data")
    assert r3.status_code == 400
    # Unsupported format
    r4 = app_client.post("/predict", data={"image": (io.BytesIO(b"hello world"), "notes.txt")}, content_type="multipart/form-data")
    assert r4.status_code == 400
    # Invalid model key
    p = next((SAMPLE_DATA_DIR / "NORMAL").glob("*.jpg"))
    r5 = app_client.post(
        "/predict",
        data={"image": (io.BytesIO(p.read_bytes()), p.name), "model_key": "nonexistent_model"},
        content_type="multipart/form-data",
    )
    assert r5.status_code == 404
    # Invalid sample_id
    r6 = app_client.post("/api/predict", json={"sample_id": "does_not_exist"})
    assert r6.status_code == 404


def test_api_model_unavailable_handled_gracefully(tmp_path):
    bad_meta = tmp_path / "meta.json"
    bad_meta.write_text(json.dumps({
        "active_model_key": "missing_model",
        "available_models": {
            "missing_model": {
                "model_key": "missing_model",
                "display_name": "Missing",
                "version": "0.0",
                "model_file": "models/does_not_exist.keras",
                "input_shape": [224, 224, 3],
                "channel_format": "RGB",
                "preprocessing_method": "mobilenetv2_rgb_neg1_1",
                "selected_threshold": 0.5,
                "class_to_index": {"NORMAL": 0, "PNEUMONIA": 1},
                "index_to_class": {"0": "NORMAL", "1": "PNEUMONIA"},
            }
        }
    }), encoding="utf-8")
    eng = MedicalPredictionEngine(metadata_path=bad_meta)
    app = create_app({"TESTING": True, "DB_PATH": str(tmp_path / "t.db"), "PREDICTION_ENGINE": eng, "SKIP_MODEL_PRELOAD": True})
    c = app.test_client()
    assert c.get("/health").status_code == 503
    r = c.post("/predict", data={"image": (io.BytesIO(_make_sample_bytes()), "s.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 503
    assert r.get_json()["error_type"] == "model_unavailable"


def test_auth_guest_signup_verify_profile_reports_history(app_client):
    # Guest mode
    g = app_client.post("/api/auth/guest")
    assert g.status_code == 200
    assert g.get_json()["session"]["display_name"] == "Mohammad Tashfeen"
    assert g.get_json()["session"]["is_guest"] is True

    # Guest cannot edit private profile
    prof_fail = app_client.put("/api/auth/profile", json={"full_name": "Hacker"})
    assert prof_fail.status_code == 403

    # Guest CAN run sample prediction, save report, view history
    pr = app_client.post("/api/predict", json={"sample_id": "normal_01", "include_gradcam": False})
    assert pr.status_code == 200
    rep = app_client.post("/api/reports/generate", json={"title": "Test Report"})
    assert rep.status_code == 201
    rid = rep.get_json()["report"]["id"]
    dl_html = app_client.get(f"/api/reports/{rid}/download?format=html")
    assert dl_html.status_code == 200 and b"Developed by Mohammad Tashfeen" in dl_html.data
    dl_json = app_client.get(f"/api/reports/{rid}/download?format=json")
    assert dl_json.status_code == 200

    # Logout & Google OAuth honest status
    assert app_client.post("/api/auth/logout").status_code == 200
    gs = app_client.get("/api/auth/google/status").get_json()
    assert gs["configured"] is False

    # Signup + honest local demo verification + profile update
    su = app_client.post("/api/auth/signup", json={
        "full_name": "Test Researcher",
        "email": "test.researcher@example.com",
        "password": "StrongPassword123!",
    })
    assert su.status_code == 201
    assert su.get_json()["email_verification"]["email_sent"] is False
    tok = su.get_json()["email_verification"]["demo_verification_token"]
    assert app_client.post("/api/auth/verify-email", json={"token": tok}).status_code == 200
    assert app_client.put("/api/auth/profile", json={"full_name": "Updated Researcher", "role": "AI Engineer", "organization": "Lab"}).status_code == 200
    assert app_client.post("/api/auth/logout").status_code == 200
    # Re-login check
    li = app_client.post("/api/auth/login", json={"email": "test.researcher@example.com", "password": "StrongPassword123!"})
    assert li.status_code == 200
    # Wrong password rejected
    assert app_client.post("/api/auth/login", json={"email": "test.researcher@example.com", "password": "wrong"}).status_code == 401
