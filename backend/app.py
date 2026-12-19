"""
Flask REST API & full-stack application server for AI-Powered Medical Image Analysis.

Preserves the PDF-specified Flask architecture (GET /health, GET /model-info,
GET /metrics, POST /predict) and extends it with dataset audit, sample library,
preprocessing previews, Grad-CAM explainability, model comparison, authentication
with honest OAuth/email verification status, guest access ('Mohammad Tashfeen'),
prediction history, report exports, and serving the responsive frontend SPA.
"""

from __future__ import annotations

import html
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, Response, jsonify, make_response, request, send_from_directory
from flask_cors import CORS

from backend.db.database import AppDatabase
from src.image_validation.validator import validate_image_bytes
from src.prediction.engine import MedicalPredictionEngine
from src.preprocessing.preprocessor import build_preprocessing_steps_preview, encode_gray_to_png_base64, resize_grayscale
from src.utils.config import (
    ALLOWED_EXTENSIONS,
    CHARTS_DIR,
    DATASET_METADATA,
    DEVELOPER_CREDIT,
    GRADCAM_DIR,
    GUEST_DISPLAY_NAME,
    MAX_UPLOAD_SIZE_BYTES,
    MEDICAL_DISCLAIMER,
    METRICS_DIR,
    SAMPLE_DATA_DIR,
    TASK_NAME,
    VIZ_DIR,
)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
SESSION_COOKIE = "medai_session"


def _read_json_safe(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(test_config: Optional[dict] = None) -> Flask:
    frontend_dir = PROJECT_ROOT / "frontend"
    app = Flask(__name__, static_folder=None)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_BYTES + (512 * 1024)  # slight multipart overhead allowance
    if test_config:
        app.config.update(test_config)

    CORS(app, supports_credentials=True)

    db_path = app.config.get("DB_PATH")
    db = AppDatabase(db_path=Path(db_path) if db_path else None)
    engine = app.config.get("PREDICTION_ENGINE") or MedicalPredictionEngine()

    # Seed public metadata into DB for relational completeness
    ds_report = _read_json_safe(METRICS_DIR / "dataset_inspection_report.json")
    if isinstance(ds_report, dict):
        db.set_metadata("dataset_metadata", DATASET_METADATA)
    comp_data = _read_json_safe(METRICS_DIR / "model_comparison.json")
    if isinstance(comp_data, dict):
        db.set_metadata("model_comparison_selected", comp_data.get("selected_model_key"))

    # Preload default model at startup when not explicitly disabled in unit tests
    if not app.config.get("SKIP_MODEL_PRELOAD", False):
        engine.preload_default()

    app.extensions["db"] = db
    app.extensions["engine"] = engine

    def current_session() -> Optional[dict]:
        token = request.cookies.get(SESSION_COOKIE)
        if not token:
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                token = auth[7:].strip()
        if not token:
            return None
        return db.get_session(token)

    def _set_session_cookie(resp: Response, token: str, is_guest: bool) -> Response:
        resp.set_cookie(
            SESSION_COOKIE,
            token,
            httponly=True,
            samesite="Lax",
            secure=os.environ.get("COOKIE_SECURE", "false").lower() == "true",
            max_age=(2 if is_guest else 7) * 86400,
        )
        return resp

    def _load_sample_manifest() -> list[dict]:
        data = _read_json_safe(SAMPLE_DATA_DIR / "sample_manifest.json")
        return data if isinstance(data, list) else []

    def _find_sample(sample_id: str) -> Optional[dict]:
        for item in _load_sample_manifest():
            if item.get("id") == sample_id:
                return item
        return None

    # Security headers compatible with live iframe preview
    @app.after_request
    def add_headers(resp: Response) -> Response:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        # Intentionally do NOT set X-Frame-Options: DENY so platform live preview iframe works
        return resp

    @app.errorhandler(413)
    def handle_too_large(_err):
        max_mb = MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
        return jsonify({
            "status": "error",
            "error_type": "file_too_large",
            "message": f"Uploaded payload exceeds maximum allowed size of {max_mb:.1f} MB.",
            "disclaimer": MEDICAL_DISCLAIMER,
        }), 413

    # ---------- Core PDF-Aligned API Endpoints ----------

    @app.route("/health", methods=["GET"])
    @app.route("/api/health", methods=["GET"])
    def health():
        active_key = engine.active_model_key
        available = engine.is_model_available(active_key)
        return jsonify({
            "status": "ok" if available else "degraded",
            "service": "AI-Powered Medical Image Analysis API",
            "task": TASK_NAME,
            "active_model": active_key,
            "model_file_available": available,
            "models_registered": len(engine.list_models()),
            "developer_credit": DEVELOPER_CREDIT,
            "disclaimer": MEDICAL_DISCLAIMER,
        }), (200 if available else 503)

    @app.route("/model-info", methods=["GET"])
    @app.route("/api/model-info", methods=["GET"])
    def model_info():
        key = request.args.get("model_key")
        try:
            info = engine.get_model_info(key)
        except KeyError as exc:
            return jsonify({"status": "error", "message": str(exc)}), 404
        return jsonify({
            "status": "ok",
            "active_model_key": engine.active_model_key,
            "model": info,
            "available_models": engine.list_models(),
            "disclaimer": MEDICAL_DISCLAIMER,
        })

    @app.route("/metrics", methods=["GET"])
    @app.route("/api/metrics", methods=["GET"])
    def metrics():
        key = request.args.get("model_key") or engine.active_model_key
        fname = "mobilenetv2_results.json" if "mobilenet" in key else "custom_cnn_results.json"
        res = _read_json_safe(METRICS_DIR / fname)
        if not res:
            return jsonify({"status": "error", "message": f"Metrics file not found for model '{key}'."}), 404
        return jsonify({
            "status": "ok",
            "model_key": key,
            "metrics": res,
            "disclaimer": MEDICAL_DISCLAIMER,
        })

    @app.route("/api/comparison", methods=["GET"])
    def comparison():
        data = _read_json_safe(METRICS_DIR / "model_comparison.json")
        if not data:
            return jsonify({"status": "error", "message": "Model comparison results not available."}), 404
        return jsonify({"status": "ok", "comparison": data, "disclaimer": MEDICAL_DISCLAIMER})

    @app.route("/api/dataset-info", methods=["GET"])
    def dataset_info():
        data = _read_json_safe(METRICS_DIR / "dataset_inspection_report.json")
        if not data:
            return jsonify({"status": "error", "message": "Dataset inspection report not available."}), 404
        return jsonify({"status": "ok", "dataset_report": data, "sample_count": len(_load_sample_manifest())})

    @app.route("/api/samples", methods=["GET"])
    def list_samples():
        manifest = _load_sample_manifest()
        enriched = []
        for item in manifest:
            copy = dict(item)
            copy["image_url"] = f"/api/samples/{item['id']}/image"
            enriched.append(copy)
        return jsonify({
            "status": "ok",
            "count": len(enriched),
            "note": "Public anonymized pediatric chest X-ray samples from Kermany et al. (2018), CC BY 4.0 (held-out official test split).",
            "samples": enriched,
        })

    @app.route("/api/samples/<sample_id>/image", methods=["GET"])
    def serve_sample_image(sample_id: str):
        item = _find_sample(sample_id)
        if not item:
            return jsonify({"status": "error", "message": "Sample not found."}), 404
        full_path = (PROJECT_ROOT / item["relative_path"]).resolve()
        if not full_path.is_relative_to(SAMPLE_DATA_DIR.resolve()) or not full_path.exists():
            return jsonify({"status": "error", "message": "Sample file missing."}), 404
        return send_from_directory(str(full_path.parent), full_path.name)

    @app.route("/api/artifacts/<category>/<filename>", methods=["GET"])
    def serve_artifact(category: str, filename: str):
        dir_map = {
            "charts": CHARTS_DIR,
            "visualizations": VIZ_DIR,
            "gradcam": GRADCAM_DIR,
        }
        base = dir_map.get(category)
        if base is None:
            return jsonify({"status": "error", "message": "Invalid artifact category."}), 404
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.lower().endswith((".png", ".jpg", ".jpeg")):
            return jsonify({"status": "error", "message": "Invalid artifact filename."}), 400
        target = (base / safe_name).resolve()
        if not target.is_relative_to(base.resolve()) or not target.exists():
            return jsonify({"status": "error", "message": "Artifact not found."}), 404
        return send_from_directory(str(base), safe_name)

    @app.route("/api/preprocess-preview", methods=["POST"])
    def preprocess_preview():
        raw_bytes: Optional[bytes] = None
        fname = ""
        if request.is_json:
            body = request.get_json(silent=True) or {}
            sid = body.get("sample_id")
            if sid:
                item = _find_sample(sid)
                if not item:
                    return jsonify({"status": "error", "message": f"Sample '{sid}' not found."}), 404
                p = PROJECT_ROOT / item["relative_path"]
                raw_bytes = p.read_bytes()
                fname = item["filename"]
        else:
            file_obj = request.files.get("image") or request.files.get("file")
            if file_obj:
                raw_bytes = file_obj.read()
                fname = file_obj.filename or ""

        if raw_bytes is None:
            return jsonify({"status": "error", "message": "Provide an image file ('image') or JSON {'sample_id': ...}."}), 400

        val_res, gray = validate_image_bytes(raw_bytes, filename=fname)
        if not val_res.valid or gray is None:
            return jsonify({"status": "error", "message": val_res.error, "validation": val_res.to_dict()}), 400

        steps = build_preprocessing_steps_preview(gray, target_size=(256, 256))
        gray_256 = resize_grayscale(gray, (256, 256))
        steps["images"]["original_preview"] = encode_gray_to_png_base64(gray_256)
        return jsonify({"status": "ok", "validation": val_res.to_dict(), "preprocessing": steps})

    @app.route("/predict", methods=["POST"])
    @app.route("/api/predict", methods=["POST"])
    def predict():
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        is_guest = bool(sess["is_guest"]) if sess else True

        raw_bytes: Optional[bytes] = None
        fname = ""
        source_type = "upload"
        sample_id: Optional[str] = None
        model_key: Optional[str] = None
        include_gradcam = True
        include_preprocessing = True
        custom_threshold: Optional[float] = None

        if request.is_json:
            body = request.get_json(silent=True) or {}
            sample_id = body.get("sample_id")
            model_key = body.get("model_key")
            include_gradcam = bool(body.get("include_gradcam", True))
            include_preprocessing = bool(body.get("include_preprocessing", True))
            if body.get("threshold") not in (None, ""):
                try:
                    custom_threshold = float(body["threshold"])
                except (TypeError, ValueError):
                    return jsonify({"status": "error", "message": "Threshold must be a numeric value."}), 400
            if sample_id:
                item = _find_sample(sample_id)
                if not item:
                    return jsonify({"status": "error", "message": f"Sample '{sample_id}' not found."}), 404
                p = PROJECT_ROOT / item["relative_path"]
                raw_bytes = p.read_bytes()
                fname = item["filename"]
                source_type = "sample"
        else:
            file_obj = request.files.get("image") or request.files.get("file")
            if file_obj is None:
                return jsonify({
                    "status": "error",
                    "error_type": "missing_upload_field",
                    "message": "No image uploaded. Send multipart/form-data with field 'image' (or JSON with 'sample_id').",
                    "disclaimer": MEDICAL_DISCLAIMER,
                }), 400
            fname = file_obj.filename or "upload.jpg"
            raw_bytes = file_obj.read()
            model_key = request.form.get("model_key") or None
            include_gradcam = request.form.get("include_gradcam", "true").lower() != "false"
            include_preprocessing = request.form.get("include_preprocessing", "true").lower() != "false"
            thr_str = request.form.get("threshold")
            if thr_str not in (None, ""):
                try:
                    custom_threshold = float(thr_str)
                except ValueError:
                    return jsonify({"status": "error", "message": "Threshold must be numeric."}), 400

        if raw_bytes is None:
            return jsonify({
                "status": "error",
                "error_type": "missing_image_payload",
                "message": "Missing image content. Upload a JPG/PNG file or select a public sample.",
                "disclaimer": MEDICAL_DISCLAIMER,
            }), 400

        result, status_code = engine.predict_image_bytes(
            data=raw_bytes,
            filename=fname,
            model_key=model_key,
            include_gradcam=include_gradcam,
            include_preprocessing=include_preprocessing,
            custom_threshold=custom_threshold,
        )

        if status_code == 200 and result.get("status") == "success":
            # Privacy safeguard: store metadata ONLY — raw uploaded image bytes are discarded immediately
            label_display = Path(fname).name if source_type == "sample" else "Uploaded Radiograph (not retained)"
            notes = ""
            if sample_id:
                sample_meta = _find_sample(sample_id)
                if sample_meta:
                    notes = f"Source label: {sample_meta['true_label']} ({sample_meta['subtype_note']})"
                    result["sample_meta"] = sample_meta
            val_info = result.get("validation", {})
            pred_id = db.record_prediction(
                owner_key=owner_key,
                is_guest=is_guest,
                record={
                    "image_label": label_display,
                    "source_type": source_type,
                    "sample_id": sample_id,
                    "model_key": result["model_key"],
                    "model_name": result["model_name"],
                    "model_version": result["model_version"],
                    "predicted_class": result["predicted_class"],
                    "pneumonia_probability": result["pneumonia_probability"],
                    "normal_probability": result["normal_probability"],
                    "threshold_used": result["threshold_used"],
                    "processing_time_ms": result["processing_time_ms"],
                    "image_width": val_info.get("width"),
                    "image_height": val_info.get("height"),
                    "image_format": val_info.get("format"),
                    "notes": notes,
                },
            )
            result["prediction_id"] = pred_id
            result["privacy_notice"] = "Uploaded image was processed in memory and immediately discarded; only anonymized prediction metadata was logged."

        return jsonify(result), status_code

    # ---------- Auth & Guest Access ----------

    @app.route("/api/auth/google/status", methods=["GET"])
    def google_auth_status():
        client_id = os.environ.get("GOOGLE_CLIENT_ID")
        client_secret = os.environ.get("GOOGLE_CLIENT_SECRET")
        configured = bool(client_id and client_secret)
        return jsonify({
            "configured": configured,
            "provider": "Google OAuth 2.0",
            "message": (
                "Google OAuth credentials detected."
                if configured
                else "Google Sign-In is not configured in this local environment. Set GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET, and GOOGLE_REDIRECT_URI in .env to enable live OAuth."
            ),
            "required_env_vars": ["GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "GOOGLE_REDIRECT_URI"],
        })

    @app.route("/api/auth/signup", methods=["POST"])
    def signup():
        body = request.get_json(silent=True) or {}
        full_name = (body.get("full_name") or "").strip()
        email = (body.get("email") or "").strip().lower()
        password = body.get("password") or ""

        if len(full_name) < 2:
            return jsonify({"status": "error", "message": "Please enter your full name (at least 2 characters)."}), 400
        if not EMAIL_RE.match(email):
            return jsonify({"status": "error", "message": "Please enter a valid email address."}), 400
        if len(password) < 8:
            return jsonify({"status": "error", "message": "Password must be at least 8 characters long."}), 400
        if db.get_user_by_email(email):
            return jsonify({"status": "error", "message": "An account with this email already exists."}), 409

        user = db.create_user(email=email, full_name=full_name, password=password)
        sess = db.create_session(user=user, is_guest=False)
        smtp_configured = bool(os.environ.get("SMTP_HOST") and os.environ.get("SMTP_USER"))

        payload = {
            "status": "ok",
            "session": sess,
            "user": {
                "id": user["id"],
                "email": user["email"],
                "full_name": user["full_name"],
                "role": user["role"],
                "organization": user["organization"],
                "email_verified": bool(user["email_verified"]),
                "auth_provider": user["auth_provider"],
            },
            "email_verification": {
                "email_sent": False,
                "smtp_configured": smtp_configured,
                "mode": "local_demo_fallback",
                "message": (
                    "No SMTP email service is configured in this environment. No real email was sent. "
                    "Use the local demo verification token below to test the verification flow."
                ),
                "demo_verification_token": user["verification_token"],
            },
        }
        resp = make_response(jsonify(payload), 201)
        return _set_session_cookie(resp, sess["token"], is_guest=False)

    @app.route("/api/auth/verify-email", methods=["POST"])
    def verify_email():
        body = request.get_json(silent=True) or {}
        token = (body.get("token") or "").strip()
        if not token:
            return jsonify({"status": "error", "message": "Verification token is required."}), 400
        user = db.mark_email_verified(token)
        if not user:
            return jsonify({"status": "error", "message": "Invalid or expired verification token."}), 400
        return jsonify({
            "status": "ok",
            "message": "Account marked as verified via local demo verification (no external email was sent).",
            "email_verified": True,
        })

    @app.route("/api/auth/login", methods=["POST"])
    def login():
        body = request.get_json(silent=True) or {}
        email = (body.get("email") or "").strip().lower()
        password = body.get("password") or ""
        if not email or not password:
            return jsonify({"status": "error", "message": "Email and password are required."}), 400
        user = db.verify_password(email, password)
        if not user:
            return jsonify({"status": "error", "message": "Invalid email or password."}), 401
        sess = db.create_session(user=user, is_guest=False)
        resp = make_response(jsonify({
            "status": "ok",
            "session": {
                "display_name": sess["display_name"],
                "email": sess["email"],
                "is_guest": False,
                "user": {
                    "id": user["id"],
                    "email": user["email"],
                    "full_name": user["full_name"],
                    "role": user["role"],
                    "organization": user["organization"],
                    "email_verified": bool(user["email_verified"]),
                },
            },
        }))
        return _set_session_cookie(resp, sess["token"], is_guest=False)

    @app.route("/api/auth/guest", methods=["POST"])
    def guest_login():
        sess = db.create_session(user=None, is_guest=True)
        resp = make_response(jsonify({
            "status": "ok",
            "message": f"Entered as Guest ({GUEST_DISPLAY_NAME}). Full testing access enabled.",
            "session": {
                "display_name": GUEST_DISPLAY_NAME,
                "email": None,
                "is_guest": True,
                "user": None,
            },
        }))
        return _set_session_cookie(resp, sess["token"], is_guest=True)

    @app.route("/api/auth/me", methods=["GET"])
    def auth_me():
        sess = current_session()
        if not sess:
            return jsonify({"authenticated": False, "session": None})
        owner_key = db.owner_key_from_session(sess)
        return jsonify({
            "authenticated": True,
            "session": {
                "display_name": sess["display_name"],
                "email": sess["email"],
                "is_guest": sess["is_guest"],
                "user": sess["user"],
                "expires_at": sess["expires_at"],
            },
            "settings": db.get_settings(owner_key),
        })

    @app.route("/api/auth/logout", methods=["POST"])
    def logout():
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            db.delete_session(token)
        resp = make_response(jsonify({"status": "ok", "message": "Signed out."}))
        resp.delete_cookie(SESSION_COOKIE)
        return resp

    @app.route("/api/auth/profile", methods=["PUT"])
    def update_profile():
        sess = current_session()
        if not sess:
            return jsonify({"status": "error", "message": "Please sign in first."}), 401
        if sess["is_guest"] or sess["user_id"] is None:
            return jsonify({
                "status": "error",
                "message": "Private profile fields cannot be modified in Guest mode. Create a free account to customize profile details.",
            }), 403
        body = request.get_json(silent=True) or {}
        full_name = (body.get("full_name") or "").strip()
        role = (body.get("role") or "Researcher / Student").strip()
        org = (body.get("organization") or "").strip()
        if len(full_name) < 2:
            return jsonify({"status": "error", "message": "Full name must be at least 2 characters."}), 400
        user = db.update_user_profile(sess["user_id"], full_name, role, org)
        return jsonify({
            "status": "ok",
            "user": {
                "id": user["id"],
                "email": user["email"],
                "full_name": user["full_name"],
                "role": user["role"],
                "organization": user["organization"],
                "email_verified": bool(user["email_verified"]),
            },
        })

    @app.route("/api/auth/settings", methods=["PUT"])
    def update_settings():
        sess = current_session()
        if not sess:
            return jsonify({"status": "error", "message": "Start a Guest session or sign in to save preferences."}), 401
        owner_key = db.owner_key_from_session(sess)
        body = request.get_json(silent=True) or {}
        updated = db.save_settings(owner_key, body)
        return jsonify({"status": "ok", "settings": updated})

    # ---------- Dashboard, History & Reports ----------

    @app.route("/api/dashboard-summary", methods=["GET"])
    def dashboard_summary():
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        counts = db.count_predictions(owner_key)
        recent = db.list_predictions(owner_key, limit=8)
        active_info = engine.get_model_info(engine.active_model_key)
        ds_rep = _read_json_safe(METRICS_DIR / "dataset_inspection_report.json") or {}
        return jsonify({
            "status": "ok",
            "task": TASK_NAME,
            "developer_credit": DEVELOPER_CREDIT,
            "active_model": {
                "model_key": active_info["model_key"],
                "display_name": active_info["display_name"],
                "version": active_info["version"],
                "model_size_mb": active_info["model_size_mb"],
                "selected_threshold": active_info["selected_threshold"],
                "avg_inference_ms_cpu": active_info["avg_inference_ms_cpu"],
                "input_shape": active_info["input_shape"],
                "test_metrics": active_info["test_metrics"],
                "validation_metrics": active_info["validation_metrics"],
            },
            "dataset_overview": {
                "name": DATASET_METADATA["short_name"],
                "license": DATASET_METADATA["license"],
                "total_images": ds_rep.get("official_splits", {}).get("total_images", 5856),
                "sample_library_count": len(_load_sample_manifest()),
                "splits": ds_rep.get("splits_after_leakage_mitigation", {}),
            },
            "session_activity": counts,
            "recent_predictions": recent,
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
            "max_upload_mb": round(MAX_UPLOAD_SIZE_BYTES / (1024 * 1024), 1),
            "disclaimer": MEDICAL_DISCLAIMER,
        })

    @app.route("/api/history", methods=["GET"])
    def get_history():
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        return jsonify({
            "status": "ok",
            "counts": db.count_predictions(owner_key),
            "items": db.list_predictions(owner_key, limit=100),
            "privacy_note": "No raw uploaded image pixels are stored; only anonymized classification metadata is logged.",
        })

    @app.route("/api/history/<int:pred_id>", methods=["DELETE"])
    def delete_history_item(pred_id: int):
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        deleted = db.delete_prediction(owner_key, pred_id)
        if not deleted:
            return jsonify({"status": "error", "message": "History entry not found."}), 404
        return jsonify({"status": "ok", "deleted_id": pred_id})

    @app.route("/api/history", methods=["DELETE"])
    def clear_history():
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        removed = db.clear_predictions(owner_key)
        return jsonify({"status": "ok", "removed_count": removed})

    @app.route("/api/reports", methods=["GET"])
    def list_reports():
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        return jsonify({"status": "ok", "reports": db.list_reports(owner_key)})

    @app.route("/api/reports/generate", methods=["POST"])
    def generate_report():
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        body = request.get_json(silent=True) or {}
        report_type = body.get("report_type", "session_summary")
        title = (body.get("title") or "AI Medical Image Analysis — Demonstration Report").strip()
        active_info = engine.get_model_info(engine.active_model_key)
        comp = _read_json_safe(METRICS_DIR / "model_comparison.json") or {}
        preds = db.list_predictions(owner_key, limit=50)
        summary = {
            "generated_by": sess["display_name"] if sess else GUEST_DISPLAY_NAME,
            "developer_credit": DEVELOPER_CREDIT,
            "task": TASK_NAME,
            "dataset": DATASET_METADATA["name"],
            "dataset_license": DATASET_METADATA["license"],
            "active_model": active_info["display_name"],
            "model_version": active_info["version"],
            "selected_threshold": active_info["selected_threshold"],
            "test_metrics": active_info["test_metrics"],
            "validation_metrics": active_info["validation_metrics"],
            "model_comparison_summary": [
                {
                    "model": m["display_name"],
                    "roc_auc": m["test_metrics"]["roc_auc"],
                    "f1_score": m["test_metrics"]["f1_score"],
                    "sensitivity": m["test_metrics"]["recall_sensitivity"],
                    "specificity": m["test_metrics"]["specificity"],
                    "accuracy": m["test_metrics"]["accuracy"],
                }
                for m in comp.get("models", [])
            ],
            "session_prediction_count": len(preds),
            "predictions": preds,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
        rep = db.save_report(owner_key, title=title, report_type=report_type, model_key=active_info["model_key"], summary=summary)
        return jsonify({"status": "ok", "report": rep}), 201

    @app.route("/api/reports/<int:report_id>/download", methods=["GET"])
    def download_report(report_id: int):
        sess = current_session()
        owner_key = db.owner_key_from_session(sess)
        rep = db.get_report(owner_key, report_id)
        if not rep:
            return jsonify({"status": "error", "message": "Report not found."}), 404
        fmt = request.args.get("format", "html").lower()
        if fmt == "json":
            return Response(
                json.dumps(rep, indent=2),
                mimetype="application/json",
                headers={"Content-Disposition": f"attachment; filename=medai_report_{report_id}.json"},
            )
        # Printable standalone HTML report
        s = rep["summary"]
        tm = s.get("test_metrics", {})
        rows_html = "".join(
            f"<tr><td>{html.escape(str(p['created_at']))}</td>"
            f"<td>{html.escape(str(p['image_label']))}</td>"
            f"<td>{html.escape(str(p['model_name']))}</td>"
            f"<td><strong>{html.escape(str(p['predicted_class']))}</strong></td>"
            f"<td>{p['pneumonia_probability']:.4f}</td>"
            f"<td>{p['threshold_used']:.3f}</td>"
            f"<td>{p['processing_time_ms']:.1f} ms</td></tr>"
            for p in s.get("predictions", [])
        ) or "<tr><td colspan='7'>No predictions logged in this session yet.</td></tr>"
        doc = f"""<!doctype html><html lang='en'><head><meta charset='utf-8'>
<title>{html.escape(rep['title'])}</title>
<style>body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:32px auto;padding:0 24px;color:#0f172a;line-height:1.5}}
h1{{margin-bottom:4px}}.meta{{color:#475569;font-size:14px;margin-bottom:20px}}
.warn{{background:#fef3c7;border-left:4px solid #d97706;padding:12px 16px;margin:16px 0;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:16px 0}}
.card{{border:1px solid #cbd5e1;border-radius:8px;padding:12px;background:#f8fafc}}
.card .v{{font-size:22px;font-weight:700;color:#0f766e}}
table{{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px}}
th,td{{border:1px solid #cbd5e1;padding:8px;text-align:left}}th{{background:#f1f5f9}}
footer{{margin-top:32px;padding-top:12px;border-top:1px solid #e2e8f0;font-size:12px;color:#64748b}}</style></head><body>
<h1>{html.escape(rep['title'])}</h1>
<div class='meta'>Generated: {html.escape(rep['created_at'])} · User: {html.escape(s.get('generated_by',''))} · {html.escape(DEVELOPER_CREDIT)}</div>
<div class='warn'><strong>Medical Disclaimer:</strong> {html.escape(MEDICAL_DISCLAIMER)}</div>
<h2>Active Model &amp; Held-Out Test Performance (n={tm.get('sample_count',624)})</h2>
<p><strong>Model:</strong> {html.escape(s.get('active_model',''))} (v{html.escape(s.get('model_version',''))}) · <strong>Threshold (val-tuned):</strong> {s.get('selected_threshold')}</p>
<div class='grid'>
<div class='card'><div>Accuracy</div><div class='v'>{tm.get('accuracy',0)*100:.2f}%</div></div>
<div class='card'><div>ROC-AUC</div><div class='v'>{tm.get('roc_auc',0):.4f}</div></div>
<div class='card'><div>Sensitivity</div><div class='v'>{tm.get('recall_sensitivity',0)*100:.2f}%</div></div>
<div class='card'><div>Specificity</div><div class='v'>{tm.get('specificity',0)*100:.2f}%</div></div>
</div>
<h2>Session Prediction Log</h2>
<table><thead><tr><th>Timestamp (UTC)</th><th>Image</th><th>Model</th><th>Result</th><th>p(PNEUMONIA)</th><th>Threshold</th><th>Latency</th></tr></thead>
<tbody>{rows_html}</tbody></table>
<footer>{html.escape(DEVELOPER_CREDIT)} · Dataset: {html.escape(DATASET_METADATA['name'])} ({html.escape(DATASET_METADATA['license'])})</footer>
</body></html>"""
        return Response(
            doc,
            mimetype="text/html",
            headers={"Content-Disposition": f"attachment; filename=medai_report_{report_id}.html"},
        )

    # ---------- Static SPA Fallback ----------

    @app.route("/", defaults={"path": ""})
    @app.route("/<path:path>")
    def serve_spa(path: str):
        # Unknown API paths must stay API 404s rather than falling through to
        # the SPA's HTML shell (which can mask malformed or traversal-like URLs).
        if path == "api" or path.startswith("api/"):
            return jsonify({"status": "error", "message": "API endpoint not found."}), 404
        if path:
            frontend_root = frontend_dir.resolve()
            candidate = (frontend_root / path).resolve()
            if candidate.is_relative_to(frontend_root) and candidate.is_file():
                return send_from_directory(str(frontend_dir), path)
        return send_from_directory(str(frontend_dir), "index.html")

    return app


if __name__ == "__main__":
    # Build the development app only for direct execution. Importing this module
    # as a Gunicorn application factory must not preload a second TensorFlow model.
    app = create_app()
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"Starting AI-Powered Medical Image Analysis server at http://{host}:{port}", flush=True)
    app.run(host=host, port=port, debug=False, threaded=True)
