"""Real-time prediction engine loading saved TensorFlow/Keras models and metadata."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from src.explainability.gradcam import generate_gradcam_artifacts
from src.image_validation.validator import validate_image_bytes
from src.preprocessing.preprocessor import (
    build_preprocessing_steps_preview,
    encode_gray_to_png_base64,
    preprocess_by_method,
    resize_grayscale,
)
from src.utils.config import MEDICAL_DISCLAIMER, MODELS_DIR, PROJECT_ROOT


class MedicalPredictionEngine:
    """Thread-safe model loader, preprocessor, classifier, and Grad-CAM generator."""

    def __init__(self, metadata_path: Path | None = None):
        self.metadata_path = metadata_path or (MODELS_DIR / "active_model_metadata.json")
        self._lock = threading.Lock()
        # TensorFlow inference and Grad-CAM allocate temporary working tensors.
        # Serialize these compute-heavy sections on small-memory single-worker hosts.
        self._inference_lock = threading.Lock()
        self._models: dict[str, tf.keras.Model] = {}
        self.metadata: dict[str, Any] = {}
        self.load_metadata()

    def load_metadata(self) -> None:
        if not self.metadata_path.exists():
            self.metadata = {}
            return
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    @property
    def active_model_key(self) -> str:
        return self.metadata.get("active_model_key", "mobilenetv2_224")

    def list_models(self) -> list[dict]:
        avail = self.metadata.get("available_models", {})
        return [
            {
                "model_key": k,
                "display_name": v["display_name"],
                "version": v["version"],
                "input_shape": v["input_shape"],
                "channel_format": v["channel_format"],
                "selected_threshold": v["selected_threshold"],
                "model_size_mb": v.get("model_size_mb"),
                "is_default": (k == self.active_model_key),
                "loaded_in_memory": (k in self._models),
                "gradcam_supported": v.get("gradcam_supported", False),
            }
            for k, v in avail.items()
        ]

    def get_model_info(self, model_key: Optional[str] = None) -> dict:
        key = model_key or self.active_model_key
        avail = self.metadata.get("available_models", {})
        if key not in avail:
            raise KeyError(f"Unknown model key '{key}'. Available: {list(avail.keys())}")
        info = dict(avail[key])
        info["is_default"] = (key == self.active_model_key)
        info["loaded_in_memory"] = (key in self._models)
        return info

    def _ensure_model_loaded(self, model_key: str) -> tuple[tf.keras.Model, dict]:
        avail = self.metadata.get("available_models", {})
        if model_key not in avail:
            raise KeyError(f"Model '{model_key}' is not registered.")
        meta = avail[model_key]
        with self._lock:
            if model_key not in self._models:
                model_path = PROJECT_ROOT / meta["model_file"]
                if not model_path.exists():
                    raise FileNotFoundError(f"Model artifact not found at {model_path}.")
                self._models[model_key] = tf.keras.models.load_model(model_path, compile=False)
            return self._models[model_key], meta

    def preload_default(self) -> bool:
        try:
            self._ensure_model_loaded(self.active_model_key)
            return True
        except Exception:
            return False

    def is_model_available(self, model_key: Optional[str] = None) -> bool:
        key = model_key or self.active_model_key
        avail = self.metadata.get("available_models", {})
        if key not in avail:
            return False
        return (PROJECT_ROOT / avail[key]["model_file"]).exists()

    def predict_image_bytes(
        self,
        data: bytes,
        filename: str = "",
        model_key: Optional[str] = None,
        include_gradcam: bool = True,
        include_preprocessing: bool = True,
        custom_threshold: Optional[float] = None,
    ) -> tuple[dict, int]:
        """
        Validate, preprocess, run inference, optionally compute Grad-CAM, and format response.
        Returns (payload_dict, http_status_code).
        """
        t_start = time.perf_counter()

        val_res, gray = validate_image_bytes(data, filename=filename)
        if not val_res.valid or gray is None:
            return {
                "status": "error",
                "error_type": "validation_error",
                "message": val_res.error or "Invalid image file.",
                "validation": val_res.to_dict(),
                "disclaimer": MEDICAL_DISCLAIMER,
            }, 400

        key = (model_key or self.active_model_key).strip()
        try:
            model, meta = self._ensure_model_loaded(key)
        except KeyError as exc:
            return {"status": "error", "error_type": "model_not_found", "message": str(exc)}, 404
        except FileNotFoundError as exc:
            return {"status": "error", "error_type": "model_unavailable", "message": str(exc)}, 503
        except Exception as exc:
            return {"status": "error", "error_type": "model_load_error", "message": f"Failed to load model: {exc}"}, 500

        try:
            target_h, target_w = int(meta["input_shape"][0]), int(meta["input_shape"][1])
            tensor = preprocess_by_method(
                gray,
                method=meta["preprocessing_method"],
                target_size=(target_h, target_w),
                add_batch_dim=True,
            )
            with self._inference_lock:
                raw_pred = model.predict(tensor, verbose=0)
            p_pneumonia = float(np.clip(raw_pred[0][0], 0.0, 1.0))
        except Exception as exc:
            return {
                "status": "error",
                "error_type": "preprocessing_or_inference_error",
                "message": f"Failed during image preprocessing or model inference: {exc}",
            }, 500

        threshold = float(meta["selected_threshold"]) if custom_threshold is None else float(np.clip(custom_threshold, 0.05, 0.95))
        pred_idx = 1 if p_pneumonia >= threshold else 0
        pred_class = meta["index_to_class"][str(pred_idx)]
        class_score = p_pneumonia if pred_idx == 1 else (1.0 - p_pneumonia)

        gray_256 = resize_grayscale(gray, (256, 256))
        result: dict[str, Any] = {
            "status": "success",
            "classification_label": "Model classification result — not a medical diagnosis.",
            "predicted_class": pred_class,
            "predicted_class_index": pred_idx,
            "pneumonia_probability": round(p_pneumonia, 4),
            "normal_probability": round(1.0 - p_pneumonia, 4),
            "predicted_class_score": round(class_score, 4),
            "threshold_used": round(threshold, 3),
            "model_default_threshold": round(float(meta["selected_threshold"]), 3),
            "model_key": key,
            "model_name": meta["display_name"],
            "model_version": meta["version"],
            "input_shape": meta["input_shape"],
            "channel_format": meta["channel_format"],
            "preprocessing_method": meta["preprocessing_method"],
            "class_index_mapping": meta["class_to_index"],
            "validation": val_res.to_dict(),
            "preview_image": encode_gray_to_png_base64(gray_256),
            "disclaimer": MEDICAL_DISCLAIMER,
        }

        if include_preprocessing:
            try:
                result["preprocessing"] = build_preprocessing_steps_preview(gray, target_size=(256, 256))
            except Exception:
                result["preprocessing"] = None

        if include_gradcam and meta.get("gradcam_supported", False):
            try:
                with self._inference_lock:
                    result["gradcam"] = generate_gradcam_artifacts(
                        model=model,
                        gray_display_256=gray_256,
                        input_tensor=tensor,
                        model_key=key,
                        target_class=pred_idx,
                        alpha=0.42,
                    )
            except Exception as exc:
                result["gradcam"] = {"error": f"Grad-CAM unavailable: {exc}"}

        result["processing_time_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        return result, 200
