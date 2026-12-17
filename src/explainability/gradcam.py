"""
Grad-CAM (Gradient-weighted Class Activation Mapping) explainability module.

Works cleanly with BOTH:
  - CustomGrayscaleCNN (target layer: 'gradcam_conv_layer', 16x16 feature map)
  - MobileNetV2_Transfer (nested functional backbone 'mobilenetv2_1.00_224', target layer: 'out_relu', 7x7 feature map)

Safety note: Heatmaps visualize relative model sensitivity only and MUST NOT be
presented as proof of disease or clinically validated lesion localization.
"""

from __future__ import annotations

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import numpy as np
import tensorflow as tf

from src.preprocessing.preprocessor import encode_bgr_to_png_base64, encode_gray_to_png_base64


def _find_mobilenet_submodel(model: tf.keras.Model):
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and "mobilenet" in layer.name.lower():
            return layer
    return None


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    input_tensor: np.ndarray,
    model_key: str,
    target_class: int = 1,
) -> np.ndarray:
    """
    Compute a normalized 2D Grad-CAM heatmap in [0.0, 1.0].

    For sigmoid binary models:
      - target_class == 1 (PNEUMONIA): gradient of output probability p
      - target_class == 0 (NORMAL):    gradient of (1 - p)
    """
    inp = tf.cast(input_tensor, tf.float32)

    if "mobilenet" in model_key.lower():
        sub = _find_mobilenet_submodel(model)
        if sub is None:
            raise ValueError("MobileNetV2 submodel layer not found inside loaded model.")
        # Build explicit step-through graph with GradientTape so nested backbone works reliably in Keras 3
        with tf.GradientTape() as tape:
            conv_outputs = sub(inp, training=False)
            tape.watch(conv_outputs)
            x = conv_outputs
            passed_sub = False
            for layer in model.layers:
                if layer is sub:
                    passed_sub = True
                    continue
                if passed_sub:
                    x = layer(x, training=False)
            prob = x[:, 0]
            score = prob if target_class == 1 else (1.0 - prob)
        grads = tape.gradient(score, conv_outputs)
    else:
        conv_layer = None
        for name in ("gradcam_conv_layer", "conv4"):
            try:
                conv_layer = model.get_layer(name)
                break
            except ValueError:
                continue
        if conv_layer is None:
            conv_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Conv2D)]
            if not conv_layers:
                raise ValueError("No Conv2D layer found for Grad-CAM.")
            conv_layer = conv_layers[-1]

        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(inp, training=False)
            prob = preds[:, 0]
            score = prob if target_class == 1 else (1.0 - prob)
        grads = tape.gradient(score, conv_outputs)

    if grads is None:
        raise RuntimeError("Failed to compute gradients for Grad-CAM.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_map = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0.0)
    max_val = float(tf.reduce_max(heatmap))
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    return heatmap.numpy().astype(np.float32)


def generate_gradcam_artifacts(
    model: tf.keras.Model,
    gray_display_256: np.ndarray,
    input_tensor: np.ndarray,
    model_key: str,
    target_class: int = 1,
    alpha: float = 0.42,
) -> dict:
    """Return raw heatmap, colored heatmap, overlay PNGs (base64), and metadata."""
    hm = compute_gradcam_heatmap(model, input_tensor, model_key=model_key, target_class=target_class)
    h, w = gray_display_256.shape[:2]
    hm_resized = cv2.resize(hm, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)
    hm_uint8 = np.uint8(255 * hm_resized)

    # Jet colormap matches standard radiology attention demonstrations
    heatmap_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    gray_bgr = cv2.cvtColor(gray_display_256, cv2.COLOR_GRAY2BGR)
    overlay_bgr = cv2.addWeighted(gray_bgr, 1.0 - alpha, heatmap_bgr, alpha, 0)

    return {
        "heatmap_png": encode_bgr_to_png_base64(heatmap_bgr),
        "overlay_png": encode_bgr_to_png_base64(overlay_bgr),
        "original_png": encode_gray_to_png_base64(gray_display_256),
        "target_class_index": int(target_class),
        "target_class_name": "PNEUMONIA" if target_class == 1 else "NORMAL",
        "heatmap_resolution": [int(hm.shape[0]), int(hm.shape[1])],
        "peak_activation": round(float(np.max(hm_resized)), 4),
        "mean_activation": round(float(np.mean(hm_resized)), 4),
        "limitation_notice": (
            "Model attention visualization only (Grad-CAM). Highlighted regions indicate pixels "
            "that most influenced the model's numerical score — they are NOT proof of disease "
            "and must NOT be interpreted as clinically confirmed abnormalities."
        ),
    }
