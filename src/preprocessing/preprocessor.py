"""
Medical image preprocessing pipeline shared between training and inference.

Guarantees identical resizing, grayscale conversion, channel adaptation, and
architecture-specific normalization at both training time and Flask API inference.
"""

from __future__ import annotations

import base64
from typing import Tuple

import cv2
import numpy as np


def resize_grayscale(
    gray_img: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """
    Resize a 2D uint8 grayscale image using area interpolation when shrinking
    (reduces aliasing) or bilinear/cubic interpolation when enlarging.
    """
    if gray_img is None or gray_img.size == 0:
        raise ValueError("Cannot resize empty image array.")
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
    if gray_img.dtype != np.uint8:
        gray_img = np.clip(gray_img, 0, 255).astype(np.uint8)

    h, w = gray_img.shape[:2]
    tw, th = target_size[1], target_size[0]  # target_size is (height, width)
    interp = cv2.INTER_AREA if (h > th or w > tw) else cv2.INTER_LINEAR
    return cv2.resize(gray_img, (tw, th), interpolation=interp)


def preprocess_for_cnn(
    gray_img: np.ndarray,
    target_size: Tuple[int, int] = (256, 256),
    add_batch_dim: bool = True,
) -> np.ndarray:
    """
    Preprocess for the custom grayscale CNN:
      grayscale -> resize (256x256) -> float32 in [0, 1] -> (H, W, 1) [or (1, H, W, 1)].
    """
    resized = resize_grayscale(gray_img, target_size)
    norm = resized.astype(np.float32) / 255.0
    tensor = np.expand_dims(norm, axis=-1)
    if add_batch_dim:
        tensor = np.expand_dims(tensor, axis=0)
    return tensor


def preprocess_for_mobilenet(
    gray_img: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    add_batch_dim: bool = True,
) -> np.ndarray:
    """
    Preprocess for MobileNetV2 transfer learning:
      grayscale -> resize (224x224) -> replicate to 3 channels (H, W, 3) ->
      scale to [-1.0, 1.0] (matching tf.keras.applications.mobilenet_v2.preprocess_input).
    """
    resized = resize_grayscale(gray_img, target_size)
    rgb = np.stack([resized, resized, resized], axis=-1).astype(np.float32)
    # Exact formula of mobilenet_v2.preprocess_input: x / 127.5 - 1.0
    scaled = (rgb / 127.5) - 1.0
    if add_batch_dim:
        scaled = np.expand_dims(scaled, axis=0)
    return scaled


def preprocess_for_resnet(
    gray_img: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    add_batch_dim: bool = True,
) -> np.ndarray:
    """
    Preprocess for ResNet50 transfer learning (ImageNet Caffe BGR mean subtraction):
      grayscale -> resize (224x224) -> 3 channels -> subtract [103.939, 116.779, 123.68].
    """
    resized = resize_grayscale(gray_img, target_size)
    bgr = np.stack([resized, resized, resized], axis=-1).astype(np.float32)
    bgr[..., 0] -= 103.939
    bgr[..., 1] -= 116.779
    bgr[..., 2] -= 123.68
    if add_batch_dim:
        bgr = np.expand_dims(bgr, axis=0)
    return bgr


def preprocess_by_method(
    gray_img: np.ndarray,
    method: str,
    target_size: Tuple[int, int],
    add_batch_dim: bool = True,
) -> np.ndarray:
    """Dispatch preprocessing strictly according to saved model metadata."""
    key = method.lower().strip()
    if key == "cnn_grayscale_0_1":
        return preprocess_for_cnn(gray_img, target_size=target_size, add_batch_dim=add_batch_dim)
    if key == "mobilenetv2_rgb_neg1_1":
        return preprocess_for_mobilenet(gray_img, target_size=target_size, add_batch_dim=add_batch_dim)
    if key == "resnet50_bgr_imagenet_mean":
        return preprocess_for_resnet(gray_img, target_size=target_size, add_batch_dim=add_batch_dim)
    raise ValueError(f"Unknown preprocessing method: '{method}'")


def apply_training_augmentation(
    batch_uint8: np.ndarray,
    rng: np.random.Generator,
    max_rotation_deg: float = 8.0,
    max_shift_frac: float = 0.06,
    max_zoom_frac: float = 0.08,
    brightness_jitter: float = 0.08,
    allow_horizontal_flip: bool = False,
) -> np.ndarray:
    """
    Medically conservative data augmentation applied ONLY to training batches.

    Note on horizontal flipping: Disabled by default (`allow_horizontal_flip=False`)
    because AP chest radiographs have asymmetric anatomy (cardiac silhouette on the
    left, liver dome on the right, gastric bubble on the left). Flipping can synthesize
    anatomically uncommon dextrocardia-like views and confuse clinical laterality cues.
    """
    out = np.empty_like(batch_uint8)
    n, h, w = batch_uint8.shape[:3]
    cx, cy = w * 0.5, h * 0.5

    for i in range(n):
        img = batch_uint8[i]
        angle = float(rng.uniform(-max_rotation_deg, max_rotation_deg))
        scale = float(rng.uniform(1.0 - max_zoom_frac, 1.0 + max_zoom_frac))
        tx = float(rng.uniform(-max_shift_frac, max_shift_frac)) * w
        ty = float(rng.uniform(-max_shift_frac, max_shift_frac)) * h

        mat = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        aug = cv2.warpAffine(
            img,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        if allow_horizontal_flip and rng.random() < 0.5:
            aug = cv2.flip(aug, 1)

        if brightness_jitter > 0:
            factor = float(rng.uniform(1.0 - brightness_jitter, 1.0 + brightness_jitter))
            aug = np.clip(aug.astype(np.float32) * factor, 0, 255).astype(np.uint8)

        out[i] = aug
    return out


def encode_gray_to_png_base64(gray_img: np.ndarray) -> str:
    """Encode a 2D uint8 grayscale image as a data-URI PNG string."""
    ok, buf = cv2.imencode(".png", gray_img)
    if not ok:
        raise RuntimeError("Failed to encode image to PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def encode_bgr_to_png_base64(bgr_img: np.ndarray) -> str:
    """Encode a 3-channel uint8 BGR image as a data-URI PNG string."""
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode BGR image to PNG.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def build_preprocessing_steps_preview(gray_img: np.ndarray, target_size: Tuple[int, int] = (256, 256)) -> dict:
    """Return base64 previews + intensity statistics for the UI preprocessing page."""
    orig_h, orig_w = gray_img.shape[:2]
    resized = resize_grayscale(gray_img, target_size)
    norm_0_1 = resized.astype(np.float32) / 255.0

    # CLAHE-enhanced visualization only (NOT fed to model — shown strictly as contrast reference)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_preview = clahe.apply(resized)

    # Pixel histogram (32 bins in 0..255)
    hist, bin_edges = np.histogram(resized.ravel(), bins=32, range=(0, 256))

    return {
        "original_shape": [int(orig_h), int(orig_w)],
        "resized_shape": [int(target_size[0]), int(target_size[1])],
        "grayscale_shape": [int(target_size[0]), int(target_size[1]), 1],
        "mobilenet_shape": [224, 224, 3],
        "stats": {
            "raw_min": int(np.min(resized)),
            "raw_max": int(np.max(resized)),
            "raw_mean": round(float(np.mean(resized)), 2),
            "raw_std": round(float(np.std(resized)), 2),
            "norm_min": round(float(np.min(norm_0_1)), 4),
            "norm_max": round(float(np.max(norm_0_1)), 4),
            "norm_mean": round(float(np.mean(norm_0_1)), 4),
            "norm_std": round(float(np.std(norm_0_1)), 4),
        },
        "histogram": {
            "counts": [int(c) for c in hist],
            "edges": [int(e) for e in bin_edges],
        },
        "images": {
            "grayscale_resized": encode_gray_to_png_base64(resized),
            "normalized_view": encode_gray_to_png_base64(np.clip(norm_0_1 * 255.0, 0, 255).astype(np.uint8)),
            "contrast_reference_clahe": encode_gray_to_png_base64(clahe_preview),
        },
    }
