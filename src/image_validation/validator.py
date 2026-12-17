"""Strict medical image file validation (content-based, not extension-only)."""

from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from src.utils.config import (
    ALLOWED_EXTENSIONS,
    ALLOWED_FORMATS,
    MAX_IMAGE_DIM,
    MAX_UPLOAD_SIZE_BYTES,
    MIN_IMAGE_DIM,
)


@dataclass
class ValidationResult:
    valid: bool
    error: Optional[str] = None
    format: Optional[str] = None
    width: int = 0
    height: int = 0
    channels: int = 0
    file_size_bytes: int = 0
    mode: Optional[str] = None
    mean_intensity: float = 0.0
    std_intensity: float = 0.0
    warnings: list[str] | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["warnings"] = self.warnings or []
        return data


def _check_magic_bytes(data: bytes) -> Optional[str]:
    """Detect supported raster format from file header magic bytes."""
    if len(data) < 8:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "JPEG"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "PNG"
    return None


def validate_image_bytes(
    data: bytes,
    filename: str = "",
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> tuple[ValidationResult, Optional[np.ndarray]]:
    """
    Validate raw uploaded bytes and decode to an OpenCV grayscale uint8 array.

    Checks performed:
    1. Non-empty payload and file-size upper bound.
    2. Filename extension check (when provided).
    3. Magic-byte signature check (rejects disguised non-image files).
    4. Pillow header verify + full decode and format check.
    5. Dimension bounds check (prevent degenerate icons or decompression bombs).
    6. OpenCV decode check and contrast/blank-image check.
    """
    warnings: list[str] = []

    if data is None or len(data) == 0:
        return ValidationResult(valid=False, error="Uploaded file is empty (0 bytes)."), None

    file_size = len(data)
    if file_size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        return (
            ValidationResult(
                valid=False,
                error=f"File exceeds maximum allowed size of {max_mb:.1f} MB ({file_size / (1024*1024):.2f} MB received).",
                file_size_bytes=file_size,
            ),
            None,
        )

    if filename:
        ext = Path(filename).suffix.lower()
        if ext and ext not in ALLOWED_EXTENSIONS:
            return (
                ValidationResult(
                    valid=False,
                    error=f"Unsupported file extension '{ext}'. Allowed formats: JPG, JPEG, PNG.",
                    file_size_bytes=file_size,
                ),
                None,
            )

    magic_fmt = _check_magic_bytes(data)
    if magic_fmt not in ALLOWED_FORMATS:
        return (
            ValidationResult(
                valid=False,
                error="File content is not a valid JPEG or PNG image (invalid magic signature).",
                file_size_bytes=file_size,
            ),
            None,
        )

    # Pillow verification (guards against truncated/corrupted structures)
    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
            mode = img.mode
            if fmt not in ALLOWED_FORMATS:
                return (
                    ValidationResult(
                        valid=False,
                        error=f"Unsupported decoded image format '{fmt}'. Only JPEG and PNG are accepted.",
                        file_size_bytes=file_size,
                    ),
                    None,
                )
            # Load pixels completely to detect truncation errors
            img.load()
            arr_pil = np.array(img)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        return (
            ValidationResult(
                valid=False,
                error=f"Image file appears corrupted or unreadable: {exc}",
                file_size_bytes=file_size,
            ),
            None,
        )

    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        return (
            ValidationResult(
                valid=False,
                error=f"Image dimensions ({width}x{height}) are too small. Minimum is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM} pixels.",
                format=fmt,
                width=width,
                height=height,
                file_size_bytes=file_size,
            ),
            None,
        )

    if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
        return (
            ValidationResult(
                valid=False,
                error=f"Image dimensions ({width}x{height}) exceed maximum allowed ({MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} pixels).",
                format=fmt,
                width=width,
                height=height,
                file_size_bytes=file_size,
            ),
            None,
        )

    # Decode via OpenCV to grayscale uint8 matching the training pipeline
    buf = np.frombuffer(data, dtype=np.uint8)
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.size == 0:
        return (
            ValidationResult(
                valid=False,
                error="OpenCV failed to decode image content.",
                format=fmt,
                width=width,
                height=height,
                file_size_bytes=file_size,
            ),
            None,
        )

    channels = 1 if arr_pil.ndim == 2 else int(arr_pil.shape[2])
    mean_val = float(np.mean(gray))
    std_val = float(np.std(gray))

    if std_val < 1.0:
        return (
            ValidationResult(
                valid=False,
                error="Image appears blank or uniform (zero visual contrast).",
                format=fmt,
                width=width,
                height=height,
                channels=channels,
                file_size_bytes=file_size,
                mode=mode,
                mean_intensity=round(mean_val, 2),
                std_intensity=round(std_val, 2),
            ),
            None,
        )

    if width < 128 or height < 128:
        warnings.append(
            f"Low-resolution input ({width}x{height}px). Upscaling to 256x256 may reduce classification fidelity."
        )
    if channels >= 3 and arr_pil.ndim == 3:
        # Check if color image is actually non-grayscale (potential non-radiograph upload)
        r_diff = np.mean(np.abs(arr_pil[:, :, 0].astype(np.float32) - arr_pil[:, :, 1].astype(np.float32)))
        b_diff = np.mean(np.abs(arr_pil[:, :, 1].astype(np.float32) - arr_pil[:, :, 2].astype(np.float32)))
        if max(r_diff, b_diff) > 12.0:
            warnings.append(
                "Input image contains noticeable color saturation. This model was trained exclusively on grayscale pediatric chest X-rays; non-radiograph images yield unreliable scores."
            )

    aspect = width / max(height, 1)
    if aspect < 0.45 or aspect > 2.4:
        warnings.append(
            f"Unusual aspect ratio ({aspect:.2f}). Typical chest radiographs are near-square (0.7–1.5)."
        )

    result = ValidationResult(
        valid=True,
        error=None,
        format=fmt,
        width=int(width),
        height=int(height),
        channels=channels,
        file_size_bytes=file_size,
        mode=mode,
        mean_intensity=round(mean_val, 2),
        std_intensity=round(std_val, 2),
        warnings=warnings,
    )
    return result, gray


def validate_image_path(path: str | Path) -> tuple[ValidationResult, Optional[np.ndarray]]:
    """Validate an image file on disk."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ValidationResult(valid=False, error=f"File does not exist: {p}"), None
    return validate_image_bytes(p.read_bytes(), filename=p.name)
