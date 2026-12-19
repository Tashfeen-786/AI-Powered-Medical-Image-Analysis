#!/usr/bin/env python3
"""Build and verify a clean, reproducible Project 4 release archive.

The package includes the complete app, trained model artifacts, public sample
images, reports, screenshots, PowerPoint presentation, documentation, and
custom All Rights Reserved LICENSE. Runtime state and local secrets are excluded.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import zipfile

from PIL import Image

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = "AI-Powered-Medical-Image-Analysis"

REQUIRED_FILES = (
    ".env.example",
    ".gitignore",
    "LICENSE",
    "README.md",
    "requirements.txt",
    "main.py",
    "backend/app.py",
    "backend/db/database.py",
    "src/prediction/engine.py",
    "src/image_validation/validator.py",
    "models/active_model_metadata.json",
    "models/custom_cnn_256.keras",
    "models/mobilenetv2_224.keras",
    "data/sample/sample_manifest.json",
    "tests/test_suite.py",
    "docs/DEPLOYMENT_GUIDE.md",
    "docs/TEST_REPORT.md",
    "presentation/AI_Powered_Medical_Image_Analysis_Mohammad_Tashfeen.pptx",
    ".github/workflows/project4-quality.yml",
)


def is_excluded(path: pathlib.Path) -> bool:
    parts = set(path.parts)
    if parts & {
        ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
        ".mypy_cache", ".ruff_cache", ".cache", "node_modules",
        "dist", "build", ".idea",
    }:
        return True

    name = path.name
    lowered = name.lower()
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    if lowered in {".ds_store", "thumbs.db"}:
        return True
    if lowered.endswith((".pyc", ".pyo", ".db", ".sqlite", ".sqlite3", ".log")):
        return True
    if path.parts and path.parts[0] in {"data"} and len(path.parts) >= 2:
        if path.parts[1] in {"raw", "processed"} and name != ".gitkeep":
            return True
    return False


def collect_files() -> list[pathlib.Path]:
    files = [
        path for path in PROJECT_ROOT.rglob("*")
        if path.is_file() and not is_excluded(path.relative_to(PROJECT_ROOT))
    ]
    return sorted(files, key=lambda p: p.relative_to(PROJECT_ROOT).as_posix().lower())


def verify_release(archive_path: pathlib.Path) -> dict:
    with zipfile.ZipFile(archive_path, "r") as archive:
        bad_member = archive.testzip()
        if bad_member:
            raise RuntimeError(f"ZIP CRC error in {bad_member}")

        members = [name for name in archive.namelist() if not name.endswith("/")]
        if len(members) != len(set(members)):
            raise RuntimeError("Archive contains duplicate file paths.")

        prefix = ARCHIVE_ROOT + "/"
        relative = {
            name[len(prefix):] for name in members
            if name.startswith(prefix)
        }
        if len(relative) != len(members):
            raise RuntimeError("Archive contains an unexpected root or path.")

        missing = sorted(set(REQUIRED_FILES) - relative)
        if missing:
            raise RuntimeError("Required release files are missing: " + ", ".join(missing))

        for name in members:
            path = pathlib.PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise RuntimeError(f"Unsafe archive path: {name}")
            if path.name == ".env" or path.name.startswith(".env.") and path.name != ".env.example":
                raise RuntimeError(f"Secret environment file found: {name}")
            if path.suffix.lower() in {".db", ".sqlite", ".sqlite3", ".pyc", ".pyo", ".log"}:
                raise RuntimeError(f"Runtime/cache file found: {name}")
            if set(path.parts) & {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}:
                raise RuntimeError(f"Development/cache directory found: {name}")

        screenshot_names = [
            name for name in members
            if name.startswith(prefix + "screenshots/") and name.lower().endswith(".png")
        ]
        if len(screenshot_names) < 24:
            raise RuntimeError(f"Expected at least 24 application screenshots, found {len(screenshot_names)}.")

        image_names = [
            name for name in members
            if pathlib.PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
        ]
        for name in image_names:
            with archive.open(name) as stream:
                with Image.open(stream) as image:
                    image.verify()

        pptx_names = [name for name in members if name.lower().endswith(".pptx")]
        if len(pptx_names) != 1:
            raise RuntimeError(f"Expected one PowerPoint deck, found {len(pptx_names)}.")
        with archive.open(pptx_names[0]) as stream:
            pptx_bytes = stream.read()
        import io
        with zipfile.ZipFile(io.BytesIO(pptx_bytes), "r") as pptx:
            if pptx.testzip():
                raise RuntimeError("PowerPoint package has a CRC error.")
            slides = [
                name for name in pptx.namelist()
                if name.startswith("ppt/slides/slide") and name.endswith(".xml")
            ]
        if len(slides) != 15:
            raise RuntimeError(f"Expected 15 PowerPoint slides, found {len(slides)}.")

        model_names = [name for name in members if name.lower().endswith(".keras")]
        if len(model_names) < 2:
            raise RuntimeError("Both trained Keras model files must be included.")
        for name in model_names:
            with archive.open(name) as stream:
                model_bytes = stream.read()
            import io
            with zipfile.ZipFile(io.BytesIO(model_bytes), "r") as model:
                if model.testzip() or "config.json" not in model.namelist():
                    raise RuntimeError(f"Invalid Keras model archive: {name}")

    return {
        "status": "passed",
        "archive": archive_path.name,
        "size_bytes": archive_path.stat().st_size,
        "files": len(members),
        "screenshots": len(screenshot_names),
        "images_verified": len(image_names),
        "keras_models_verified": len(model_names),
        "powerpoint_slides": len(slides),
        "zip_crc": "passed",
        "license_included": "LICENSE" in relative,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=PROJECT_ROOT.parent / f"{ARCHIVE_ROOT}_VERIFIED.zip",
        help="output ZIP path (default: a sibling of the project folder)",
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    files = collect_files()
    relative_names = {path.relative_to(PROJECT_ROOT).as_posix() for path in files}
    missing = sorted(set(REQUIRED_FILES) - relative_names)
    if missing:
        raise SystemExit("Cannot package: missing required files: " + ", ".join(missing))

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.comment = b"Project 4 verified release package"
        for path in files:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
            archive.write(path, f"{ARCHIVE_ROOT}/{relative}")

    report = verify_release(output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
