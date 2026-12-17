"""
Phase 5 & 6: Download verification, full integrity audit, patient-level leakage check,
compact mmap-friendly dataset caching, sample library curation, and preprocessing figures.

Dataset: Kermany et al. (2018) Chest X-Ray Images (Pneumonia), CC BY 4.0
Mirror:  https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

import cv2
import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    CLASS_NAMES,
    CNN_IMAGE_SIZE,
    DATASET_CACHE_DIR,
    DATASET_METADATA,
    HF_RAW_DIR,
    METRICS_DIR,
    REPORTS_DIR,
    SAMPLE_DATA_DIR,
    VIZ_DIR,
)
from src.preprocessing.preprocessor import apply_training_augmentation, resize_grayscale


PATIENT_PATTERNS = [
    re.compile(r"(person\d+)", re.IGNORECASE),
    re.compile(r"(NORMAL2-IM-\d+)", re.IGNORECASE),
    re.compile(r"(IM-\d+)", re.IGNORECASE),
]


def extract_patient_id(filename: str) -> str | None:
    """Extract anonymized patient group token from Kermany filename conventions."""
    if not filename:
        return None
    for pat in PATIENT_PATTERNS:
        m = pat.search(filename)
        if m:
            return m.group(1).upper()
    return None


def extract_subtype(filename: str, label: int) -> str:
    """Identify NORMAL / BACTERIA / VIRUS subtype from original filename if present."""
    if label == 0:
        return "NORMAL"
    low = (filename or "").lower()
    if "bacteria" in low:
        return "PNEUMONIA_BACTERIA"
    if "virus" in low:
        return "PNEUMONIA_VIRUS"
    return "PNEUMONIA_UNKNOWN"


def inspect_split_shards(split_name: str, shard_paths: list[Path], out_dir: Path):
    """Stream parquet shards row-by-row to avoid excessive RAM usage."""
    records = []
    images_256 = []
    corrupt_count = 0
    missing_count = 0
    widths, heights, modes, formats = [], [], [], []
    subtype_counts = Counter()

    for sp in sorted(shard_paths):
        pf = pq.ParquetFile(sp)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=["image", "label"])
            img_col = table.column("image")
            lbl_col = table.column("label")
            n_rows = table.num_rows
            for i in range(n_rows):
                item = img_col[i].as_py()
                label = int(lbl_col[i].as_py())
                raw_bytes = item.get("bytes") if isinstance(item, dict) else None
                filename = item.get("path", "") if isinstance(item, dict) else ""

                if not raw_bytes:
                    missing_count += 1
                    continue

                sha = hashlib.sha256(raw_bytes).hexdigest()
                try:
                    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                        fmt = (pil_img.format or "UNKNOWN").upper()
                        w, h = pil_img.size
                        mode = pil_img.mode
                        pil_img.load()
                        phash_val = str(imagehash.phash(pil_img.convert("L")))
                except Exception:
                    corrupt_count += 1
                    continue

                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if gray is None or gray.size == 0:
                    corrupt_count += 1
                    continue

                resized = resize_grayscale(gray, CNN_IMAGE_SIZE)
                pid = extract_patient_id(filename)
                subtype = extract_subtype(filename, label)

                widths.append(w)
                heights.append(h)
                modes.append(mode)
                formats.append(fmt)
                subtype_counts[subtype] += 1

                records.append({
                    "split_orig": split_name,
                    "filename": filename,
                    "patient_id": pid,
                    "label": label,
                    "label_name": CLASS_NAMES[label],
                    "subtype": subtype,
                    "sha256": sha,
                    "phash": phash_val,
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "format": fmt,
                    "mean_px": round(float(np.mean(resized)), 2),
                    "std_px": round(float(np.std(resized)), 2),
                })
                images_256.append(resized)
            del table
        print(f"  [{split_name}] processed {sp.name} -> cumulative {len(records)} images", flush=True)

    arr_imgs = np.stack(images_256, axis=0)  # uint8 (N, 256, 256)
    arr_labels = np.array([r["label"] for r in records], dtype=np.int8)

    np.save(out_dir / f"{split_name}_images_256.npy", arr_imgs)
    np.save(out_dir / f"{split_name}_labels.npy", arr_labels)

    summary = {
        "count": len(records),
        "missing_files": missing_count,
        "corrupted_files": corrupt_count,
        "class_distribution": {
            "NORMAL": int(np.sum(arr_labels == 0)),
            "PNEUMONIA": int(np.sum(arr_labels == 1)),
        },
        "subtype_distribution": dict(subtype_counts),
        "formats": dict(Counter(formats)),
        "color_modes": dict(Counter(modes)),
        "width_stats": {
            "min": int(np.min(widths)), "median": int(np.median(widths)),
            "mean": round(float(np.mean(widths)), 1), "max": int(np.max(widths)),
        },
        "height_stats": {
            "min": int(np.min(heights)), "median": int(np.median(heights)),
            "mean": round(float(np.mean(heights)), 1), "max": int(np.max(heights)),
        },
    }
    return records, summary, arr_imgs, arr_labels


def create_patient_grouped_val_split(
    train_records: list[dict],
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Create a deterministic stratified patient-grouped train/val split from official train,
    while excluding any image whose SHA-256 hash or patient ID overlaps the held-out test set.
    """
    rng = np.random.default_rng(seed)

    # Group eligible train indices by (patient_id or sha256 fallback)
    groups_by_label: dict[int, dict[str, list[int]]] = {0: defaultdict(list), 1: defaultdict(list)}
    for idx, rec in enumerate(train_records):
        if rec.get("excluded_leakage"):
            continue
        gid = rec["patient_id"] if rec["patient_id"] else f"HASH_{rec['sha256'][:16]}"
        groups_by_label[rec["label"]][gid].append(idx)

    train_idx: list[int] = []
    val_idx: list[int] = []

    for lbl in (0, 1):
        gids = sorted(groups_by_label[lbl].keys())
        rng.shuffle(gids)
        total_imgs = sum(len(groups_by_label[lbl][g]) for g in gids)
        target_val = int(round(total_imgs * val_fraction))
        cur_val = 0
        for g in gids:
            members = groups_by_label[lbl][g]
            if cur_val < target_val:
                val_idx.extend(members)
                cur_val += len(members)
            else:
                train_idx.extend(members)

    train_idx = np.array(sorted(train_idx), dtype=np.int32)
    val_idx = np.array(sorted(val_idx), dtype=np.int32)

    # Verify zero patient-ID and zero SHA-256 overlap between train_sub and val_sub
    t_pids = {train_records[i]["patient_id"] for i in train_idx if train_records[i]["patient_id"]}
    v_pids = {train_records[i]["patient_id"] for i in val_idx if train_records[i]["patient_id"]}
    t_sha = {train_records[i]["sha256"] for i in train_idx}
    v_sha = {train_records[i]["sha256"] for i in val_idx}

    stats = {
        "train_sub_count": int(len(train_idx)),
        "val_sub_count": int(len(val_idx)),
        "train_sub_normal": int(sum(1 for i in train_idx if train_records[i]["label"] == 0)),
        "train_sub_pneumonia": int(sum(1 for i in train_idx if train_records[i]["label"] == 1)),
        "val_sub_normal": int(sum(1 for i in val_idx if train_records[i]["label"] == 0)),
        "val_sub_pneumonia": int(sum(1 for i in val_idx if train_records[i]["label"] == 1)),
        "unique_train_patients": len(t_pids),
        "unique_val_patients": len(v_pids),
        "train_val_patient_overlap": len(t_pids & v_pids),
        "train_val_exact_hash_overlap": len(t_sha & v_sha),
    }
    return train_idx, val_idx, stats


def save_sample_library(test_images: np.ndarray, test_records: list[dict], per_class: int = 10):
    """
    Save anonymized public sample images from the held-out test split into data/sample/.
    Used by the interactive web demo & virtual simulation (unseen during training).
    """
    for cls in CLASS_NAMES:
        d = SAMPLE_DATA_DIR / cls
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.jpg"):
            old.unlink()

    manifest = []
    rng = np.random.default_rng(2026)

    for lbl, cls in enumerate(CLASS_NAMES):
        candidates = [i for i, r in enumerate(test_records) if r["label"] == lbl]
        # Pick spread across subtypes for PNEUMONIA (mix of bacterial & viral)
        if lbl == 1:
            bact = [i for i in candidates if test_records[i]["subtype"] == "PNEUMONIA_BACTERIA"]
            vir = [i for i in candidates if test_records[i]["subtype"] == "PNEUMONIA_VIRUS"]
            rng.shuffle(bact)
            rng.shuffle(vir)
            chosen = sorted(bact[: per_class // 2] + vir[: per_class - per_class // 2])
            if len(chosen) < per_class:
                extra = [i for i in candidates if i not in chosen]
                chosen = sorted(chosen + extra[: per_class - len(chosen)])
        else:
            rng.shuffle(candidates)
            chosen = sorted(candidates[:per_class])

        for rank, idx in enumerate(chosen, start=1):
            rec = test_records[idx]
            fname = f"SAMPLE_{cls}_{rank:02d}.jpg"
            out_path = SAMPLE_DATA_DIR / cls / fname
            cv2.imwrite(str(out_path), test_images[idx], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            manifest.append({
                "id": f"{cls.lower()}_{rank:02d}",
                "filename": fname,
                "relative_path": f"data/sample/{cls}/{fname}",
                "true_label": cls,
                "true_label_index": lbl,
                "subtype_note": (
                    "Normal radiograph"
                    if cls == "NORMAL"
                    else ("Bacterial pneumonia pattern (source label)" if "BACTERIA" in rec["subtype"] else "Viral pneumonia pattern (source label)")
                ),
                "split_origin": "Held-out official test set (unseen during training)",
                "dataset": DATASET_METADATA["short_name"],
                "license": "CC BY 4.0",
                "original_resolution": f"{rec['width']}x{rec['height']}",
                "sample_resolution": "256x256 grayscale JPEG",
                "test_index": int(idx),
            })

    (SAMPLE_DATA_DIR / "sample_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} public sample images to {SAMPLE_DATA_DIR}")


def generate_preprocessing_visualizations(train_images: np.ndarray, train_records: list[dict]):
    """Generate genuine dataset & preprocessing figures in outputs/visualizations/."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1"})

    # 1. Sample dataset grid (4 Normal, 4 Pneumonia)
    normal_idxs = [i for i, r in enumerate(train_records) if r["label"] == 0][:4]
    pneum_idxs = [i for i, r in enumerate(train_records) if r["label"] == 1][:4]

    fig, axes = plt.subplots(2, 4, figsize=(12, 6.2), facecolor="#ffffff")
    fig.suptitle("Kermany et al. (2018) Chest X-Ray Dataset — Sample Radiographs (256×256 Grayscale)",
                 fontsize=13, fontweight="bold", color="#0f172a", y=0.98)
    for col, idx in enumerate(normal_idxs):
        axes[0, col].imshow(train_images[idx], cmap="gray", vmin=0, vmax=255)
        axes[0, col].set_title(f"NORMAL #{col+1}\n({train_records[idx]['width']}×{train_records[idx]['height']} orig)", fontsize=9, color="#0f766e")
        axes[0, col].axis("off")
    for col, idx in enumerate(pneum_idxs):
        sub = "Bacterial" if "BACTERIA" in train_records[idx]["subtype"] else "Viral"
        axes[1, col].imshow(train_images[idx], cmap="gray", vmin=0, vmax=255)
        axes[1, col].set_title(f"PNEUMONIA ({sub})\n({train_records[idx]['width']}×{train_records[idx]['height']} orig)", fontsize=9, color="#b91c1c")
        axes[1, col].axis("off")
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(0.5, 0.005, "Source: Public CC BY 4.0 research dataset (Mendeley Data V2, doi:10.17632/rscbjbr9sj.2) — De-identified pediatric AP radiographs",
             ha="center", fontsize=8, color="#64748b")
    fig.savefig(VIZ_DIR / "sample_dataset_grid.png", dpi=160)
    plt.close(fig)

    # 2. Preprocessing pipeline stages on one real radiograph
    sample_idx = pneum_idxs[0]
    raw_gray = train_images[sample_idx]
    norm_img = raw_gray.astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(raw_gray)

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8), facecolor="#ffffff")
    fig.suptitle("Medical Image Preprocessing Pipeline (Real Training Sample)", fontsize=13, fontweight="bold", color="#0f172a")
    stages = [
        (raw_gray, "1. Resized Grayscale\n(256×256 uint8, [0, 255])", "gray", 0, 255),
        (norm_img, "2. Normalized Tensor\n(float32, [0.0, 1.0])", "gray", 0, 1),
        (clahe, "3. CLAHE View Only\n(Visual contrast reference)", "gray", 0, 255),
    ]
    for ax, (im, title, cmap, vmin, vmax) in zip(axes[:3], stages):
        ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=9.5, color="#1e293b")
        ax.axis("off")
    axes[3].hist(norm_img.ravel(), bins=32, range=(0, 1), color="#0284c7", alpha=0.85, edgecolor="white")
    axes[3].set_title("4. Normalized Pixel Histogram\n(mean={:.3f}, std={:.3f})".format(norm_img.mean(), norm_img.std()), fontsize=9.5, color="#1e293b")
    axes[3].set_xlabel("Pixel Intensity [0–1]", fontsize=8.5)
    axes[3].set_ylabel("Pixel Count", fontsize=8.5)
    axes[3].grid(alpha=0.25)
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(VIZ_DIR / "preprocessing_pipeline.png", dpi=160)
    plt.close(fig)

    # 3. Training-only conservative augmentation examples
    rng = np.random.default_rng(7)
    aug_batch = apply_training_augmentation(np.repeat(raw_gray[None, ...], 5, axis=0), rng)
    fig, axes = plt.subplots(1, 6, figsize=(14.5, 3.0), facecolor="#ffffff")
    fig.suptitle("Training-Only Conservative Data Augmentation (No Horizontal Flip for Anatomical Preservation)",
                 fontsize=12, fontweight="bold", color="#0f172a")
    axes[0].imshow(raw_gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Original\n(unaugmented)", fontsize=9, fontweight="bold", color="#0f766e")
    axes[0].axis("off")
    for k in range(5):
        axes[k + 1].imshow(aug_batch[k], cmap="gray", vmin=0, vmax=255)
        axes[k + 1].set_title(f"Augmented #{k+1}\n(rot±8°, zoom±8%)", fontsize=8.5, color="#334155")
        axes[k + 1].axis("off")
    fig.tight_layout(rect=[0, 0.02, 1, 0.88])
    fig.savefig(VIZ_DIR / "augmentation_examples.png", dpi=160)
    plt.close(fig)


def generate_class_distribution_chart(report: dict):
    """Plot class distribution across train_sub, val_sub, official_val, and test."""
    splits = ["Train Sub\n(patient-grouped)", "Val Sub\n(patient-grouped)", "Official Val\n(source)", "Test\n(held-out)"]
    sp = report["splits_after_leakage_mitigation"]
    normal_counts = [sp["train_sub"]["NORMAL"], sp["val_sub"]["NORMAL"], sp["official_val"]["NORMAL"], sp["test"]["NORMAL"]]
    pneum_counts = [sp["train_sub"]["PNEUMONIA"], sp["val_sub"]["PNEUMONIA"], sp["official_val"]["PNEUMONIA"], sp["test"]["PNEUMONIA"]]

    x = np.arange(len(splits))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor="#ffffff")
    b1 = ax.bar(x - w / 2, normal_counts, w, label="NORMAL (0)", color="#0d9488")
    b2 = ax.bar(x + w / 2, pneum_counts, w, label="PNEUMONIA (1)", color="#dc2626")
    ax.set_title("Dataset Class Distribution Across Splits (Kermany et al., 2018)", fontsize=12.5, fontweight="bold", color="#0f172a")
    ax.set_ylabel("Number of Radiographs")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 35, f"{int(h)}", ha="center", va="bottom", fontsize=8.5, color="#1e293b")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "class_distribution.png", dpi=160)
    plt.close(fig)


def main():
    DATASET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    train_shards = sorted(HF_RAW_DIR.glob("train-*.parquet"))
    val_shards = sorted(HF_RAW_DIR.glob("validation-*.parquet"))
    test_shards = sorted(HF_RAW_DIR.glob("test-*.parquet"))

    if not train_shards or not test_shards:
        raise FileNotFoundError(
            f"Raw parquet shards not found in {HF_RAW_DIR}. Run scripts/download_dataset.py first."
        )

    print("=== Inspecting official splits ===")
    test_recs, test_sum, test_imgs, test_lbls = inspect_split_shards("test", test_shards, DATASET_CACHE_DIR)
    val_recs, val_sum, val_imgs, val_lbls = inspect_split_shards("official_val", val_shards, DATASET_CACHE_DIR)
    train_recs, train_sum, train_imgs, train_lbls = inspect_split_shards("train", train_shards, DATASET_CACHE_DIR)

    # Check exact SHA-256 duplicates within and across splits
    test_sha = {r["sha256"] for r in test_recs}
    val_sha = {r["sha256"] for r in val_recs}
    train_sha_counter = Counter(r["sha256"] for r in train_recs)
    train_intra_dups = sum(v - 1 for v in train_sha_counter.values() if v > 1)
    test_intra_dups = sum(v - 1 for v in Counter(r["sha256"] for r in test_recs).values() if v > 1)

    train_test_exact_overlap_idx = [i for i, r in enumerate(train_recs) if r["sha256"] in test_sha]
    val_test_exact_overlap_idx = [i for i, r in enumerate(val_recs) if r["sha256"] in test_sha]
    train_val_exact_overlap_idx = [i for i, r in enumerate(train_recs) if r["sha256"] in val_sha]

    # Check patient-ID extraction & overlap across official splits
    train_pids = {r["patient_id"] for r in train_recs if r["patient_id"]}
    val_pids = {r["patient_id"] for r in val_recs if r["patient_id"]}
    test_pids = {r["patient_id"] for r in test_recs if r["patient_id"]}
    train_with_pid = sum(1 for r in train_recs if r["patient_id"])
    test_with_pid = sum(1 for r in test_recs if r["patient_id"])

    # Note: IM-XXXX / personX tokens can collide across NORMAL vs PNEUMONIA namespaces if prefix differs;
    # include class prefix for accurate patient identity check!
    def scoped_pid(r: dict) -> str | None:
        if not r["patient_id"]:
            return None
        return f"{r['label_name']}::{r['patient_id']}"

    t_spids = {scoped_pid(r) for r in train_recs if scoped_pid(r)}
    v_spids = {scoped_pid(r) for r in val_recs if scoped_pid(r)}
    te_spids = {scoped_pid(r) for r in test_recs if scoped_pid(r)}
    train_test_pid_overlap = sorted(t_spids & te_spids)

    # Check label vs filename heuristic sanity
    label_filename_mismatches = 0
    for r in train_recs + val_recs + test_recs:
        low = (r["filename"] or "").lower()
        if r["label"] == 1 and ("normal" in low and "bacteria" not in low and "virus" not in low):
            label_filename_mismatches += 1
        elif r["label"] == 0 and ("bacteria" in low or "virus" in low):
            label_filename_mismatches += 1

    # Check near-duplicates (exact phash match) between train and test
    test_phashes = {r["phash"] for r in test_recs}
    train_test_phash_overlap = sum(1 for r in train_recs if r["phash"] in test_phashes)

    # Flag exact SHA-256 overlaps & within-train duplicates & scoped patient overlaps with test
    seen_train_sha = set()
    excluded_exact_test_overlap = 0
    excluded_pid_test_overlap = 0
    excluded_train_dup = 0
    for r in train_recs:
        r["excluded_leakage"] = False
        spid = scoped_pid(r)
        if r["sha256"] in test_sha:
            r["excluded_leakage"] = True
            excluded_exact_test_overlap += 1
        elif spid and spid in te_spids:
            r["excluded_leakage"] = True
            excluded_pid_test_overlap += 1
        elif r["sha256"] in seen_train_sha:
            r["excluded_leakage"] = True
            excluded_train_dup += 1
        else:
            seen_train_sha.add(r["sha256"])

    # Also update train_recs patient_id to scoped version for leak-free train_sub/val_sub split
    for r in train_recs:
        r["patient_id_raw"] = r["patient_id"]
        r["patient_id"] = scoped_pid(r)

    train_sub_idx, val_sub_idx, split_stats = create_patient_grouped_val_split(train_recs, val_fraction=0.15, seed=42)

    np.save(DATASET_CACHE_DIR / "train_sub_idx.npy", train_sub_idx)
    np.save(DATASET_CACHE_DIR / "val_sub_idx.npy", val_sub_idx)

    # Compute exact class weights from train_sub ONLY (balanced formula)
    n_tot = len(train_sub_idx)
    n0 = split_stats["train_sub_normal"]
    n1 = split_stats["train_sub_pneumonia"]
    class_weights = {
        "0": round(n_tot / (2.0 * max(n0, 1)), 4),
        "1": round(n_tot / (2.0 * max(n1, 1)), 4),
    }

    report = {
        "dataset": DATASET_METADATA,
        "official_splits": {
            "train": train_sum,
            "official_val": val_sum,
            "test": test_sum,
            "total_images": train_sum["count"] + val_sum["count"] + test_sum["count"],
        },
        "integrity_and_leakage_audit": {
            "train_filenames_with_patient_id": train_with_pid,
            "test_filenames_with_patient_id": test_with_pid,
            "unique_raw_train_patient_tokens": len(train_pids),
            "unique_raw_val_patient_tokens": len(val_pids),
            "unique_raw_test_patient_tokens": len(test_pids),
            "scoped_train_test_patient_overlap_count": len(train_test_pid_overlap),
            "scoped_train_test_patient_overlap_sample": train_test_pid_overlap[:10],
            "train_intra_exact_duplicates": train_intra_dups,
            "test_intra_exact_duplicates": test_intra_dups,
            "train_test_exact_sha256_overlap": len(train_test_exact_overlap_idx),
            "official_val_test_exact_sha256_overlap": len(val_test_exact_overlap_idx),
            "train_official_val_exact_sha256_overlap": len(train_val_exact_overlap_idx),
            "train_test_identical_phash_matches": train_test_phash_overlap,
            "label_filename_mismatches": label_filename_mismatches,
            "mitigation_applied": {
                "excluded_from_train_exact_test_overlap": excluded_exact_test_overlap,
                "excluded_from_train_patient_test_overlap": excluded_pid_test_overlap,
                "excluded_from_train_intra_duplicates": excluded_train_dup,
                "reason": (
                    "Official validation split has only 16 images (insufficient for reliable "
                    "early stopping/thresholding). Official test split (624 images) is strictly "
                    "held out; any training image matching a test SHA-256 hash, test scoped patient ID, "
                    "or intra-train duplicate was excluded prior to a stratified patient-grouped 85/15 "
                    "split of the remaining training pool."
                ),
            },
            "patient_id_limitation_note": (
                "Filename-derived tokens (e.g., IM-XXXX, personXX) are anonymized identifiers within "
                "each class folder; cross-folder reuse of generic numeric tokens cannot be ruled out "
                "without hospital MRN metadata, so exact SHA-256 and perceptual hash (pHash) overlap "
                "checks were run in addition to scoped patient-ID grouping."
            ),
        },
        "splits_after_leakage_mitigation": {
            "train_sub": {"NORMAL": split_stats["train_sub_normal"], "PNEUMONIA": split_stats["train_sub_pneumonia"], "total": split_stats["train_sub_count"]},
            "val_sub": {"NORMAL": split_stats["val_sub_normal"], "PNEUMONIA": split_stats["val_sub_pneumonia"], "total": split_stats["val_sub_count"]},
            "official_val": val_sum["class_distribution"] | {"total": val_sum["count"]},
            "test": test_sum["class_distribution"] | {"total": test_sum["count"]},
            "split_verification": split_stats,
        },
        "class_weights_train_sub": class_weights,
        "preprocessing_config": {
            "cnn_target_size": list(CNN_IMAGE_SIZE),
            "cnn_channels": 1,
            "cnn_normalization": "pixel / 255.0 -> float32 [0.0, 1.0]",
            "mobilenet_target_size": [224, 224],
            "mobilenet_channels": 3,
            "mobilenet_normalization": "grayscale replicated to RGB, scaled to [-1.0, 1.0]",
            "augmentation_train_only": {
                "rotation_deg": "±8°",
                "shift_frac": "±6%",
                "zoom_frac": "±8%",
                "brightness_jitter": "±8%",
                "horizontal_flip": False,
                "horizontal_flip_rationale": "Disabled to preserve thoracic cardiac/liver anatomical laterality in AP radiographs.",
            },
        },
    }

    (METRICS_DIR / "dataset_inspection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (REPORTS_DIR / "dataset_inspection_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    save_sample_library(test_imgs, test_recs, per_class=10)
    generate_preprocessing_visualizations(train_imgs, train_recs)
    generate_class_distribution_chart(report)

    print("\n=== DATASET INSPECTION SUMMARY ===")
    print(json.dumps({
        "total_images": report["official_splits"]["total_images"],
        "train_orig": train_sum["class_distribution"],
        "official_val": val_sum["class_distribution"],
        "test_held_out": test_sum["class_distribution"],
        "intra_train_dups": train_intra_dups,
        "train_test_exact_sha_overlap": len(train_test_exact_overlap_idx),
        "train_test_phash_overlap": train_test_phash_overlap,
        "train_test_scoped_pid_overlap": len(train_test_pid_overlap),
        "label_filename_mismatches": label_filename_mismatches,
        "split_after_mitigation": report["splits_after_leakage_mitigation"],
        "class_weights": class_weights,
    }, indent=2))


if __name__ == "__main__":
    main()
