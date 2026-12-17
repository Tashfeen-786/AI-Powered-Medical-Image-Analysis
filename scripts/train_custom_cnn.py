"""
Train Custom Grayscale CNN baseline (Option A, PDF-aligned) on 256x256x1 chest X-rays.

Uses:
  - Exact 256x256x1 grayscale input normalized to [0.0, 1.0]
  - Stride-2 initial Conv2D stem (keeps CPU memory/compute practical) + 3 Conv-BN-MaxPool blocks
  - GlobalAveragePooling2D + Dense(64) + Dropout(0.4) + Sigmoid
  - Medically conservative training-only augmentation (NO horizontal flip)
  - Balanced class weights computed from train_sub ONLY
  - EarlyStopping & ReduceLROnPlateau monitored on val_sub ONLY
  - Threshold tuned on val_sub ONLY; official test set (624) strictly held out
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluator import (
    compute_binary_metrics,
    find_optimal_threshold_on_validation,
    save_training_curves,
)
from src.models.architectures import build_custom_cnn
from src.preprocessing.preprocessor import apply_training_augmentation
from src.utils.config import (
    CHARTS_DIR,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    CNN_IMAGE_SIZE,
    DATASET_CACHE_DIR,
    INDEX_TO_CLASS,
    METRICS_DIR,
    MODELS_DIR,
)


def make_batch_arrays(imgs_mmap: np.ndarray, indices: np.ndarray, augment: bool, rng: np.random.Generator | None):
    raw = np.array([imgs_mmap[i] for i in indices], dtype=np.uint8)
    if augment and rng is not None:
        raw = apply_training_augmentation(raw, rng)
    x = np.expand_dims(raw.astype(np.float32) / 255.0, axis=-1)
    return x


def eval_model_batched(model: tf.keras.Model, imgs_mmap: np.ndarray, indices: np.ndarray | None, batch_size: int = 32):
    idxs = np.arange(len(imgs_mmap)) if indices is None else np.asarray(indices)
    probs = np.empty(len(idxs), dtype=np.float32)
    for s in range(0, len(idxs), batch_size):
        b_idx = idxs[s : s + batch_size]
        x = make_batch_arrays(imgs_mmap, b_idx, augment=False, rng=None)
        probs[s : s + len(b_idx)] = model.predict(x, batch_size=len(b_idx), verbose=0).ravel()
    return probs


def main():
    tf.keras.utils.set_random_seed(42)
    rng = np.random.default_rng(42)

    train_imgs = np.load(DATASET_CACHE_DIR / "train_images_256.npy", mmap_mode="r")
    train_lbls = np.load(DATASET_CACHE_DIR / "train_labels.npy")
    train_sub_idx = np.load(DATASET_CACHE_DIR / "train_sub_idx.npy")
    val_sub_idx = np.load(DATASET_CACHE_DIR / "val_sub_idx.npy")
    off_val_imgs = np.load(DATASET_CACHE_DIR / "official_val_images_256.npy", mmap_mode="r")
    off_val_lbls = np.load(DATASET_CACHE_DIR / "official_val_labels.npy")
    test_imgs = np.load(DATASET_CACHE_DIR / "test_images_256.npy", mmap_mode="r")
    test_lbls = np.load(DATASET_CACHE_DIR / "test_labels.npy")

    y_val = train_lbls[val_sub_idx].astype(np.float32)
    y_off_val = off_val_lbls.astype(np.float32)
    y_test = test_lbls.astype(np.float32)

    # Balanced class weights from train_sub ONLY
    y_tr_all = train_lbls[train_sub_idx].astype(np.float32)
    n0 = int(np.sum(y_tr_all == 0))
    n1 = int(np.sum(y_tr_all == 1))
    n_tot = len(y_tr_all)
    w0 = n_tot / (2.0 * n0)
    w1 = n_tot / (2.0 * n1)
    class_weight = {0: w0, 1: w1}

    model = build_custom_cnn(input_shape=(256, 256, 1), dropout_rate=0.4, learning_rate=1e-3)
    print(f"CustomGrayscaleCNN params: {model.count_params():,}", flush=True)

    # Use manual epoch loop over shuffled mmap batches to stay well below 1.2 GB RAM
    # and print live epoch timing; apply class weights via sample_weight per batch
    batch_size = 16
    epochs = 12
    patience = 4
    best_val_loss = float("inf")
    wait = 0
    best_weights = None
    history = {"loss": [], "accuracy": [], "auc": [], "val_loss": [], "val_accuracy": [], "val_auc": []}
    lr = 1e-3
    lr_wait = 0

    t_start = time.time()
    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        perm = train_sub_idx.copy()
        rng.shuffle(perm)
        # Use 252 batches = full 4,024 images? Check timing after epoch 1!
        # Full epoch with stride-2 stem is fast (~30-45s on 2 vCPUs)
        steps = (len(perm) + batch_size - 1) // batch_size
        ep_loss, ep_acc, ep_auc = [], [], []
        for step in range(steps):
            b_idx = perm[step * batch_size : (step + 1) * batch_size]
            x_b = make_batch_arrays(train_imgs, b_idx, augment=True, rng=rng)
            y_b = train_lbls[b_idx].astype(np.float32)
            sw_b = np.where(y_b == 0, w0, w1).astype(np.float32)
            metrics_out = model.train_on_batch(x_b, y_b, sample_weight=sw_b, return_dict=True)
            ep_loss.append(float(metrics_out["loss"]))
            ep_acc.append(float(metrics_out["accuracy"]))
            ep_auc.append(float(metrics_out["auc"]))

        # Evaluate on val_sub without augmentation
        val_probs = eval_model_batched(model, train_imgs, val_sub_idx, batch_size=32)
        eps = 1e-7
        vp_clip = np.clip(val_probs, eps, 1.0 - eps)
        val_loss = float(-np.mean(y_val * np.log(vp_clip) + (1.0 - y_val) * np.log(1.0 - vp_clip)))
        val_acc = float(np.mean((val_probs >= 0.5).astype(int) == y_val.astype(int)))
        from sklearn.metrics import roc_auc_score
        val_auc = float(roc_auc_score(y_val, val_probs))

        tr_loss = float(np.mean(ep_loss))
        tr_acc = float(np.mean(ep_acc))
        tr_auc = float(np.mean(ep_auc))

        history["loss"].append(round(tr_loss, 5))
        history["accuracy"].append(round(tr_acc, 5))
        history["auc"].append(round(tr_auc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_accuracy"].append(round(val_acc, 5))
        history["val_auc"].append(round(val_auc, 5))

        print(
            f"Epoch {ep:02d}/{epochs} ({time.time() - ep_t0:.1f}s, lr={lr:.1e}) | "
            f"loss={tr_loss:.4f} acc={tr_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_auc={val_auc:.4f}",
            flush=True,
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_weights = model.get_weights()
            wait = 0
            lr_wait = 0
        else:
            wait += 1
            lr_wait += 1
            if lr_wait >= 2 and lr > 1e-5:
                lr *= 0.5
                model.optimizer.learning_rate.assign(lr)
                print(f"  -> ReduceLROnPlateau: lr -> {lr:.2e}", flush=True)
                lr_wait = 0
            if wait >= patience:
                print(f"  -> EarlyStopping triggered at epoch {ep}", flush=True)
                break

    if best_weights is not None:
        model.set_weights(best_weights)
    total_train_time_s = round(time.time() - t_start, 2)

    # Single-image CPU latency
    x_one = make_batch_arrays(test_imgs, np.array([0]), augment=False, rng=None)
    _ = model.predict(x_one, verbose=0)
    lat = []
    for k in range(5):
        xk = make_batch_arrays(test_imgs, np.array([k]), augment=False, rng=None)
        t0 = time.time()
        _ = model.predict(xk, verbose=0)
        lat.append((time.time() - t0) * 1000.0)
    avg_infer_ms = round(float(np.mean(lat)), 1)

    model_path = MODELS_DIR / "custom_cnn_256.keras"
    model.save(model_path)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    print(f"Saved {model_path} ({model_size_mb} MB) | avg single-image infer={avg_infer_ms} ms", flush=True)

    # Predictions & validation-only threshold tuning
    val_prob = eval_model_batched(model, train_imgs, val_sub_idx, batch_size=32)
    off_val_prob = eval_model_batched(model, off_val_imgs, None, batch_size=16)
    test_prob = eval_model_batched(model, test_imgs, None, batch_size=32)

    thr_info = find_optimal_threshold_on_validation(y_val, val_prob)
    sel_thr = thr_info["selected_threshold"]

    val_metrics = compute_binary_metrics(y_val, val_prob, threshold=sel_thr)
    off_val_metrics = compute_binary_metrics(y_off_val, off_val_prob, threshold=sel_thr)
    test_metrics_tuned = compute_binary_metrics(y_test, test_prob, threshold=sel_thr)
    test_metrics_05 = compute_binary_metrics(y_test, test_prob, threshold=0.5)

    np.save(METRICS_DIR / "custom_cnn_test_probs.npy", test_prob)
    np.save(METRICS_DIR / "custom_cnn_val_probs.npy", val_prob)
    save_training_curves(history, "Custom Grayscale CNN (256×256)", str(CHARTS_DIR / "custom_cnn"))

    meta = {
        "model_key": "custom_cnn_256",
        "display_name": "Custom Grayscale CNN (256×256)",
        "version": "1.0.0",
        "architecture": "4× [Conv2D-BN-MaxPool] (stride-2 stem) + GAP + Dense(64, ReLU) + Dropout(0.4) + Dense(1, Sigmoid)",
        "framework": f"TensorFlow {tf.__version__} / Keras {tf.keras.__version__}",
        "model_file": "models/custom_cnn_256.keras",
        "model_size_mb": model_size_mb,
        "total_params": int(model.count_params()),
        "trainable_params": int(sum(int(np.prod(v.shape)) for v in model.trainable_weights)),
        "input_shape": [256, 256, 1],
        "channel_format": "Grayscale (1 channel)",
        "preprocessing_method": "cnn_grayscale_0_1",
        "preprocessing_description": "OpenCV grayscale decode -> area/bilinear resize to 256x256 -> scale pixel/255.0 to [0, 1]",
        "class_names": CLASS_NAMES,
        "class_to_index": CLASS_TO_INDEX,
        "index_to_class": {str(k): v for k, v in INDEX_TO_CLASS.items()},
        "threshold_info": thr_info,
        "selected_threshold": sel_thr,
        "epochs_run": len(history["loss"]),
        "total_training_time_s": total_train_time_s,
        "avg_inference_ms_cpu": avg_infer_ms,
        "class_weights_used": {"0": round(w0, 4), "1": round(w1, 4)},
        "gradcam_supported": True,
        "gradcam_target_layer": "gradcam_conv_layer (16x16 spatial map)",
        "history": history,
        "validation_metrics": val_metrics,
        "official_val_metrics": off_val_metrics,
        "test_metrics": test_metrics_tuned,
        "test_metrics_threshold_0_5": test_metrics_05,
    }
    (METRICS_DIR / "custom_cnn_results.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== CUSTOM CNN RESULTS ===")
    print(json.dumps({
        "selected_threshold_from_val": sel_thr,
        "val_sub": {k: val_metrics[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc")},
        "test_tuned": {k: test_metrics_tuned[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc")},
        "test_at_0_5": {k: test_metrics_05[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc")},
        "test_cm_tuned": test_metrics_tuned["confusion_matrix"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
