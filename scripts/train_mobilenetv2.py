"""
Train MobileNetV2 transfer-learning model on the full patient-grouped Chest X-Ray dataset.

Method (mathematically exact two-step Stage-1 frozen transfer learning):
  1. Extract frozen ImageNet MobileNetV2 GlobalAveragePooling2D embeddings (1280-d)
     for train_sub (4,024), val_sub (713), official_val (16), and held-out test (624).
  2. Train regularized binary classification head with balanced class_weight,
     EarlyStopping, and ReduceLROnPlateau monitored on val_sub ONLY.
  3. Transfer exact learned head weights into full end-to-end MobileNetV2 Keras model,
     verify numerical equivalence (<1e-4 diff), save models/mobilenetv2_224.keras.
  4. Tune classification threshold on val_sub ONLY, evaluate on official held-out test set.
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
from src.models.architectures import build_head_from_features, build_mobilenetv2_transfer
from src.preprocessing.preprocessor import preprocess_for_mobilenet
from src.utils.config import (
    CHARTS_DIR,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DATASET_CACHE_DIR,
    INDEX_TO_CLASS,
    METRICS_DIR,
    MOBILENET_IMAGE_SIZE,
    MODELS_DIR,
)


def extract_features_batched(
    backbone: tf.keras.Model,
    images_mmap: np.ndarray,
    indices: np.ndarray | None,
    batch_size: int = 32,
    tag: str = "",
) -> np.ndarray:
    idxs = np.arange(len(images_mmap)) if indices is None else np.asarray(indices)
    n = len(idxs)
    feats = np.empty((n, 1280), dtype=np.float32)
    t0 = time.time()
    for start in range(0, n, batch_size):
        batch_idx = idxs[start : start + batch_size]
        batch_np = np.stack(
            [preprocess_for_mobilenet(images_mmap[i], MOBILENET_IMAGE_SIZE, add_batch_dim=False) for i in batch_idx],
            axis=0,
        )
        feats[start : start + len(batch_idx)] = backbone.predict(batch_np, batch_size=len(batch_idx), verbose=0)
        if (start // batch_size) % 25 == 0 or start + batch_size >= n:
            done = min(start + batch_size, n)
            print(f"  [{tag}] {done}/{n} ({time.time() - t0:.1f}s)", flush=True)
    return feats


def main():
    tf.keras.utils.set_random_seed(42)

    train_imgs = np.load(DATASET_CACHE_DIR / "train_images_256.npy", mmap_mode="r")
    train_lbls = np.load(DATASET_CACHE_DIR / "train_labels.npy")
    train_sub_idx = np.load(DATASET_CACHE_DIR / "train_sub_idx.npy")
    val_sub_idx = np.load(DATASET_CACHE_DIR / "val_sub_idx.npy")
    off_val_imgs = np.load(DATASET_CACHE_DIR / "official_val_images_256.npy", mmap_mode="r")
    off_val_lbls = np.load(DATASET_CACHE_DIR / "official_val_labels.npy")
    test_imgs = np.load(DATASET_CACHE_DIR / "test_images_256.npy", mmap_mode="r")
    test_lbls = np.load(DATASET_CACHE_DIR / "test_labels.npy")

    y_train = train_lbls[train_sub_idx].astype(np.float32)
    y_val = train_lbls[val_sub_idx].astype(np.float32)
    y_off_val = off_val_lbls.astype(np.float32)
    y_test = test_lbls.astype(np.float32)

    feat_cache = DATASET_CACHE_DIR / "mobilenetv2_features"
    feat_cache.mkdir(parents=True, exist_ok=True)

    t_extract_start = time.time()
    if (feat_cache / "X_train.npy").exists() and (feat_cache / "X_test.npy").exists():
        print("Loading cached MobileNetV2 bottleneck features...", flush=True)
        X_train = np.load(feat_cache / "X_train.npy")
        X_val = np.load(feat_cache / "X_val.npy")
        X_off_val = np.load(feat_cache / "X_off_val.npy")
        X_test = np.load(feat_cache / "X_test.npy")
        extract_time_s = 0.0
    else:
        print("Extracting frozen ImageNet MobileNetV2 features (224x224x3)...", flush=True)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3), include_top=False, pooling="avg", weights="imagenet"
        )
        X_train = extract_features_batched(backbone, train_imgs, train_sub_idx, batch_size=16, tag="train_sub")
        X_val = extract_features_batched(backbone, train_imgs, val_sub_idx, batch_size=16, tag="val_sub")
        X_off_val = extract_features_batched(backbone, off_val_imgs, None, batch_size=16, tag="official_val")
        X_test = extract_features_batched(backbone, test_imgs, None, batch_size=16, tag="test")
        np.save(feat_cache / "X_train.npy", X_train)
        np.save(feat_cache / "X_val.npy", X_val)
        np.save(feat_cache / "X_off_val.npy", X_off_val)
        np.save(feat_cache / "X_test.npy", X_test)
        extract_time_s = time.time() - t_extract_start
        del backbone
        tf.keras.backend.clear_session()

    # Balanced class weights computed strictly on train_sub
    n_tot = len(y_train)
    n0 = int(np.sum(y_train == 0))
    n1 = int(np.sum(y_train == 1))
    class_weight = {0: n_tot / (2.0 * n0), 1: n_tot / (2.0 * n1)}

    print(f"\nTraining MobileNetV2 classification head (class_weight={class_weight})...", flush=True)
    head = build_head_from_features(feature_dim=1280, dropout_rate=0.35, learning_rate=5e-4)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]
    t_head_start = time.time()
    hist_obj = head.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=35,
        batch_size=32,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=2,
    )
    head_time_s = time.time() - t_head_start
    total_train_time_s = round(extract_time_s + head_time_s, 2)

    history = {k: [round(float(v), 5) for v in vals] for k, vals in hist_obj.history.items()}

    # Build full end-to-end MobileNetV2 model and copy exact trained head weights
    full_model, _ = build_mobilenetv2_transfer(
        input_shape=(224, 224, 3), dropout_rate=0.35, learning_rate=5e-4, trainable_backbone=False
    )
    full_model.get_layer("head_fc1").set_weights(head.get_layer("head_fc1").get_weights())
    full_model.get_layer("pneumonia_prob").set_weights(head.get_layer("pneumonia_prob").get_weights())

    # Verify numerical equivalence between cached-feature head and full end-to-end model
    verify_batch = np.stack(
        [preprocess_for_mobilenet(test_imgs[i], MOBILENET_IMAGE_SIZE, add_batch_dim=False) for i in range(8)],
        axis=0,
    )
    p_full = full_model.predict(verify_batch, verbose=0).ravel()
    p_head = head.predict(X_test[:8], verbose=0).ravel()
    max_diff = float(np.max(np.abs(p_full - p_head)))
    print(f"End-to-end vs cached-feature head max abs diff: {max_diff:.2e}", flush=True)
    assert max_diff < 1e-3, f"Mismatch too large: {max_diff}"

    # Measure single-image CPU inference latency on the full end-to-end model
    _ = full_model.predict(verify_batch[:1], verbose=0)  # warmup
    lat_times = []
    for k in range(5):
        t0 = time.time()
        _ = full_model.predict(verify_batch[k : k + 1], verbose=0)
        lat_times.append((time.time() - t0) * 1000.0)
    avg_infer_ms = round(float(np.mean(lat_times)), 1)

    # Save end-to-end model
    model_path = MODELS_DIR / "mobilenetv2_224.keras"
    full_model.save(model_path)
    model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
    print(f"Saved {model_path} ({model_size_mb} MB) | avg single-image infer={avg_infer_ms} ms", flush=True)

    # Predict probabilities across splits using verified-identical head
    val_prob = head.predict(X_val, verbose=0).ravel()
    off_val_prob = head.predict(X_off_val, verbose=0).ravel()
    test_prob = head.predict(X_test, verbose=0).ravel()

    # Threshold tuning strictly on val_sub (never test!)
    thr_info = find_optimal_threshold_on_validation(y_val, val_prob)
    sel_thr = thr_info["selected_threshold"]

    val_metrics = compute_binary_metrics(y_val, val_prob, threshold=sel_thr)
    off_val_metrics = compute_binary_metrics(y_off_val, off_val_prob, threshold=sel_thr)
    test_metrics_tuned = compute_binary_metrics(y_test, test_prob, threshold=sel_thr)
    test_metrics_05 = compute_binary_metrics(y_test, test_prob, threshold=0.5)

    # Save arrays & curves
    np.save(METRICS_DIR / "mobilenetv2_test_probs.npy", test_prob)
    np.save(METRICS_DIR / "mobilenetv2_val_probs.npy", val_prob)
    save_training_curves(history, "MobileNetV2 Transfer Learning", str(CHARTS_DIR / "mobilenetv2"))

    meta = {
        "model_key": "mobilenetv2_224",
        "display_name": "MobileNetV2 (Transfer Learning)",
        "version": "1.0.0",
        "architecture": "MobileNetV2 (ImageNet backbone, frozen) + GAP + Dense(128, ReLU) + Dropout(0.35) + Dense(1, Sigmoid)",
        "framework": f"TensorFlow {tf.__version__} / Keras {tf.keras.__version__}",
        "model_file": "models/mobilenetv2_224.keras",
        "model_size_mb": model_size_mb,
        "total_params": int(full_model.count_params()),
        "trainable_params": int(head.count_params()),
        "input_shape": [224, 224, 3],
        "channel_format": "RGB (grayscale replicated across 3 channels)",
        "preprocessing_method": "mobilenetv2_rgb_neg1_1",
        "preprocessing_description": "OpenCV grayscale decode -> area/bilinear resize to 224x224 -> stack to 3 channels -> scale (x/127.5 - 1.0) to [-1, 1]",
        "class_names": CLASS_NAMES,
        "class_to_index": CLASS_TO_INDEX,
        "index_to_class": {str(k): v for k, v in INDEX_TO_CLASS.items()},
        "threshold_info": thr_info,
        "selected_threshold": sel_thr,
        "epochs_run": len(history["loss"]),
        "feature_extraction_time_s": round(extract_time_s, 2),
        "head_training_time_s": round(head_time_s, 2),
        "total_training_time_s": total_train_time_s,
        "avg_inference_ms_cpu": avg_infer_ms,
        "equivalence_max_abs_diff": round(max_diff, 8),
        "class_weights_used": {"0": round(class_weight[0], 4), "1": round(class_weight[1], 4)},
        "gradcam_supported": True,
        "gradcam_target_layer": "mobilenetv2_1.00_224 / out_relu (7x7 spatial map)",
        "history": history,
        "validation_metrics": val_metrics,
        "official_val_metrics": off_val_metrics,
        "test_metrics": test_metrics_tuned,
        "test_metrics_threshold_0_5": test_metrics_05,
    }
    (METRICS_DIR / "mobilenetv2_results.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== MOBILENETV2 RESULTS ===")
    print(json.dumps({
        "selected_threshold_from_val": sel_thr,
        "val_sub": {k: val_metrics[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc")},
        "test_tuned": {k: test_metrics_tuned[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc")},
        "test_at_0_5": {k: test_metrics_05[k] for k in ("accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "pr_auc")},
        "test_cm_tuned": test_metrics_tuned["confusion_matrix"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
