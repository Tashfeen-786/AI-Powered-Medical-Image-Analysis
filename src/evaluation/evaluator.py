"""Comprehensive clinical-relevant classification metrics & visualization generator."""

from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def find_optimal_threshold_on_validation(
    y_val_true: np.ndarray,
    y_val_prob: np.ndarray,
    min_sensitivity: float = 0.90,
) -> dict:
    """
    Tune the binary classification threshold strictly on VALIDATION predictions
    (never on the held-out test set). Selects the threshold maximizing F1-score,
    and also records the Youden's J threshold and high-sensitivity threshold.
    """
    thresholds = np.linspace(0.10, 0.90, 161)
    best_f1 = {"threshold": 0.5, "f1": -1.0, "sensitivity": 0.0, "specificity": 0.0}
    best_youden = {"threshold": 0.5, "j": -1.0, "sensitivity": 0.0, "specificity": 0.0}
    high_sens = {"threshold": 0.5, "specificity": -1.0, "sensitivity": 0.0}

    for thr in thresholds:
        pred = (y_val_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val_true, pred, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        f1 = f1_score(y_val_true, pred, zero_division=0)
        j = sens + spec - 1.0

        if f1 > best_f1["f1"]:
            best_f1 = {"threshold": round(float(thr), 3), "f1": round(float(f1), 4),
                       "sensitivity": round(float(sens), 4), "specificity": round(float(spec), 4)}
        if j > best_youden["j"]:
            best_youden = {"threshold": round(float(thr), 3), "j": round(float(j), 4),
                           "sensitivity": round(float(sens), 4), "specificity": round(float(spec), 4)}
        if sens >= min_sensitivity and spec > high_sens["specificity"]:
            high_sens = {"threshold": round(float(thr), 3), "sensitivity": round(float(sens), 4),
                         "specificity": round(float(spec), 4)}

    # Default selection: F1-optimal threshold on validation (balanced precision/recall)
    return {
        "selected_threshold": best_f1["threshold"],
        "selection_criterion": "Maximum F1-score on patient-grouped validation split (test set untouched)",
        "f1_optimal": best_f1,
        "youden_j_optimal": best_youden,
        "high_sensitivity_ge_90": high_sens,
        "default_0_5_note": "Standard 0.50 cutoff also computed for direct comparison.",
    }


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute complete classification metrics using true labels (0=NORMAL, 1=PNEUMONIA)."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_prob = np.asarray(y_prob).astype(float).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  # Sensitivity
    spec = tn / max(tn + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else None
    pr_auc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else None

    return {
        "threshold": round(float(threshold), 4),
        "sample_count": int(len(y_true)),
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall_sensitivity": round(float(rec), 4),
        "specificity": round(float(spec), 4),
        "npv": round(float(npv), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
        "pr_auc": round(float(pr_auc), 4) if pr_auc is not None else None,
        "confusion_matrix": {
            "labels": ["NORMAL", "PNEUMONIA"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "error_analysis": {
            "false_positive_rate": round(float(fp / max(tn + fp, 1)), 4),
            "false_negative_rate": round(float(fn / max(tp + fn, 1)), 4),
            "fp_count": int(fp),
            "fn_count": int(fn),
            "fp_note": (
                "False Positive (NORMAL predicted as PNEUMONIA): May prompt unnecessary follow-up "
                "imaging, clinical review, or antibiotic exposure if misused without physician oversight."
            ),
            "fn_note": (
                "False Negative (PNEUMONIA predicted as NORMAL): Potentially more serious in screening "
                "contexts because it could delay timely physician evaluation of a true infection."
            ),
        },
    }


def save_training_curves(history: dict, model_title: str, out_prefix: str):
    """Save accuracy and loss curves from genuine training history."""
    epochs = list(range(1, len(history["loss"]) + 1))
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#cbd5e1"})

    # Accuracy curve
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="#ffffff")
    ax.plot(epochs, history["accuracy"], "o-", color="#0284c7", linewidth=2, markersize=4, label="Training Accuracy")
    ax.plot(epochs, history["val_accuracy"], "s--", color="#0d9488", linewidth=2, markersize=4, label="Validation Accuracy")
    ax.set_title(f"{model_title} — Training vs Validation Accuracy", fontsize=12, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.5, 1.02)
    ax.grid(alpha=0.28)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_accuracy.png", dpi=160)
    plt.close(fig)

    # Loss curve
    fig, ax = plt.subplots(figsize=(7.2, 4.4), facecolor="#ffffff")
    ax.plot(epochs, history["loss"], "o-", color="#dc2626", linewidth=2, markersize=4, label="Training Loss")
    ax.plot(epochs, history["val_loss"], "s--", color="#f59e0b", linewidth=2, markersize=4, label="Validation Loss")
    ax.set_title(f"{model_title} — Training vs Validation Loss", fontsize=12, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Binary Cross-Entropy Loss")
    ax.grid(alpha=0.28)
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_loss.png", dpi=160)
    plt.close(fig)


def save_confusion_matrix_plot(cm_dict: dict, model_title: str, out_path: str):
    """Plot publication-quality confusion matrix with counts and row percentages."""
    mat = np.array(cm_dict["matrix"], dtype=int)
    row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
    pct = mat / row_sums * 100.0
    labels = cm_dict["labels"]
    tags = [["TN", "FP"], ["FN", "TP"]]

    fig, ax = plt.subplots(figsize=(6.0, 5.0), facecolor="#ffffff")
    im = ax.imshow(mat, cmap="Blues", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels([f"Pred: {l}" for l in labels], fontsize=10, fontweight="bold")
    ax.set_yticklabels([f"True: {l}" for l in labels], fontsize=10, fontweight="bold")
    ax.set_title(f"Confusion Matrix — {model_title}\n(Held-Out Official Test Set, n={mat.sum()})",
                 fontsize=11.5, fontweight="bold", color="#0f172a", pad=12)

    thresh = mat.max() * 0.55
    for i in range(2):
        for j in range(2):
            color = "#ffffff" if mat[i, j] > thresh else "#0f172a"
            ax.text(
                j, i,
                f"{tags[i][j]}\n{mat[i, j]}\n({pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=11, fontweight="bold",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_roc_and_pr_curves(
    models_eval: list[dict],
    out_roc_path: str,
    out_pr_path: str,
):
    """Plot combined ROC and Precision-Recall curves for all evaluated models."""
    colors = ["#0284c7", "#0d9488", "#7c3aed", "#ea580c"]

    # ROC Curve
    fig, ax = plt.subplots(figsize=(6.8, 5.0), facecolor="#ffffff")
    for idx, entry in enumerate(models_eval):
        fpr, tpr, _ = roc_curve(entry["y_true"], entry["y_prob"])
        auc = entry["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, linewidth=2.2, color=colors[idx % len(colors)],
                label=f"{entry['display_name']} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random Chance (0.5000)")
    ax.set_title("ROC Curve Comparison (Held-Out Test Set)", fontsize=12, fontweight="bold", color="#0f172a")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_roc_path, dpi=160)
    plt.close(fig)

    # Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6.8, 5.0), facecolor="#ffffff")
    for idx, entry in enumerate(models_eval):
        prec, rec, _ = precision_recall_curve(entry["y_true"], entry["y_prob"])
        ap = entry["metrics"]["pr_auc"]
        ax.plot(rec, prec, linewidth=2.2, color=colors[idx % len(colors)],
                label=f"{entry['display_name']} (PR-AUC = {ap:.4f})")
    base_rate = float(np.mean(models_eval[0]["y_true"]))
    ax.axhline(base_rate, color="#64748b", linestyle="--", linewidth=1, label=f"No-Skill Baseline ({base_rate:.3f})")
    ax.set_title("Precision-Recall Curve Comparison (Held-Out Test Set)", fontsize=12, fontweight="bold", color="#0f172a")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_ylim(0.4, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_pr_path, dpi=160)
    plt.close(fig)


def save_model_comparison_bar(comparison_rows: list[dict], out_path: str):
    """Plot side-by-side grouped bar chart comparing trained models across key metrics."""
    metric_keys = [
        ("accuracy", "Accuracy"),
        ("precision", "Precision"),
        ("recall_sensitivity", "Sensitivity\n(Recall)"),
        ("specificity", "Specificity"),
        ("f1_score", "F1-Score"),
        ("roc_auc", "ROC-AUC"),
    ]
    x = np.arange(len(metric_keys))
    n = len(comparison_rows)
    w = 0.72 / max(n, 1)
    colors = ["#0284c7", "#0d9488", "#7c3aed"]

    fig, ax = plt.subplots(figsize=(10.2, 5.0), facecolor="#ffffff")
    for idx, row in enumerate(comparison_rows):
        vals = [row["test_metrics"][k] for k, _ in metric_keys]
        offset = (idx - (n - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, w * 0.92, label=row["display_name"], color=colors[idx % len(colors)])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")

    ax.set_title("Held-Out Test Performance Comparison (Same 624 Test Radiographs)",
                 fontsize=12.5, fontweight="bold", color="#0f172a")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metric_keys], fontsize=9.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def save_prediction_examples_grid(
    test_images_256: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    model_title: str,
    out_path: str,
):
    """Save grid of 4 correct predictions and 4 incorrect predictions (real test cases)."""
    y_pred = (y_prob >= threshold).astype(int)
    correct_n = [i for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 0]
    correct_p = [i for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 1]
    fp_idx = [i for i in range(len(y_true)) if y_true[i] == 0 and y_pred[i] == 1]
    fn_idx = [i for i in range(len(y_true)) if y_true[i] == 1 and y_pred[i] == 0]

    names = ["NORMAL", "PNEUMONIA"]
    chosen_top = correct_n[:2] + correct_p[:2]
    chosen_bot = fp_idx[:2] + fn_idx[:2]
    # Pad gracefully if fewer than 2 FP or FN
    extra_wrong = [i for i in fp_idx[2:] + fn_idx[2:]]
    while len(chosen_bot) < 4 and extra_wrong:
        chosen_bot.append(extra_wrong.pop(0))

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 6.4), facecolor="#ffffff")
    fig.suptitle(f"{model_title} — Real Held-Out Test Predictions (Correct vs Misclassified)",
                 fontsize=12.5, fontweight="bold", color="#0f172a")

    for col in range(4):
        if col < len(chosen_top):
            i = chosen_top[col]
            axes[0, col].imshow(test_images_256[i], cmap="gray", vmin=0, vmax=255)
            axes[0, col].set_title(
                f"CORRECT\nTrue: {names[y_true[i]]} | Pred: {names[y_pred[i]]}\np(Pneum)={y_prob[i]:.3f}",
                fontsize=8.5, color="#0f766e", fontweight="bold"
            )
        axes[0, col].axis("off")

        if col < len(chosen_bot):
            i = chosen_bot[col]
            err_type = "False Positive" if (y_true[i] == 0 and y_pred[i] == 1) else "False Negative"
            axes[1, col].imshow(test_images_256[i], cmap="gray", vmin=0, vmax=255)
            axes[1, col].set_title(
                f"{err_type}\nTrue: {names[y_true[i]]} | Pred: {names[y_pred[i]]}\np(Pneum)={y_prob[i]:.3f}",
                fontsize=8.5, color="#b91c1c", fontweight="bold"
            )
        axes[1, col].axis("off")

    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    fig.text(0.5, 0.005, "Educational visualization of model errors — not clinical diagnoses.", ha="center", fontsize=8, color="#64748b")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
